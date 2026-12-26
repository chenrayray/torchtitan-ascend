# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""DeepSeek V4.1 vision tower and image embedding assembly.

The ViT and aligner follow FSDPTurbo's DeepSeek V4.1 reference. P denotes
patches, H attention heads, D feature width, V assembled image tokens,
and T packed decoder tokens.
"""

import math
from dataclasses import dataclass, field
from functools import partial

import torch
import torch_remat as remat
from torch import nn
from torch.nn import functional as F
from torchtitan.models.base.module import Module, ModuleList
from torchtitan.models.base.sharding import ShardingConfig
from torchtitan.models.common import Linear, RMSNorm
from torchtitan.models.common.decoder_sharding import replicated_state_sharding_config
from torchtitan.models.common.multimodal import add_zero_vision_dependency


@dataclass(frozen=True, kw_only=True, slots=True)
class ImageLayout:
    patch_size: int = 14
    downsample_ratio: int = 3
    max_image_tokens: int = 1024
    min_pixels: int = 295936
    max_width_to_height_ratio: int | None = None

    def __post_init__(self) -> None:
        if (
            self.patch_size < 1
            or self.downsample_ratio < 1
            or self.max_image_tokens < 4
            or self.min_pixels < 1
            or (
                self.max_width_to_height_ratio is not None
                and self.max_width_to_height_ratio < 1
            )
        ):
            raise ValueError("Invalid DeepSeek V4.1 image layout")

    def output_grid(self, height: int, width: int) -> tuple[int, int]:
        ratio = self.downsample_ratio
        return (height + ratio - 1) // ratio, (width + ratio - 1) // ratio

    def span_length(self, height: int, width: int) -> int:
        rows, cols = self.output_grid(height, width)
        return 2 + rows * (cols + 1)


@dataclass(frozen=True, slots=True)
class ImageSpan:
    """Packed token start and raster patch grid for a single complete image."""

    start: int
    height: int
    width: int


@dataclass(frozen=True, slots=True)
class ImageBatch:
    """Keep per-image boundaries as host metadata across trainer preprocessing."""

    pixel_values: torch.Tensor
    spans: tuple[ImageSpan, ...]


def _linear(in_features: int, out_features: int, *, bias: bool) -> Linear:
    return Linear.Config(
        in_features=in_features,
        out_features=out_features,
        bias=bias,
        inplace_wgrad_accum=False,
        sharding_config=replicated_state_sharding_config(
            *("weight", "bias") if bias else ("weight",)
        ),
        param_init={
            "weight": partial(nn.init.trunc_normal_, std=0.02),
            **({"bias": nn.init.zeros_} if bias else {}),
        },
    ).build()


def _norm(dim: int) -> RMSNorm:
    return RMSNorm.Config(
        normalized_shape=dim,
        eps=1e-6,
        param_init={"weight": nn.init.ones_},
        sharding_config=replicated_state_sharding_config("weight"),
    ).build()


def _rotate(
    x_PHD: torch.Tensor, cos_P1D: torch.Tensor, sin_P1D: torch.Tensor
) -> torch.Tensor:
    left, right = x_PHD.float().chunk(2, dim=-1)
    return torch.cat(
        (left * cos_P1D - right * sin_P1D, right * cos_P1D + left * sin_P1D),
        dim=-1,
    ).to(x_PHD.dtype)


class VisionBlock(Module):
    def __init__(self, dim: int, *, num_heads: int, hidden_dim: int):
        super().__init__()
        self.num_heads = num_heads
        self.norm1 = _norm(dim)
        self.norm2 = _norm(dim)
        self.wqkv = _linear(dim, 3 * dim, bias=True)
        self.wo = _linear(dim, dim, bias=True)
        self.w1 = _linear(dim, 2 * hidden_dim, bias=False)
        self.w2 = _linear(hidden_dim, dim, bias=False)

    def forward(
        self,
        x_PD: torch.Tensor,
        *,
        cos_P1D: torch.Tensor,
        sin_P1D: torch.Tensor,
        lengths: tuple[int, ...],
    ) -> torch.Tensor:
        # One QKV projection per block, with full attention inside each image.
        qkv_PD = self.wqkv(self.norm1(x_PD))
        # Raw tensor operations need the retained projection outputs on replay.
        remat.recompute_needs_tensor(qkv_PD)
        q_PHD, k_PHD, v_PHD = (
            part.unflatten(-1, (self.num_heads, -1)) for part in qkv_PD.chunk(3, dim=-1)
        )
        q = _rotate(q_PHD, cos_P1D, sin_P1D).split(lengths)
        k = _rotate(k_PHD, cos_P1D, sin_P1D).split(lengths)
        v = v_PHD.split(lengths)
        outputs = [
            F.scaled_dot_product_attention(
                q_part.transpose(0, 1).unsqueeze(0).contiguous(),
                k_part.transpose(0, 1).unsqueeze(0).contiguous(),
                v_part.transpose(0, 1).unsqueeze(0).contiguous(),
            )
            .squeeze(0)
            .transpose(0, 1)
            for q_part, k_part, v_part in zip(q, k, v, strict=True)
        ]
        attn_PD = self.wo(torch.cat(outputs).flatten(1))
        remat.recompute_needs_tensor(attn_PD)
        x_PD = x_PD + attn_PD
        gate_up_PD = self.w1(self.norm2(x_PD))
        remat.recompute_needs_tensor(gate_up_PD)
        gate, up = gate_up_PD.chunk(2, dim=-1)
        ffn_PD = self.w2(F.silu(gate) * up)
        remat.recompute_needs_tensor(ffn_PD)
        return x_PD + ffn_PD


class VisionEmbeddings(Module):
    """Encode and align each image, then replace its placeholder span."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        dim: int = 1024
        num_heads: int = 16
        num_layers: int = 32
        hidden_dim: int = 2816
        rope_theta: float = 10000.0
        image_token_id: int = 129264
        layout: ImageLayout = ImageLayout()
        sharding_config: ShardingConfig = field(
            default_factory=partial(
                replicated_state_sharding_config,
                "image_start",
                "image_end",
                "image_newline",
            )
        )

        def __post_init__(self) -> None:
            if (
                min(self.dim, self.num_heads, self.num_layers, self.hidden_dim) < 1
                or self.dim % (4 * self.num_heads)
                or not math.isfinite(self.rope_theta)
                or self.rope_theta <= 0
                or self.image_token_id < 0
            ):
                raise ValueError("Invalid DeepSeek V4.1 vision configuration")

    def __init__(self, config: Config, *, decoder_dim: int):
        super().__init__()
        self.layout = config.layout
        self.patch_dim = 3 * self.layout.patch_size**2
        self.half_head_dim = config.dim // config.num_heads // 2
        self.rope_theta = config.rope_theta
        self.patch_embed = _linear(self.patch_dim, config.dim, bias=True)
        self.blocks = ModuleList(
            [
                VisionBlock(
                    config.dim, num_heads=config.num_heads, hidden_dim=config.hidden_dim
                )
                for _ in range(config.num_layers)
            ]
        )
        self.norm = _norm(config.dim)
        self.aligner_w1 = _linear(
            config.dim * self.layout.downsample_ratio**2, decoder_dim, bias=True
        )
        self.aligner_w2 = _linear(decoder_dim, decoder_dim, bias=True)
        self.image_start = nn.Parameter(torch.empty(decoder_dim))
        self.image_end = nn.Parameter(torch.empty(decoder_dim))
        self.image_newline = nn.Parameter(torch.empty(decoder_dim))

    @property
    def layers(self) -> ModuleList:
        """Expose blocks to TorchTitan remat without changing checkpoint keys."""
        return self.blocks

    def reset_parameters(self) -> None:
        for marker in (self.image_start, self.image_end, self.image_newline):
            nn.init.trunc_normal_(marker, std=0.02)

    def encode(
        self, pixels_PK: torch.Tensor, *, spans: tuple[ImageSpan, ...]
    ) -> tuple[torch.Tensor, ...]:
        """Return one sequence of aligned features per image, in raster order."""
        x_PD = self.patch_embed(pixels_PK.to(self.patch_embed.weight.dtype))
        lengths = tuple(span.height * span.width for span in spans)
        dim = self.half_head_dim
        inv_freq = self.rope_theta ** (
            -torch.arange(0, dim, 2, dtype=torch.float32, device=x_PD.device) / dim
        )
        phases = []
        for span in spans:
            rows = torch.arange(span.height, device=x_PD.device).repeat_interleave(
                span.width
            )
            cols = torch.arange(span.width, device=x_PD.device).repeat(span.height)
            coords = torch.stack((rows, cols), dim=-1)
            phases.append((coords.unsqueeze(-1) * inv_freq).flatten(1))
        phase_P1D = torch.cat(phases).unsqueeze(1)
        cos_P1D, sin_P1D = phase_P1D.cos(), phase_P1D.sin()
        for block in self.blocks:
            x_PD = block(x_PD, cos_P1D=cos_P1D, sin_P1D=sin_P1D, lengths=lengths)
        x_PD = self.norm(x_PD)

        blocks = []
        ratio = self.layout.downsample_ratio
        for x, span in zip(x_PD.split(lengths), spans, strict=True):
            height, width = span.height, span.width
            rows, cols = self.layout.output_grid(height, width)
            x_HWC = x.reshape(height, width, -1)
            x_HWC = F.pad(x_HWC, (0, 0, 0, -width % ratio, 0, -height % ratio))
            # Match F.unfold over CHW: channel, window row, window column.
            blocks.append(
                x_HWC.reshape(rows, ratio, cols, ratio, -1)
                .permute(0, 2, 4, 1, 3)
                .flatten(2)
                .flatten(0, 1)
            )
        aligned_PD = self.aligner_w2(F.gelu(self.aligner_w1(torch.cat(blocks))))
        return aligned_PD.split([block.shape[0] for block in blocks])

    def assemble(
        self, features: tuple[torch.Tensor, ...], *, spans: tuple[ImageSpan, ...]
    ) -> torch.Tensor:
        """Insert image delimiters and a newline after each downsampled row."""
        replacements = []
        for feature_PD, span in zip(features, spans, strict=True):
            rows, cols = self.layout.output_grid(span.height, span.width)
            newline_R1D = self.image_newline.expand(rows, 1, -1)
            grid_RCD = torch.cat(
                (feature_PD.reshape(rows, cols, -1), newline_R1D), dim=1
            )
            replacements.extend(
                (
                    self.image_start.unsqueeze(0),
                    grid_RCD.flatten(0, 1),
                    self.image_end.unsqueeze(0),
                )
            )
        return torch.cat(replacements)

    def _dummy_forward(self, hidden_TD: torch.Tensor) -> torch.Tensor:
        """Keep the entire vision tower in backward on text-only FSDP ranks."""
        side = self.layout.downsample_ratio
        spans = (ImageSpan(0, side, side),)
        dummy_PK = hidden_TD.new_zeros((side**2, self.patch_dim))
        features = self.encode(dummy_PK, spans=spans)
        dummy_VD = self.assemble(features, spans=spans)
        return add_zero_vision_dependency(hidden_TD, dummy_VD.to(hidden_TD.dtype))

    def _image_indices(self, images: ImageBatch, *, num_tokens: int) -> list[int]:
        """Validate grids and preserve adjacent images as separate spans."""
        end = 0
        indices = []
        for span in images.spans:
            span_end = span.start + self.layout.span_length(span.height, span.width)
            if (
                span.height < 1
                or span.width < 1
                or span.start < end
                or span_end > num_tokens
            ):
                raise ValueError("Invalid or overlapping image span in packed tokens")
            indices.extend(range(span.start, span_end))
            end = span_end
        num_patches = sum(span.height * span.width for span in images.spans)
        if not num_patches or images.pixel_values.shape != (
            num_patches,
            self.patch_dim,
        ):
            raise ValueError(
                "Image patch count or patch width does not match image grids"
            )

        return indices

    def forward(
        self, hidden_TD: torch.Tensor, *, images: ImageBatch | None
    ) -> torch.Tensor:
        if images is None:
            return self._dummy_forward(hidden_TD)

        indices = self._image_indices(images, num_tokens=hidden_TD.shape[0])
        features = self.encode(
            images.pixel_values.to(hidden_TD.device, non_blocking=True),
            spans=images.spans,
        )
        vision_VD = self.assemble(features, spans=images.spans)
        indices_V = torch.tensor(indices, dtype=torch.int64, device=hidden_TD.device)
        return hidden_TD.index_copy(0, indices_V, vision_VD.to(hidden_TD.dtype))
