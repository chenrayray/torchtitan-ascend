# SPDX-License-Identifier: BSD-3-Clause
"""Qwen4 residual and PLE adapters. T: tokens, D: hidden width, S: streams,
C: S * D, H: heads, W: convolution width, B: batch, L: sequence length,
P: dilation phases, X: positions in each phase.
"""
from dataclasses import dataclass
from functools import partial

import torch
import torch.nn.functional as F
from torchtitan.config import derive, Function, override
from torchtitan.models.common import Sigmoid, SiLU
from torchtitan.models.qwen3_5.model import OffsetRMSNorm

from torchtitan_ascend.models.common.linear_attention import causal_conv1d
from torchtitan_ascend.models.qwen3_8_flash_next.embedding import PLELayer
from torchtitan_ascend.models.qwen3_8_flash_next.norm import (
    GroupedOffsetRMSNorm,
    InputDtypeGatedRMSNorm,
)
from torchtitan_ascend.models.qwen3_8_flash_next.residual import GatedResidual
from torchtitan_ascend.overrides.common.norm import rmsnorm_forward

from .host_ple import host_vp_ngram_embedding


class AscendGatedResidual(GatedResidual):
    @dataclass(kw_only=True, slots=True)
    class Config(GatedResidual.Config):
        seq_len: int
        triton_mix: bool = False

    def __init__(self, config: Config):
        super().__init__(config)
        self.seq_len = config.seq_len
        self.triton_mix = config.triton_mix

    def forward(self, x_TC):
        gate = self.block_inject_weight
        inject_weight = None if gate is None else gate.weight
        if self.triton_mix:
            from fsdp_turbo.ops.text_gated_residual.text_gated_residual_triton import (
                text_gated_residual_triton,
            )

            output = text_gated_residual_triton(
                x_TC.unflatten(0, (-1, self.seq_len)),
                self.hc_norm.weight,
                self.input_mix_weight_down.weight,
                self.input_mix_weight_up.weight,
                inject_weight,
                self.num_streams,
                self.dim,
                self.hc_norm.eps,
            )
        else:
            from cann_ops_transformer_custom.ops.mhc.text_gated_residual import (
                text_gated_residual,
            )

            output = text_gated_residual(
                x_TC.unsqueeze(0).contiguous(),
                self.input_mix_weight_down.weight,
                self.input_mix_weight_up.weight,
                inject_weight,
                channels=self.num_streams,
                gamma=self.hc_norm.weight.float(),
                eps=self.hc_norm.eps,
            )
        if gate is None:
            return output.flatten(0, 1)
        mixed_BLD, inject_BLS = output
        return mixed_BLD.flatten(0, 1), x_TC, inject_BLS.flatten(0, 1)


def update_residuals(update_TD, residual_TC, write_TS, *, seq_len):
    import torch_npu

    # QHC scales each stream independently, so there is no mixing matrix.
    return torch_npu.npu_mhc_post(
        residual_TC.view(-1, seq_len, write_TS.size(-1), update_TD.size(-1)),
        None,
        update_TD.unflatten(0, (-1, seq_len)),
        write_TS.float().unflatten(0, (-1, seq_len)),
    ).view_as(residual_TC)


def _residual_update(cfg, seq_len, enabled):
    if not enabled:
        return cfg.residual_update
    return Function.Config(fn=partial(update_residuals, seq_len=seq_len))


@override(
    target=GatedResidual.Config, exact=True, fqns=["model.hyper_connection_mixer"]
)
def npu_qhc_mixer(cfg, *, seq_len: int, triton_mix=False):
    return derive(
        cfg, AscendGatedResidual.Config, seq_len=seq_len, triton_mix=triton_mix
    )


@override(
    target=GatedResidual.Config,
    exact=True,
    fqns=["model.layers.*.attn_hyper_connection"],
)
def npu_attention_qhc(
    cfg, *, seq_len: int, triton_mix=False, residual_injection="both"
):
    return derive(
        cfg,
        AscendGatedResidual.Config,
        seq_len=seq_len,
        triton_mix=triton_mix,
        residual_update=_residual_update(
            cfg, seq_len, residual_injection in ("both", "attention")
        ),
    )


@override(
    target=GatedResidual.Config,
    exact=True,
    fqns=["model.layers.*.mlp_hyper_connection"],
)
def npu_mlp_qhc(cfg, *, seq_len: int, triton_mix=False, residual_injection="both"):
    return derive(
        cfg,
        AscendGatedResidual.Config,
        seq_len=seq_len,
        triton_mix=triton_mix,
        residual_update=_residual_update(
            cfg, seq_len, residual_injection in ("both", "mlp")
        ),
    )


class AscendOffsetRMSNorm(OffsetRMSNorm):
    @dataclass(kw_only=True, slots=True)
    class Config(OffsetRMSNorm.Config):
        pass

    def forward(self, input):
        return rmsnorm_forward(input, 1 + self.weight.float(), self.eps)


@override(
    target=OffsetRMSNorm.Config, exact=True, description="Qwen4 AscendC offset RMSNorm"
)
def npu_offset_norm(config):
    return derive(config, AscendOffsetRMSNorm.Config)


class TritonGatedRMSNorm(InputDtypeGatedRMSNorm):
    """Round normalized values to the input dtype before scaling, as in Qwen4.

    TritonSigmoidGatedRMSNorm keeps this intermediate in FP32.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(InputDtypeGatedRMSNorm.Config):
        pass

    def __init__(self, config: Config):
        super().__init__(config)
        self.activation = {Sigmoid.Config: "sigmoid", SiLU.Config: "silu"}.get(
            type(config.activation_fn)
        )
        if self.activation is None:
            raise ValueError("Triton gated RMSNorm requires Sigmoid or SiLU")

    def forward(self, input, gate):
        from fsdp_turbo.ops.rms_norm_gated.rms_norm_gated_triton import (
            rms_norm_gated_triton,
        )

        return rms_norm_gated_triton(
            input.contiguous(),
            gate.contiguous(),
            self.weight,
            eps=self.eps,
            activation=self.activation,
        )


class AscendGroupedOffsetRMSNorm(GroupedOffsetRMSNorm):
    """Normalize each residual stream with its own learned scale."""

    @dataclass(kw_only=True, slots=True)
    class Config(GroupedOffsetRMSNorm.Config):
        pass

    def forward(self, input):
        # A single normalization over S*D would mix residual streams.
        groups = input.split(self.group_size, dim=-1)
        scales = (1 + self.weight.float()).split(self.group_size)
        return torch.cat(
            [
                rmsnorm_forward(x_TD.contiguous(), scale_D, self.eps)
                for x_TD, scale_D in zip(groups, scales, strict=True)
            ],
            dim=-1,
        )


def ple_convolution(normed_TC, weight_C1W, document_positions_T, *, dilation, seq_len):
    # The model validates document_positions_T before entering the layers.
    # Each dilation phase is an independent sequence. Pad only to the right.
    docs_BLC = normed_TC.unflatten(0, (-1, seq_len))
    padded_BLC = F.pad(docs_BLC, (0, 0, 0, -seq_len % dilation))
    stride = padded_BLC.size(1) // dilation
    phases_BPXC = padded_BLC.unflatten(1, (stride, dilation)).transpose(1, 2)
    packed_TC = phases_BPXC.flatten(0, 2)
    offsets = list(range(0, packed_TC.size(0) + 1, stride))
    output_TC = causal_conv1d(packed_TC, weight_C1W, offsets, fused_silu_grad=True)
    output_BLC = (
        output_TC.unflatten(0, (-1, dilation, stride)).transpose(1, 2).flatten(1, 2)
    )
    return output_BLC[:, :seq_len].reshape_as(normed_TC)


@override(target=PLELayer.Config, exact=True, description="Qwen4 dilated PLE")
def npu_ple(
    cfg: PLELayer.Config, *, seq_len: int, host_vp: bool = True
) -> PLELayer.Config:
    norm = AscendGroupedOffsetRMSNorm.Config
    return derive(
        cfg,
        PLELayer.Config,
        convolution=Function.Config(fn=partial(ple_convolution, seq_len=seq_len)),
        ple_embedding=host_vp_ngram_embedding(cfg.ple_embedding)
        if host_vp
        else cfg.ple_embedding,
        norm_key=derive(cfg.norm_key, norm),
        norm_query=derive(cfg.norm_query, norm),
        norm_conv=derive(cfg.norm_conv, norm),
    )
