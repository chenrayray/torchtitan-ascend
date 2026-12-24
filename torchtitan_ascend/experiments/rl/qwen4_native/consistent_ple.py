# SPDX-License-Identifier: BSD-3-Clause
"""Qwen4 lexical gating. T: tokens, D: hidden width, C: four residual streams."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from torchtitan_ascend.models.qwen3_8_flash_next.embedding import PLELayer
from torchtitan_ascend.models.qwen3_8_flash_next.model import Qwen38FlashNextBlock


class AscendSamplerBlock(Qwen38FlashNextBlock):
    @dataclass(kw_only=True, slots=True)
    class Config(Qwen38FlashNextBlock.Config):
        pass

    @staticmethod
    def _apply_ple(ple: PLELayer, x_TC: torch.Tensor, **kwargs) -> torch.Tensor:
        # The TP1 actor already has the full stream. The sampler kernel
        # includes the residual in its BF16 result, including its rounding.
        return ple(x_TC, **kwargs)


class _LexicalUpdate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, key, value, hidden, nk, nq, nc, weight, dilation, eps):
        from vllm.models.qwen4_exp.common.ops.ple import ple_gate
        from vllm_ascend.ops.triton_ple import ple_conv_prefill

        ctx.save_for_backward(key, value, hidden, nk, nq, nc, weight)
        ctx.dilation = dilation
        ctx.eps = eps
        gated, normed = ple_gate(key, value, hidden, nk, nq, nc, eps)
        state = hidden.new_zeros((2, (weight.size(1) - 1) * dilation, hidden.size(1)))
        conv = gated.clone()
        ple_conv_prefill(
            normed,
            conv,
            state,
            weight,
            torch.ones(1, device=key.device, dtype=torch.int32),
            hidden,
            dilation=dilation,
            query_start_loc=torch.tensor(
                [0, len(hidden)], device=key.device, dtype=torch.int32
            ),
            has_initial_states=torch.zeros(1, device=key.device, dtype=torch.bool),
        )
        return conv

    @staticmethod
    def backward(ctx, grad):
        with torch.enable_grad():
            xs = [t.detach().requires_grad_() for t in ctx.saved_tensors]
            key, value, hidden, nk, nq, nc, weight = xs
            d = value.size(-1)

            def norm(x, w):
                f = x.reshape(len(key), -1, d).float()
                f = f * torch.rsqrt(f.square().mean(-1, keepdim=True) + ctx.eps)
                return (f * (1 + w.float().view(1, -1, d))).to(x.dtype)

            score = (norm(key, nk) * norm(hidden, nq)).sum(-1, keepdim=True) * d**-0.5
            g = score.sign() * score.abs().clamp_min(1e-6).sqrt()
            gated = (g.sigmoid() * value[:, None]).reshape_as(hidden)
            normed = norm(gated, nc).reshape_as(hidden)
            left = ctx.dilation * (weight.size(1) - 1)
            padded = F.pad(normed.float(), (0, 0, left, 0))
            conv = sum(
                (
                    padded[j * ctx.dilation : j * ctx.dilation + len(hidden)]
                    * w.float()
                    for j, w in enumerate(weight.t())
                ),
                torch.zeros_like(normed, dtype=torch.float32),
            )
            update = hidden + (gated + F.silu(conv.to(hidden.dtype)))
            return (*torch.autograd.grad(update, xs, grad), None, None)


class AscendSamplerPLE(PLELayer):
    @dataclass(kw_only=True, slots=True)
    class Config(PLELayer.Config):
        pass

    def project(self, x_TC, embedding):
        return _LexicalUpdate.apply(
            self.key_proj(embedding),
            self.value_proj(embedding),
            x_TC,
            self.norm_key.weight,
            self.norm_query.weight,
            self.norm_conv.weight,
            self.conv1d.weight.squeeze(1).contiguous(),
            self.dilation,
            self.norm_key.eps,
        )

    def forward(
        self,
        x_TC,
        *,
        input_ids_T,
        document_positions_T,
        routing=None,
        padding_mask_T=None,
    ):
        embedding = self.ple_embedding(
            input_ids_T,
            document_positions_T=document_positions_T,
            routing=routing,
            dtype=x_TC.dtype,
        )
        out = self.project(x_TC, embedding)
        return (
            out
            if padding_mask_T is None
            else out.masked_fill(padding_mask_T[:, None], 0)
        )
