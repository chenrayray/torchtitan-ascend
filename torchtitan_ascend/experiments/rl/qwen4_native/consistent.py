# SPDX-License-Identifier: BSD-3-Clause
"""Independent BF16 actor operators matching the Qwen4 TP4 sampler on A5.

T: tokens, H: heads, D: hidden width, K: head width, E: experts, R: routes.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
import torch_remat as remat
from torchtitan.config import apply_overrides, derive, Function, OverrideConfig
from torchtitan.models.common.attention.gdn import GDN
from torchtitan.models.common.moe.moe import MoE
from torchtitan.models.qwen3_5.moe import SigmoidGatedFeedForward

from torchtitan_ascend.config import override_target
from torchtitan_ascend.models.qwen3_8_flash_next.model import FlashNextRouter
from torchtitan_ascend.models.qwen3_8_flash_next.residual import GatedResidual
from torchtitan_ascend.models.qwen4_native import Qwen38FlashNextModel
from torchtitan_ascend.overrides.common.attention.gdn import _ChunkGDN
from torchtitan_ascend.overrides.common.linear.grouped_linear import (
    AscendGroupedLinear,
    npu_grouped_linear,
)
from torchtitan_ascend.overrides.qwen4_native.layers import npu_offset_norm
from torchtitan_ascend.overrides.qwen4_native.qsa import validate_documents


def tp4_sum(parts):
    """Match the A5 BF16 four-rank reduction tree, including partial rounding."""
    a, b, c, d = parts
    return (a + c) + (b + d)


def tp4_parts(x, w):
    return [
        F.linear(part.contiguous(), weight.contiguous())
        for part, weight in zip(x.chunk(4, -1), w.chunk(4, -1), strict=True)
    ]


class AscendExpertDown(AscendGroupedLinear):
    @dataclass(kw_only=True, slots=True)
    class Config(AscendGroupedLinear.Config):
        pass

    def forward(self, input_RI, offsets_E):
        # Dispatch once over EP4. Retain four local partials through the
        # weighted combine, because the sampler adds its shared expert first.
        grouped = super()._grouped_mm
        return torch.cat(
            [
                grouped(
                    input_RI=part.contiguous(),
                    weight_EOI=weight.contiguous(),
                    offsets_E=offsets_E,
                )
                for part, weight in zip(
                    input_RI.chunk(4, -1), self.weight.chunk(4, -1), strict=True
                )
            ],
            -1,
        )


class AscendSharedExpert(SigmoidGatedFeedForward):
    @dataclass(kw_only=True, slots=True)
    class Config(SigmoidGatedFeedForward.Config):
        pass

    def forward(self, x):
        gate_up, gate = self._gather_shared_input_and_compute_projections(x)
        remat.recompute_needs_tensor(gate_up, gate)
        parts = tp4_parts(self.activation_fn(gate_up), self.w2.weight)
        return torch.cat(parts, -1) * gate.sigmoid()


# TODO: Generalize the reduction tree to other TP degrees while preserving
# the BF16 rounding order of the corresponding vLLM-Ascend collective.
class AscendTP4MoE(MoE):
    @dataclass(kw_only=True, slots=True)
    class Config(MoE.Config):
        pass

    def forward(self, x_TD, **kwargs):
        partial = super().forward(x_TD, **kwargs)
        # shared_add is a saved remat region. The unwrapped reduction
        # needs its real output when the enclosing block is recomputed.
        remat.recompute_needs_tensor(partial)
        return tp4_sum(partial.chunk(4, -1))


class _Route(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, k):
        import torch_npu

        # Match vLLM-Ascend's BF16 gate GEMM with FP32 output. HiMidLoLinear
        # upcasts both operands to FP32 on NPU.
        logits = torch.mm(x, w.t(), out_dtype=torch.float32)
        p, ids, _ = torch_npu.npu_moe_gating_top_k(
            logits,
            k=k,
            k_group=1,
            group_count=1,
            group_select_mode=1,
            renorm=1,
            norm_type=0,
            out_flag=False,
            routed_scaling_factor=1.0,
            eps=1e-20,
            bias=None,
        )
        ids = ids.long()
        ctx.save_for_backward(x, w, ids, p.float())
        ctx.mark_non_differentiable(ids)
        return p.to(x.dtype), ids, logits

    @staticmethod
    def backward(ctx, grad, _, aux_grad):
        x, w, ids, p = ctx.saved_tensors
        # Renormalized selected probabilities are a softmax over selected logits.
        dz = p * (grad.float() - (grad.float() * p).sum(-1, keepdim=True))
        full = aux_grad + dz.new_zeros((len(x), len(w))).scatter_(1, ids, dz)
        return (full @ w.float()).to(x.dtype), full.t() @ x.float(), None


class AscendIndependentRouter(FlashNextRouter):
    @dataclass(kw_only=True, slots=True)
    class Config(FlashNextRouter.Config):
        pass

    def forward(
        self,
        x_TD,
        expert_bias_E=None,
        *,
        padding_mask_T=None,
        aux_loss_denominator=None,
        **kwargs,
    ):
        if kwargs or expert_bias_E is not None:
            raise ValueError("Expected independent Qwen4 routing without bias")
        w = self.gate.weight
        p, ids, logits = _Route.apply(x_TD, w, self.top_k)
        routing = torch.zeros((len(x_TD), len(w)), dtype=torch.bool, device=x_TD.device)
        routing.scatter_(1, ids, True)
        if self.training:
            valid = (
                routing
                if padding_mask_T is None
                else routing & ~padding_mask_T[:, None]
            )
            if not remat.is_recomputing():
                self.tokens_per_expert_E.add_(valid.sum(0))
            if self.aux_loss is not None:
                p = self.aux_loss(
                    self.score_func(logits),
                    valid,
                    carrier=p,
                    padding_mask_T=padding_mask_T,
                    denominator=aux_loss_denominator,
                )
        return p, ids, routing


class _Recurrent(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, a, b, a_log, dt):
        from fla_npu.ops.ascendc import recurrent_gated_delta_rule

        ctx.save_for_backward(q, k, v, a, b, a_log, dt)
        # One right-padded document, no shared history or rollout state.
        opts = {"device": a.device, "dtype": torch.int32}
        h = torch.zeros((2, 32, 128, 128), device=a.device, dtype=torch.float32)
        return recurrent_gated_delta_rule(
            q,
            k,
            v,
            h,
            g=a.contiguous(),
            beta=b.contiguous(),
            scale=128**-0.5,
            actual_seq_lengths=torch.tensor([0, len(a)], **opts),
            ssm_state_indices=torch.ones(len(a), **opts),
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
            A_log=a_log.float().contiguous(),
            dt_bias=dt.float().contiguous(),
        )

    @staticmethod
    def backward(ctx, grad):
        # The recurrent inference operator has no VJP. Rebuild the equivalent
        # causal recurrence with the differentiable chunk implementation.
        with torch.enable_grad():
            xs = [x.detach().requires_grad_() for x in ctx.saved_tensors]
            q, k, v, a, b, a_log, dt = xs
            g = -a_log.float().exp() * F.softplus(a.float() + dt.float())
            out = _ChunkGDN.apply(
                *(x.transpose(0, 1).unsqueeze(0).contiguous() for x in (q, k, v)),
                g.unsqueeze(0),
                b.sigmoid().float().unsqueeze(0),
                None,
                "BNSD",
            )
            return torch.autograd.grad(out[0], xs, grad)


class _Convolve(torch.autograd.Function):
    @staticmethod
    def forward(ctx, raw, w):
        from fla_npu.ops.ascendc import causal_conv1d_fn

        ctx.save_for_backward(raw, w)
        opts = {"device": raw.device, "dtype": torch.int32}
        return causal_conv1d_fn(
            raw,
            w.t().contiguous(),
            None,
            conv_states=raw.new_zeros((2, w.shape[1] - 1, len(w))),
            query_start_loc=torch.tensor([0, len(raw)], **opts),
            cache_indices=torch.ones(1, **opts),
            has_initial_state=None,
            activation="silu",
            pad_slot_id=-1,
            null_block_id=0,
            head_num=64,
        )

    @staticmethod
    def backward(ctx, grad):
        from fsdp_turbo.ops.npu.causal_conv1d_ascendc import AscendCCausalConv1dFunction

        with torch.enable_grad():
            x, w = [u.detach().requires_grad_() for u in ctx.saved_tensors]
            heads, _ = AscendCCausalConv1dFunction.apply(
                x.unsqueeze(0), w, 64, None, None, None, "silu"
            )
            return torch.autograd.grad(heads[0], (x, w), grad)


class _Norm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, z, w, eps):
        from vllm_ascend.ops.triton.layernorm_gated import layer_norm_fwd_npu

        ctx.save_for_backward(x, z, w)
        ctx.eps = eps
        norm = torch.empty_like(x)
        layer_norm_fwd_npu(
            x.reshape(-1, 128),
            w.contiguous(),
            None,
            eps,
            z=z.reshape(-1, 128),
            group_size=None,
            norm_before_gate=True,
            is_rms_norm=True,
            activation="sigmoid",
            out=norm.reshape(-1, 128),
        )
        return norm

    @staticmethod
    def backward(ctx, grad):
        with torch.enable_grad():
            x, z, w = [u.detach().requires_grad_() for u in ctx.saved_tensors]
            norm = x.float() * torch.rsqrt(
                x.float().square().mean(-1, keepdim=True) + ctx.eps
            )
            out = norm * w.float() * z.float().sigmoid()
            return (*torch.autograd.grad(out, (x, z, w), grad), None)


class AscendRecurrentGDN(GDN):
    @dataclass(kw_only=True, slots=True)
    class Config(GDN.Config):
        pass

    def forward(self, x_TD, attention_metadata=None):
        projections = (self.in_proj_q, self.in_proj_k, self.in_proj_v)
        raw = F.linear(x_TD, torch.cat([p.weight for p in projections]))
        w = torch.cat([p.weight for p in (self.conv_q, self.conv_k, self.conv_v)])
        heads = _Convolve.apply(raw, w.squeeze(1).to(raw.dtype))
        q, k, v = heads.transpose(0, 1).split((16, 16, 32), 1)
        out = _Recurrent.apply(
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            self.in_proj_a(x_TD),
            self.in_proj_b(x_TD),
            self.A_log,
            self.dt_bias,
        )
        z = self.in_proj_z(x_TD).view(-1, 32, 128)
        return tp4_sum(
            tp4_parts(
                _Norm.apply(out, z, self.norm.weight, self.norm.eps).flatten(1),
                self.out_proj.weight,
            )
        )


class _Combine(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y, gate):
        from vllm_ascend.ops.triton.qwen4_exp.hc import combine_final

        ctx.save_for_backward(y, gate)
        out = combine_final(x.contiguous(), y.contiguous(), gate.contiguous(), 4)
        # Keep the block boundary free of views for FSDP pre-backward hooks.
        return out.clone() if out._base is not None else out

    @staticmethod
    def backward(ctx, grad):
        y, gate = ctx.saved_tensors
        g = grad.view(-1, 4, 2048).float()
        dy = (g * gate.float().unsqueeze(-1)).sum(1).to(y.dtype)
        dg = (g * y.float().unsqueeze(1)).sum(-1).to(gate.dtype)
        return grad, dy, dg


class AscendSamplerResidual(GatedResidual):
    @dataclass(kw_only=True, slots=True)
    class Config(GatedResidual.Config):
        pass

    def forward(self, x_TC):
        from cann_ops_transformer.ops.mhc.text_gated_residual.text_gated_residual import (
            text_gated_residual,
        )

        gate = self.block_inject_weight
        pieces = [
            text_gated_residual(
                part.unsqueeze(0).contiguous(),
                self.input_mix_weight_down.weight,
                self.input_mix_weight_up.weight,
                None if gate is None else gate.weight,
                channels=self.num_streams,
                gamma=self.hc_norm.weight.float(),
                eps=self.hc_norm.eps,
            )
            for part in x_TC.split(128)
        ]
        if gate is None:
            return torch.cat(pieces, dim=1).squeeze(0)
        mix, write = zip(*pieces, strict=True)
        return torch.cat(mix, 1)[0], x_TC, torch.cat(write, 1)[0]


def _inject(update_TD, residual_TC, write_TS):
    return _Combine.apply(residual_TC, update_TD, write_TS)


class AscendTextPolicy(Qwen38FlashNextModel):
    @dataclass(kw_only=True, slots=True)
    class Config(Qwen38FlashNextModel.Config):
        pass

    def __init__(self, config):
        from torchtitan_ascend.device import require_device
        from torchtitan_ascend.models.qwen3_8_flash_next.attention import QSAAttention

        require_device("Ascend950", feature="Qwen4 TP4 policy scoring")
        super().__init__(config)
        self._rope_layer = next(
            name
            for name, layer in self.layers.items()
            if isinstance(layer.attention, QSAAttention)
        )

    def _forward_streams(self, x_TC, positions, attention_metadata, **kwargs):
        rope = self.layers[self._rope_layer].attention.rope
        cache = rope._reshape_cache(x_TC, kwargs["document_positions"])
        return super()._forward_streams(x_TC, cache, attention_metadata, **kwargs)

    def preprocess_inputs(self, input_dict, **kwargs):
        if input_dict["positions"].numel() != 3072:
            raise ValueError("Qwen4 GRPO requires a single 3072-token document slot")
        validate_documents(
            input_dict["positions"],
            seq_len=3072,
            padding_mask=input_dict.get("padding_mask"),
        )
        return super().preprocess_inputs(input_dict, **kwargs)


def align_model(model):
    from torchtitan_ascend.overrides.common.moe.token_dispatcher import (
        npu_token_dispatcher,
    )

    from .consistent_ple import AscendSamplerBlock, AscendSamplerPLE
    from .consistent_qsa import AscendSamplerQSA

    apply_overrides(
        OverrideConfig(
            imports=[
                (override_target(npu_grouped_linear), {"direct_weight_grad": True}),
                override_target(npu_token_dispatcher),
                override_target(npu_offset_norm),
            ]
        ),
        model,
    )
    model.hyper_connection_mixer = derive(
        model.hyper_connection_mixer, AscendSamplerResidual.Config
    )
    for i, layer in enumerate(model.layers):
        layer.attn_hyper_connection = derive(
            layer.attn_hyper_connection,
            AscendSamplerResidual.Config,
            residual_update=Function.Config(fn=_inject),
        )
        layer.mlp_hyper_connection = derive(
            layer.mlp_hyper_connection,
            AscendSamplerResidual.Config,
            residual_update=Function.Config(fn=_inject),
        )
        if isinstance(layer.attention, GDN.Config):
            layer.attention = derive(layer.attention, AscendRecurrentGDN.Config)
        else:
            layer.attention = derive(layer.attention, AscendSamplerQSA.Config)
        moe = layer.feed_forward
        moe.router = derive(moe.router, AscendIndependentRouter.Config)
        moe.shared_experts = derive(moe.shared_experts, AscendSharedExpert.Config)
        experts = moe.routed_experts
        experts.w2 = derive(experts.w2, AscendExpertDown.Config)
        layer.feed_forward = derive(moe, AscendTP4MoE.Config)
        if layer.ple is not None:
            model.layers[i] = derive(
                layer,
                AscendSamplerBlock.Config,
                ple=derive(layer.ple, AscendSamplerPLE.Config),
            )
    return model
