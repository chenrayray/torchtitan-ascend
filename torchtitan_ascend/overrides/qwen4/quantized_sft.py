# SPDX-License-Identifier: BSD-3-Clause

"""Qwen4 full-parameter SFT with quantization-aware routed experts."""

import json
from dataclasses import dataclass
from functools import partial
from typing import cast, Literal

import numpy as np
import torch
from torch import nn
from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy
from torch.distributed.tensor import DTensor, Shard
from torch.nn import functional as F

from torchtitan_ascend.device import require_device
from torchtitan_ascend.models.qwen4.model import Qwen4TextModel
from torchtitan_ascend.models.qwen4.ple import Qwen4VocabEmbedding
from torchtitan_ascend.models.qwen4.vq4 import FrozenExperts, PTQ_INDEX_SHA256
from torchtitan_ascend.overrides.qwen4.mxfp8 import AscendQwen4MXFP8


def quantize_mxfp4(weight):
    import torch_npu

    return torch_npu.npu_dynamic_mx_quant(
        weight.contiguous(), dst_type=torch_npu.float4_e2m1fn_x2
    )


def mxfp4_matmul(inputs, packed, scale):
    import torch_npu

    activations, activation_scale = torch_npu.npu_dynamic_mx_quant(
        inputs.contiguous(), dst_type=torch.float8_e4m3fn
    )
    return torch_npu.npu_quant_matmul(
        activations,
        packed.transpose(-1, -2),
        scale.transpose(-3, -2),
        pertoken_scale=activation_scale,
        scale_dtype=torch_npu.float8_e8m0fnu,
        pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
        output_dtype=torch.bfloat16,
        group_sizes=[0, 0, 32],
        x2_dtype=torch_npu.float4_e2m1fn_x2,
    )


class _MXFP4Projection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, weight):
        ctx.save_for_backward(inputs, weight)
        padded = F.pad(inputs, (0, 0, 0, (-len(inputs)) % 16))
        return mxfp4_matmul(padded, *quantize_mxfp4(weight))[: len(inputs)]

    @staticmethod
    def backward(ctx, grad):
        inputs, weight = ctx.saved_tensors
        grad = grad.to(torch.bfloat16)
        dx = grad @ weight if ctx.needs_input_grad[0] else None
        dw = grad.T @ inputs if ctx.needs_input_grad[1] else None
        return dx, dw


class _VQ4StraightThrough(torch.autograd.Function):
    @staticmethod
    def forward(ctx, master, projected):
        ctx.master_dtype = master.dtype
        return projected

    @staticmethod
    def backward(ctx, grad):
        return grad.to(ctx.master_dtype), None


def _vq4_weight(source, layer, projection, expert, master):
    restored, _ = source.project(
        layer,
        projection,
        master.detach().float().cpu().numpy()[None, ...],
        slice(expert, expert + 1),
        device=master.device,
    )
    weight = torch.from_numpy(restored[0]).to(master.device, dtype=torch.bfloat16)
    return _VQ4StraightThrough.apply(master, weight)


def _per_expert(experts, layer, source, rows, active, counts, expert_ids):
    gate_up = experts.gate_up_proj.index_select(0, expert_ids)
    down = experts.down_proj.index_select(0, expert_ids)
    start, outputs = 0, []
    for position, expert in enumerate(active):
        end = start + counts[expert]
        if source is None:
            gate, up = _MXFP4Projection.apply(rows[start:end], gate_up[position]).chunk(
                2, dim=-1
            )
            output = _MXFP4Projection.apply(experts.act_fn(gate) * up, down[position])
        else:
            gate, up = F.linear(
                rows[start:end],
                _vq4_weight(source, layer, "gate_up_proj", expert, gate_up[position]),
            ).chunk(2, dim=-1)
            output = F.linear(
                experts.act_fn(gate) * up,
                _vq4_weight(source, layer, "down_proj", expert, down[position]),
            )
        outputs.append(output)
        start = end
    return torch.cat(outputs)


def _routed_forward(
    experts, layer, source, hidden, expert_indices, routing, *, mxfp8=None
):
    assignments = expert_indices.flatten()
    counts = torch.bincount(assignments.cpu(), minlength=experts.num_experts).tolist()
    active = [expert for expert, count in enumerate(counts) if count]
    if not active:
        zero = experts.gate_up_proj[:0].sum() + experts.down_proj[:0].sum()
        return hidden * 0 + (zero + routing.sum() * 0).to(hidden.dtype)
    order = torch.argsort(assignments, stable=True)
    num_choices = expert_indices.shape[-1]
    if mxfp8 is not None:
        output = mxfp8(experts, hidden, order, active, counts, num_choices)
    else:
        rows = hidden.index_select(0, order // num_choices)
        output = _per_expert(
            experts,
            layer,
            source,
            rows,
            active,
            counts,
            expert_indices.new_tensor(active),
        )
    combined = output * routing.flatten()[order, None]
    restored = torch.empty_like(combined).index_copy(0, order, combined)
    return (
        restored.reshape(*expert_indices.shape, hidden.shape[-1])
        .sum(dim=1, dtype=torch.float32)
        .to(hidden.dtype)
    )


def _local_expert_weights(param):
    if not isinstance(param, DTensor) or param.placements != (Shard(0),):
        raise ValueError(
            "Qwen4 VQ4 optimizer requires contiguous expert dimension sharding"
        )
    local = param.to_local()
    rank = param.device_mesh.get_local_rank()
    if param.shape[0] % param.device_mesh.size():
        raise ValueError("Expert count must divide evenly across the FSDP ranks")
    return local, slice(rank * local.size(0), (rank + 1) * local.size(0))


def _register_expert_rate_hooks(optimizer, specs):
    # The fixed ratio applies after AdamW moment normalization. Scaling the
    # gradient would also scale its moments and would not implement this rate.
    snapshots = []

    @torch.no_grad()
    def capture(_optimizer, _args, _kwargs):
        snapshots.clear()
        for param, columns, rows in specs:
            if param.grad is not None:
                local, _ = _local_expert_weights(param)
                snapshots.append(
                    (local, columns, rows, local[:, columns].index_select(0, rows))
                )

    @torch.no_grad()
    def restore_rate(_optimizer, _args, _kwargs):
        for local, columns, rows, before in snapshots:
            view = local[:, columns]
            adjusted = before.lerp(view.index_select(0, rows), 0.1)
            view.index_copy_(0, rows, adjusted)
        snapshots.clear()

    optimizer.register_step_pre_hook(capture)
    optimizer.register_step_post_hook(restore_rate)


class AscendQwen4QuantizedSFT(Qwen4TextModel):
    parameter_dtype = torch.float32
    sharded_compute_dtype = torch.bfloat16

    @dataclass(kw_only=True, slots=True)
    class Config(Qwen4TextModel.Config):
        mode: Literal["mxfp4", "vq4", "mxfp8"]
        vq4_experts_path: str = ""
        bf16_backward: bool = False

    def __init__(self, config):
        if config.bf16_backward and config.mode != "mxfp8":
            raise ValueError("The BF16 backward control requires MXFP8 forward")
        self._mxfp8: AscendQwen4MXFP8 | None = None
        if config.mode == "mxfp8":
            self._mxfp8 = AscendQwen4MXFP8(bf16_backward=config.bf16_backward)
        elif config.mode in ("mxfp4", "vq4"):
            require_device("Ascend950", feature="Qwen4 quantized expert SFT")
        else:
            raise ValueError(f"Unknown Qwen4 expert SFT mode: {config.mode}")
        self._vq4 = (
            FrozenExperts(config.vq4_experts_path) if config.mode == "vq4" else None
        )
        super().__init__(config)

    def _configure_trainable_parameters(self, config, weights, layer_types):
        del config, layer_types
        receipt = json.loads((weights / "qwen4_training_weights.json").read_bytes())
        expected = None if self._vq4 is None else PTQ_INDEX_SHA256
        if receipt.get("vq4_ptq_index_sha256") != expected:
            raise ValueError(
                "The prepared weights do not match the Qwen4 SFT precision"
            )
        model = cast(nn.Module, self)
        model.requires_grad_(True)
        self._expected_trainable = frozenset(
            name for name, _ in model.named_parameters()
        )
        for number, layer in enumerate(self.model.language_model.layers):
            experts = layer.mlp.experts
            experts.forward = partial(
                _routed_forward, experts, number, self._vq4, mxfp8=self._mxfp8
            )

    def _parallelize(self, parallelism_context):
        super()._parallelize(parallelism_context)
        if not parallelism_context.fsdp_enabled or not self._ple_vocab_shard:
            raise ValueError(
                "Quantized Qwen4 SFT requires FSDP2 and PLE vocabulary sharding"
            )
        if parallelism_context.get_mesh("dp_shard").size() != 8:
            raise ValueError("The Qwen4 quantized SFT recipe uses eight FSDP ranks")

    def _shard_vocab(self, embedding, mesh):
        return Qwen4VocabEmbedding(embedding, mesh, trainable=True)

    def _shard_layer_components(self, layer, kwargs):
        if self._vq4 is not None or self._mxfp8 is not None:
            # Both quantizers must see the FP32 master, before the parent BF16 cast.
            options = dict(kwargs)
            options["mp_policy"] = MixedPrecisionPolicy(
                param_dtype=None,
                reduce_dtype=torch.float32,
                cast_forward_inputs=False,
            )
            fully_shard(layer.mlp.experts, **options)

    @classmethod
    def _register_optimizer_hooks(cls, optimizers, model_parts, parallelism_context):
        super()._register_optimizer_hooks(optimizers, model_parts, parallelism_context)
        specifications: dict[int, list[tuple[torch.Tensor, slice, torch.Tensor]]] = {}
        for model in model_parts:
            if not isinstance(model, cls) or model._vq4 is None:
                continue
            for number, layer in enumerate(model.model.language_model.layers):
                for projection in ("gate_up_proj", "down_proj"):
                    param = getattr(layer.mlp.experts, projection)
                    local, span = _local_expert_weights(param)
                    masks = model._vq4.non_w2_rows(number, projection)
                    width = local.shape[1] // len(masks)
                    for plane, mask in enumerate(masks):
                        rows = np.flatnonzero(mask[span])
                        if rows.size:
                            columns = slice(plane * width, (plane + 1) * width)
                            specs = specifications.setdefault(id(param), [])
                            specs.append(
                                (
                                    param,
                                    columns,
                                    torch.as_tensor(rows, device=local.device),
                                )
                            )
        for optimizer in optimizers.optimizers:
            specs = [
                spec
                for group in optimizer.param_groups
                for param in group["params"]
                for spec in specifications.get(id(param), ())
            ]
            if specs:
                _register_expert_rate_hooks(optimizer, specs)
