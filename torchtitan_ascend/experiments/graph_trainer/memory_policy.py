# SPDX-License-Identifier: BSD-3-Clause
"""Ascend/NPU operator save-set extensions for GraphTrainer SAC memory policies."""

from __future__ import annotations

import logging
from collections.abc import Iterable

from torchtitan.distributed.fsdp import get_fsdp_reshard_after_forward_policy
from torchtitan.experiments.graph_trainer.memory_policy import (
    _find_fsdp_unshard_save_nodes,
    _get_default_save_ops,
    _make_default_memory_policy,
    tag_sac_policy,
)
from torchtitan.experiments.graph_trainer.registry import register_memory_policy

ASCEND_MEMORY_POLICY = "ascend_default"

logger = logging.getLogger(__name__)

# ATen ops that stay un-decomposed on PrivateUse1/NPU or are omitted from
# PyTorch's default compute-intensive op list.
# - torch_npu registers PrivateUse1/AutogradPrivateUse1 kernels for
#   ``aten.matmul.default`` (unlike CUDA/CPU where CompositeImplicitAutograd
#   decomposes it to ``aten.mm`` before make_fx), so it must be saved explicitly
#   to avoid recomputing every forward linear projection in backward.
_ATEN_NPU_SAVE_OP_PATHS: tuple[str, ...] = (
    "aten.matmul.default",
    "aten.baddbmm.default",
)

# Heavy native ``torch_npu`` compute ops saved under default SAC on Ascend.
# ``npu.npu_rms_norm.default`` is intentionally excluded so RMSNorm stays
# recomputable (matching upstream TorchTitan SAC), avoiding saving ``[T, D]``
# normalized activations across every layer.
_NPU_COMPUTE_INTENSIVE_OP_PATHS: tuple[str, ...] = (
    "torchtitan_ascend.varlen_attention.default",
    "torchtitan_ascend.attn_res_fwd.default",
    "torchtitan_ascend.causal_conv1d_fwd.default",
    "torchtitan_ascend.kda_fwd.default",
    "npu.npu_grouped_matmul.default",
    "npu.npu_grouped_matmul.List",
    "npu.npu_fusion_attention.default",
    "npu.npu_sparse_flash_attention.default",
    "npu.npu_lightning_indexer.default",
    "npu.npu_fused_causal_conv1d.default",
    "npu.npu_recurrent_gated_delta_rule.default",
    "npu.npu_recurrent_gated_delta_rule_functional.default",
)

# MoE token routing / permutation ops kept saved by default on Ascend to avoid
# re-running token scatter/gather during backward.
_NPU_MOE_ROUTING_OP_PATHS: tuple[str, ...] = (
    "npu.npu_moe_token_permute.default",
    "npu.npu_moe_token_permute_with_routing_map.default",
    "npu.npu_moe_token_unpermute.default",
    "npu._npu_moe_token_unpermute.default",
    "npu.npu_moe_token_unpermute_with_routing_map.default",
    "npu._npu_moe_token_unpermute_with_routing_map.default",
)

_BUILTIN_ASCEND_SAVE_OP_PATHS: tuple[str, ...] = (
    *_ATEN_NPU_SAVE_OP_PATHS,
    *_NPU_COMPUTE_INTENSIVE_OP_PATHS,
    *_NPU_MOE_ROUTING_OP_PATHS,
)

# Open registry so Ascend custom-op modules declare their own SAC save
# membership alongside the op definition instead of hardcoding model ops here.
_REGISTERED_ASCEND_SAVE_OP_SPECS: list[str | object] = []
_REGISTERED_ASCEND_SAVE_OP_KEYS: set[str | object] = set()


def _is_valid_op_target(target: object) -> bool:
    import torch

    return isinstance(target, (torch._ops.OpOverload, torch._ops.HigherOrderOperator))


def _normalize_op_path(spec: str) -> str:
    path = spec.strip().removeprefix("torch.ops.")
    parts = path.split(".")
    if len(parts) < 2 or not all(parts):
        raise ValueError(
            "Ascend SAC save op path must be a dotted torch.ops path "
            f"(e.g. 'ns.op.default'), got {spec!r}"
        )
    return path


def register_ascend_save_ops(*op_specs: str | object) -> None:
    """Register Ascend custom ops to keep saved under the Ascend SAC policy.

    Each entry may be an ``OpOverload`` / ``HigherOrderOperator`` or a dotted
    ``torch.ops`` path (such as ``"torchtitan_ascend.kda_fwd.default"``).
    """
    for spec in op_specs:
        if isinstance(spec, str):
            normalized: str | object = _normalize_op_path(spec)
        elif _is_valid_op_target(spec):
            normalized = spec
        else:
            raise TypeError(
                "Ascend SAC save op must be an OpOverload, HigherOrderOperator, "
                f"or dotted torch.ops path, got {type(spec).__name__}: {spec!r}"
            )
        if normalized not in _REGISTERED_ASCEND_SAVE_OP_KEYS:
            _REGISTERED_ASCEND_SAVE_OP_KEYS.add(normalized)
            _REGISTERED_ASCEND_SAVE_OP_SPECS.append(normalized)


def _resolve_op_specs(op_specs: Iterable[str | object]) -> set:
    import torch

    ops = set()
    for spec in op_specs:
        if not isinstance(spec, str):
            if not _is_valid_op_target(spec):
                raise TypeError(
                    "Ascend SAC save op must be an OpOverload or HigherOrderOperator, "
                    f"got {type(spec).__name__}: {spec!r}"
                )
            ops.add(spec)
            continue

        path = _normalize_op_path(spec)
        obj: object = torch.ops
        try:
            for part in path.split("."):
                obj = getattr(obj, part)
        except AttributeError:
            logger.debug("Skipping unavailable Ascend SAC save op %r", path)
            continue

        if not _is_valid_op_target(obj):
            raise ValueError(
                f"Ascend SAC save op {path!r} resolved to {type(obj).__name__}, "
                "expected an OpOverload or HigherOrderOperator "
                "(did you omit the overload such as '.default'?)"
            )
        ops.add(obj)
    return ops


def get_ascend_save_ops() -> set:
    """Return the resolved Ascend/NPU ops added to upstream default SAC."""
    return _resolve_op_specs(
        (*_BUILTIN_ASCEND_SAVE_OP_PATHS, *_REGISTERED_ASCEND_SAVE_OP_SPECS)
    )


def extend_default_save_ops(upstream_save_ops: set) -> set:
    """Merge Ascend/NPU save ops into upstream GraphTrainer's default save set."""
    save_ops = set(upstream_save_ops)
    save_ops.update(get_ascend_save_ops())
    return save_ops


@register_memory_policy(ASCEND_MEMORY_POLICY)
def ascend_default_memory_policy_pass(gm, *, config):
    """Apply upstream SAC rules with the Ascend operator save set."""
    reshard = get_fsdp_reshard_after_forward_policy(
        config.parallelism.fsdp_reshard_after_forward,
        pp_enabled=config.parallelism.pipeline_parallel_degree > 1,
    )
    save_ops = extend_default_save_ops(_get_default_save_ops())
    tag_sac_policy(
        gm,
        policy_fn=_make_default_memory_policy(save_ops),
        force_save_nodes=None if reshard else _find_fsdp_unshard_save_nodes(gm),
    )
    return gm
