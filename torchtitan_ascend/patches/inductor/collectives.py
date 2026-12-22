# SPDX-License-Identifier: BSD-3-Clause
"""Preserve collective lifetimes in the experimental NPU compiler."""

from functools import wraps

from torchtitan_ascend.patches import patch


@patch(
    target="torch_npu._inductor.triton_experimental.lowering:_register_npu_inductor_fallbacks",
    kind="wrap",
    deferred=True,
)
def collective_lowerings(original):
    import torch
    from torch._inductor import lowering
    from torch_npu._inductor.triton_experimental import lowering as npu_lowering

    def broadcast_layout(fx_node, *args, **kwargs):
        # Native broadcast lowering calls broadcast_, which needs contiguous
        # HCCL storage. Preserve that requirement for transposed NPU inputs.
        if args[0].get_device().type == "npu":
            return lowering.require_contiguous(fx_node, *args, **kwargs)
        return lowering.constrain_to_fx_strides(fx_node, *args, **kwargs)

    def wait_layout(fx_node, *args, **kwargs):
        inp = args[0]
        if isinstance(inp, (list, tuple)):
            inp = next(iter(inp), None)
        if inp is not None and inp.get_device().type == "npu":
            # A layout copy before wait loses the storage holding the work.
            return args, kwargs
        return lowering.constrain_to_fx_strides(fx_node, *args, **kwargs)

    @wraps(original)
    def register(*args, **kwargs):
        # The fallback blacklist includes collectives. Exempt them during
        # registration so upstream IR retains mutation and volatile reads.
        is_lowering_fallback = npu_lowering.is_lowering_fallback

        def preserve_collectives(op):
            if lowering.in_namespace(op, "_c10d_functional"):
                return False
            return is_lowering_fallback(op)

        npu_lowering.is_lowering_fallback = preserve_collectives
        try:
            result = original(*args, **kwargs)
        finally:
            npu_lowering.is_lowering_fallback = is_lowering_fallback
        ops = torch.ops._c10d_functional
        lowering.add_layout_constraint(ops.broadcast, broadcast_layout)
        lowering.add_layout_constraint(ops.wait_tensor, wait_layout)
        if hasattr(ops, "wait_tensors"):
            lowering.add_layout_constraint(ops.wait_tensors, wait_layout)
        return result

    return register
