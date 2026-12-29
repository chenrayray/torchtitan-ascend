# Copyright (c) 2026, Huawei Technologies Co., Ltd
# SPDX-License-Identifier: BSD-3-Clause
"""Match NPU functional broadcast's eager layout during graph capture."""

from torchtitan_ascend.patches import patch


def _register_npu_broadcast_fake():
    import torch
    from torch._subclasses.fake_impls import (
        _is_op_registered_to_fake_rule,
        register_op_impl,
    )
    from torch.compiler import config

    if not torch.distributed.is_available():
        return
    op = torch.ops._c10d_functional.broadcast.default
    if _is_op_registered_to_fake_rule(op):
        return

    @register_op_impl(op)
    def broadcast(fake_mode, func, input, src, group_name):
        if input.device.type != "npu":
            return NotImplemented
        # Eager broadcast returns a contiguous clone. Preserving a transposed
        # input's strides here makes a compiled reshape reorder that clone.
        with fake_mode:
            return torch.empty_like(input, memory_format=torch.contiguous_format)

    # Old AOTAutograd and FX graphs already encode the wrong reshape strides.
    tag = "torchtitan-ascend-broadcast-layout-v1"
    previous = config.cache_key_tag
    if tag not in previous.split("|"):
        config.cache_key_tag = f"{previous}|{tag}" if previous else tag


@patch(
    target="torch_npu.utils._dynamo:_register_npu_broadcast_fake",
    kind="polyfill",
    deferred=True,
)
def broadcast_layout(original):
    _register_npu_broadcast_fake()
    return _register_npu_broadcast_fake
