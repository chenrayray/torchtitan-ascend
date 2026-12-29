# SPDX-License-Identifier: BSD-3-Clause
# Copyright 2026 Huawei Technologies Co., Ltd
"""Install the Torch storage adapter when HyperParallel FSDP is selected."""

from contextlib import contextmanager
from functools import cache, wraps

from torchtitan_ascend.extensions.hyper_parallel.fsdp import param

from ..registry import patch


def _torch_storage_adapter(original):
    """Select the Torch storage adapter for parameters with Ascend metadata."""

    def construct(*args, **kwargs):
        if isinstance(kwargs.get("source_shard_info"), param.TorchSourceShardMetaInfo):
            return param.HSDPParamAdapter(*args, **kwargs)
        return original(*args, **kwargs)

    return construct


@contextmanager
def _head_backwards(module, *, run_backward, outer_backward_follows):
    from torchtitan.distributed.fsdp_lifecycle import _PartialBackwardHooks

    scheduler = module.hsdp_scheduler
    scheduler.lazy_init()
    ctx = scheduler.scheduler_ctx
    state = scheduler.hsdp_state
    owners = ctx.all_hsdp_schedulers
    forward = scheduler.reshard_after_forward
    backward = state.reshard_after_backward
    sync = state.reduce_grads
    last = ctx.is_last_backward

    def before_last_forward():
        module.set_requires_gradient_sync(sync, recurse=False)

    try:
        # Hyper's root callback visits every registered scheduler, including
        # decoder layers whose backward is still pending. Only the standalone
        # head participates in these inner forwards and backwards.
        if outer_backward_follows:
            ctx.all_hsdp_schedulers = [scheduler]
            module.set_is_last_backward(False)
        module.set_reshard_after_forward(False, recurse=False)
        module.set_reshard_after_backward(False, recurse=False)
        module.set_requires_gradient_sync(False, recurse=False)
        # Hyper attaches output hooks in the head's forward hook.
        yield _PartialBackwardHooks(before_last_forward, lambda output: output)
    finally:
        ctx.all_hsdp_schedulers = owners
        module.set_is_last_backward(last)
        module.set_requires_gradient_sync(sync, recurse=False)
        module.set_reshard_after_forward(forward, recurse=False)
        module.set_reshard_after_backward(backward, recurse=False)
        if (run_backward and backward) or (not run_backward and forward):
            module.reshard()


def _partial_backwards(original):
    from hyper_parallel.core.fully_shard.api import HSDPModule

    @wraps(original)
    def dispatch(module, *, run_backward, outer_backward_follows):
        handler = _head_backwards if isinstance(module, HSDPModule) else original
        return handler(
            module,
            run_backward=run_backward,
            outer_backward_follows=outer_backward_follows,
        )

    return dispatch


@cache
def apply_hyper_fsdp_patch() -> None:
    """Use Torch storage for parameters created by HyperParallel FSDP."""
    install = patch(
        target="hyper_parallel.core.fully_shard.hsdp_state:HSDPParamV2",
        kind="replace",
    )(_torch_storage_adapter)
    install()
    lifecycle = patch(
        target="torchtitan.distributed.fsdp_lifecycle:fsdp_partial_backwards"
    )(_partial_backwards)
    lifecycle()
