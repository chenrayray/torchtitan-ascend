# SPDX-License-Identifier: BSD-3-Clause
"""Use the native NPU fallback for ``aten.split_with_sizes_copy`` during GraphTrainer compilation."""

from __future__ import annotations

import os

from contextlib import contextmanager


CACHE_KEY_TAG = "torchtitan-ascend-splitv-v2"
_FALLBACK_ENV = "TORCHTITAN_ASCEND_FALLBACK_SPLIT_WITH_SIZES_COPY"

_ATEN_IMPL_LIB = None


def is_split_with_sizes_copy_fallback_enabled() -> bool:
    """Return whether the NPU SplitV fallback is enabled for GraphTrainer compiles."""
    raw = os.getenv(_FALLBACK_ENV)
    if raw is None:
        return True
    value = raw.strip().lower()
    if value in ("1", "true", "yes"):
        return True
    if value in ("0", "false", "no"):
        return False
    raise ValueError(
        f"{_FALLBACK_ENV} must be one of 0/1/true/false/yes/no, got {raw!r}."
    )


def _split_with_sizes_copy(input, split_sizes, dim=0):
    import torch

    outputs = []
    for size in split_sizes:
        shape = list(input.shape)
        shape[dim] = size
        outputs.append(input.new_empty(shape))
    torch.ops.aten.split_with_sizes_copy.out(input, split_sizes, dim, out=outputs)
    return outputs


def ensure_split_with_sizes_copy_privateuse1_impl():
    """Register the missing PrivateUse1 kernel for aten::split_with_sizes_copy.default."""
    global _ATEN_IMPL_LIB
    import torch
    from torch._dynamo.convert_frame import compile_lock

    with compile_lock:
        if not torch._C._dispatch_has_kernel_for_dispatch_key(
            "aten::split_with_sizes_copy", "PrivateUse1"
        ):
            # The dispatcher retains this kernel only while the Library is alive.
            _ATEN_IMPL_LIB = torch.library.Library("aten", "IMPL", "PrivateUse1")
            _ATEN_IMPL_LIB.impl("split_with_sizes_copy", _split_with_sizes_copy)


def _apply_split_with_sizes_copy_fallback():
    """Called under the Inductor compile lock, after backend initialization."""
    import torch
    from torch._inductor import lowering
    from torch._inductor.decomposition import (
        decompositions,
        extra_random_decomps,
        fast_random_decomps,
    )

    aten = torch.ops.aten
    target_ops = (
        aten.split_with_sizes_copy.out,
        aten.split_with_sizes_copy.default,
    )

    ensure_split_with_sizes_copy_privateuse1_impl()

    # 1. Remove both overloads from Inductor's decomposition table so AOTAutograd
    #    does not decompose them before Inductor lowering runs.
    removed = False
    for table in (decompositions, extra_random_decomps):
        for op in target_ops:
            if table.pop(op, None) is not None:
                removed = True
    if removed:
        # select_decomp_table() returns the @functools.cache'd fast_random_decomps()
        # dict by default; invalidate it so the pruned table takes effect immediately.
        fast_random_decomps.cache_clear()

    # 2. Register FallbackKernel lowerings for both overloads (upstream only
    #    registers .out; AOTAutograd functionalization emits .default, which
    #    dispatches to torch_npu's native split_with_sizes_copy.out / aclnnSplitWithSize).
    for op in target_ops:
        lowering.make_fallback(op, override_decomp=True, warn=False)


@contextmanager
def split_with_sizes_copy_fallback(*, enabled=None):
    """Apply the fallback for one GraphTrainer compilation and restore its state."""
    if enabled is None:
        enabled = is_split_with_sizes_copy_fallback_enabled()
    if not enabled:
        yield
        return

    import torch

    # Finish backend initialization before taking the registry snapshot.
    import torch_npu._inductor  # noqa: F401
    from torch._dynamo.convert_frame import compile_lock
    from torch._inductor import lowering
    from torch._inductor.decomposition import (
        decompositions,
        extra_random_decomps,
        fast_random_decomps,
    )
    from torch.compiler import config as compiler_config

    ops = (
        torch.ops.aten.split_with_sizes_copy.out,
        torch.ops.aten.split_with_sizes_copy.default,
    )
    # Share PyTorch's reentrant lock with ordinary Inductor compilations.
    # Lowering changes need an explicit cache version to bypass old Slice artifacts.
    with (
        compile_lock,
        compiler_config.patch(
            cache_key_tag=f"{compiler_config.cache_key_tag}|{CACHE_KEY_TAG}"
        ),
    ):
        tables = (decompositions, extra_random_decomps, lowering.lowerings)
        missing = object()
        snapshots = [{op: table.get(op, missing) for op in ops} for table in tables]
        sets = (lowering.needs_realized_inputs, lowering.fallbacks)
        memberships = [[op for op in ops if op in registry] for registry in sets]
        try:
            _apply_split_with_sizes_copy_fallback()
            yield
        finally:
            for table, snapshot in zip(tables, snapshots, strict=True):
                for op, value in snapshot.items():
                    if value is missing:
                        table.pop(op, None)
                    else:
                        table[op] = value
            for registry, previous in zip(sets, memberships, strict=True):
                for op in ops:
                    registry.discard(op)
                registry.update(previous)
            fast_random_decomps.cache_clear()
