# SPDX-License-Identifier: BSD-3-Clause
"""Scope every c10d group's store keys to the current torchrun attempt by bumping
``_world.group_count`` with ``TORCHELASTIC_RESTART_COUNT * 1000`` before the first
``init_process_group``, so a restarted worker never reads the previous generation's stale
HCCL/Gloo keys (EI0015; see patches/README.md)."""

import os

from torchtitan_ascend.patches import patch

_BUMPED_FOR_ATTEMPT = False


def _bump_group_count_for_attempt() -> None:
    global _BUMPED_FOR_ATTEMPT
    if _BUMPED_FOR_ATTEMPT:
        return
    _BUMPED_FOR_ATTEMPT = True
    restart_count = int(os.environ.get("TORCHELASTIC_RESTART_COUNT", "0"))
    if restart_count > 0:
        from torch.distributed import distributed_c10d

        # *1000 keeps attempts' names clear of each other (names need only be unique).
        distributed_c10d._world.group_count += restart_count * 1000


def _wrap_init_process_group(original):
    def init_process_group(*args, **kwargs):
        _bump_group_count_for_attempt()
        return original(*args, **kwargs)

    return init_process_group


@patch(target="torch.distributed:init_process_group", deferred=True)
def facade_init_process_group(original):
    """Rebind the facade torchtitan calls through (star-import copies it early)."""
    return _wrap_init_process_group(original)


@patch(
    target="torch.distributed.distributed_c10d:init_process_group",
    deferred=True,
)
def c10d_init_process_group(original):
    """Rebind the module entry for direct c10d callers (e.g. FSDP's default mesh)."""
    return _wrap_init_process_group(original)
