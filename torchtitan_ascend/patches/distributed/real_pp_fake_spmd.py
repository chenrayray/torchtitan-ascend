# SPDX-License-Identifier: BSD-3-Clause
"""Run TorchTitan ``real_pp_fake_spmd`` pipelines over the NPU backend.

Three gaps appear when the physical pipeline group runs over HCCL while the
logical SPMD world is fake:

- ``_init_real_pp_fake_spmd`` creates the real PP group with a hardcoded
  NCCL backend and an NCCL-only eager ``device_id``; CPU-only NPU builds
  ship without NCCL, so group creation raises immediately. HCCL is the NPU
  collective, and ``device_id`` has no consumer outside the NCCL2 eager-init
  path (torchtitan's regular NPU init never passes it).
- ``set_pg_timeouts`` synchronizes through ``dist.barrier(device_ids=...)``
  on the default group. The fake default group has no backend for the NPU
  accelerator device, so the barrier raises; the timeout update itself is a
  local option change, so the sync is simply skipped on fake default groups.
- The DTensor RNG tracker is lazily created at the first random op and then
  broadcasts the device RNG state over the default group. The fake default
  group has no NPU backend, so the broadcast raises; on a fake group the
  broadcast would not change any state anyway, so the tracker is created
  without the state sync.

Remove when TorchTitan selects the pipeline group backend from the active
device module and guards the timeout barrier and tracker state sync for
fake groups.
"""

from torchtitan_ascend.patches import patch


@patch(
    target="torch.distributed.distributed_c10d:_new_process_group_helper",
    kind="wrap",
    deferred=True,
)
def real_pp_hccl_group(original):
    def _new_process_group_helper(*args, **kwargs):
        if str(kwargs.get("group_name")) == "torchtitan_real_pp":
            device_id = kwargs.get("device_id")
            if device_id is not None and device_id.type == "npu":
                # CPU-only NPU builds ship without NCCL; hccl is the NPU
                # collective. device_id eager-init is an NCCL2 concept.
                if kwargs.get("backend") == "nccl":
                    kwargs["backend"] = "hccl"
                kwargs["device_id"] = None
        return original(*args, **kwargs)

    return _new_process_group_helper


@patch(
    target="torchtitan.distributed.utils:set_pg_timeouts",
    kind="wrap",
    deferred=True,
)
def skip_fake_default_group_barrier(original):
    import torch.distributed as dist
    import torch.distributed.distributed_c10d as c10d

    def set_pg_timeouts(timeout, parallelism_context):
        default_group_backend = str(c10d._world.pg_map[c10d._get_default_group()][0])
        if default_group_backend != "fake":
            return original(timeout, parallelism_context)

        # The fake default group has no backend for the accelerator device,
        # so the upstream barrier raises. The timeout update is a local
        # option change on every rank; collectives on the real PP group only
        # start after initialization, so the pre-timeout sync is dropped.
        groups = [
            mesh.get_group()
            for mesh in parallelism_context.get_all_one_dimensional_meshes().values()
        ] + [None]
        for group in groups:
            dist.set_timeout(timeout, group)

    return set_pg_timeouts


@patch(
    target="torch.distributed.tensor._random:OffsetBasedRNGTracker.__init__",
    kind="wrap",
    deferred=True,
)
def skip_fake_group_rng_state_sync(original):
    import torch.distributed.distributed_c10d as c10d

    # Name mirrors the patched OffsetBasedRNGTracker.__init__.
    def __init__(self, device_mesh, run_state_sync: bool = True):  # noqa: N807
        if run_state_sync:
            default_group_backend = str(
                c10d._world.pg_map[c10d._get_default_group()][0]
            )
            if default_group_backend == "fake":
                # The fake default group has no backend for the accelerator
                # device, so the state-sync broadcast raises. Fake broadcasts
                # do not transport state, so the sync is a no-op here anyway.
                run_state_sync = False
        return original(self, device_mesh, run_state_sync)

    return __init__
