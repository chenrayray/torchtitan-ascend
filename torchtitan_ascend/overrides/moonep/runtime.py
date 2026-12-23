# SPDX-License-Identifier: BSD-3-Clause
"""Temporary expert transport buffers using MoonEP public Ascend interfaces."""

from __future__ import annotations

import hashlib
import logging
import os
import socket
import time
from types import SimpleNamespace
from typing import Any

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor

from .settings import MoonEPConfig, validate_endpoint

logger = logging.getLogger(__name__)
_runtime: MoonEPRuntime | None = None
_retired = False


def local_weight(weight):
    """FSDP2 may expose a local Parameter or an unsharded DTensor."""
    return weight.to_local() if isinstance(weight, DTensor) else weight


def _projection(full_projection, **kwargs):
    from moonep.buffer import projection_home_slice, projection_slot_slice

    home, slots = projection_home_slice(full_projection), projection_slot_slice(
        full_projection
    )
    num_elements_per_group = home.shape[1] * home.shape[2]
    group_indices = torch.cat(
        tuple(
            torch.arange(group_slice.shape[0], device=group_slice.device)
            + (group_slice.storage_offset() - full_projection.storage_offset())
            // num_elements_per_group
            for group_slice in (home, slots)
        )
    )
    return SimpleNamespace(
        full_projection=full_projection,
        home=home,
        slots=slots,
        group_indices=group_indices,
        **kwargs,
    )


def _fingerprint(state_value):
    return int.from_bytes(
        hashlib.sha256(state_value.encode()).digest()[:8], "little"
    ) % (2**63)


def _bootstrap_gather(ep_group, device, state_values):
    local_state = torch.tensor(state_values, dtype=torch.int64, device=device)
    gathered_states = torch.empty(
        ep_group.size() * len(state_values), dtype=torch.int64, device=device
    )
    dist.all_gather_into_tensor(gathered_states, local_state, group=ep_group)
    return gathered_states.view(ep_group.size(), -1).cpu().tolist()


def _bootstrap_leader_address(ep_group, device, master_addr, master_port):
    """Use the EP leader's routable source address, including on non-master nodes."""
    state = [0] * 18
    address_error = None
    if dist.get_rank(ep_group) == 0:
        try:
            family, _, _, _, target = socket.getaddrinfo(
                master_addr, master_port, type=socket.SOCK_DGRAM
            )[0]
            with socket.socket(family, socket.SOCK_DGRAM) as route:
                route.connect(target)
                address = route.getsockname()[0]
            packed = socket.inet_pton(family, address)
            state[1] = int(family == socket.AF_INET6)
            state[2 : 2 + len(packed)] = packed
        except OSError as error:
            state[0], address_error = 1, error
    leader_state = _bootstrap_gather(ep_group, device, state)[0]
    if leader_state[0]:
        raise ValueError(
            "Cannot resolve the MoonEP leader's bootstrap address"
        ) from address_error
    ipv6 = bool(leader_state[1])
    return socket.inet_ntop(
        socket.AF_INET6 if ipv6 else socket.AF_INET,
        bytes(leader_state[2 : 18 if ipv6 else 6]),
    )


def _bootstrap_endpoint(ep_group, device, endpoint):
    # GROUP_RANK identifies a torchrun node even when containers share a hostname.
    node_id = os.environ.get("GROUP_RANK")
    node_id = (
        f"torchrun:{node_id}"
        if node_id is not None
        else f"hostname:{socket.gethostname()}"
    )
    endpoint_error = None
    try:
        endpoint = validate_endpoint(endpoint) if endpoint is not None else None
    except ValueError as validation_error:
        endpoint_error = validation_error
    rank_states = _bootstrap_gather(
        ep_group,
        device,
        [
            _fingerprint(node_id),
            _fingerprint(str(endpoint)),
            int(endpoint_error is not None),
        ],
    )
    if any(rank_state[2] for rank_state in rank_states):
        raise ValueError(
            "Invalid MoonEP shmem_ip_port on an EP rank"
        ) from endpoint_error
    if len({rank_state[1] for rank_state in rank_states}) != 1:
        raise ValueError(
            "MoonEP EP ranks must use the same shmem_ip_port or all use automatic bootstrap"
        )
    if endpoint is not None:
        return endpoint
    if len({rank_state[0] for rank_state in rank_states}) == 1:
        return None
    # All ranks take this second collective, including ranks with invalid env.
    master_addr, master_port = os.environ.get("MASTER_ADDR"), os.environ.get(
        "MASTER_PORT"
    )
    bootstrap_port = None
    try:
        if not master_addr or not master_port:
            raise ValueError(
                "Multi-host MoonEP requires shmem_ip_port or MASTER_ADDR and MASTER_PORT"
            )
        host_literal = (
            f"[{master_addr}]"
            if ":" in master_addr and not master_addr.startswith("[")
            else master_addr
        )
        leader_rank = dist.get_global_rank(ep_group, 0)
        bootstrap_port = int(master_port) + 1 + leader_rank
        endpoint = validate_endpoint(f"tcp://{host_literal}:{bootstrap_port}")
    except ValueError as validation_error:
        endpoint_error = validation_error
    rank_states = _bootstrap_gather(
        ep_group, device, [_fingerprint(str(endpoint)), int(endpoint_error is not None)]
    )
    if any(rank_state[1] for rank_state in rank_states):
        raise ValueError(
            "Invalid MoonEP MASTER_ADDR/MASTER_PORT on an EP rank; set shmem_ip_port explicitly"
        ) from endpoint_error
    if len({rank_state[0] for rank_state in rank_states}) != 1:
        raise ValueError(
            "MoonEP EP ranks derived different bootstrap endpoints; set shmem_ip_port explicitly"
        )
    assert (
        master_addr is not None
        and master_port is not None
        and bootstrap_port is not None
    )
    leader_address = _bootstrap_leader_address(
        ep_group, device, master_addr, int(master_port)
    )
    host_literal = f"[{leader_address}]" if ":" in leader_address else leader_address
    return validate_endpoint(f"tcp://{host_literal}:{bootstrap_port}")


class MoonEPRuntime:
    """Share one transport workspace across all expert layers on this process."""

    def __init__(
        self,
        ep_group,
        num_max_tokens_per_rank,
        hidden_dim,
        top_k,
        num_experts,
        **options,
    ):
        self.resource_key = (
            ep_group,
            num_max_tokens_per_rank,
            hidden_dim,
            top_k,
            num_experts,
        )
        self.communication_options = MoonEPConfig(**options).options()
        self.ep_group = ep_group
        self.ep_rank = dist.get_rank(ep_group)
        self.num_experts = num_experts
        self.num_local_experts = num_experts // ep_group.size()
        self.weight_projections = []
        self.gradient_pools = []
        self.buffer: Any = None
        self.owns_heap = self.started = self.closed = self.incomplete = False

    def allocate(self, projection_shapes):
        """Register all communication and gradient resources before heap initialization."""
        if self.closed:
            raise RuntimeError("MoonEP runtime is closed")
        if self.owns_heap:
            if self.incomplete or self.projection_shapes != projection_shapes:
                raise ValueError(
                    "MoonEP allocation is incomplete or has different projection shapes"
                )
            return
        from moonep import Buffer, ShmemRuntime
        from moonep.buffer import create_full_grad_and_reduce_buffer, create_full_weight

        if ShmemRuntime.is_initialized():
            raise RuntimeError("MoonEP requires ownership of the process SHMEM runtime")
        _, num_max_tokens_per_rank, hidden_dim, top_k, num_experts = self.resource_key
        self.owns_heap = self.incomplete = True
        self.projection_shapes = projection_shapes
        if self.communication_options["planning_use_udma"]:
            logger.warning(
                "MoonEP planning uses MTE; planning_use_udma does not enable UDMA planning"
            )
        self.trace("allocate.buffer.begin")
        self.buffer = self._create(
            "buffer",
            Buffer,
            S=num_max_tokens_per_rank,
            H=hidden_dim,
            K=top_k,
            E=num_experts,
            B=self.num_local_experts,
            num_ep_ranks=self.ep_group.size(),
            group=self.ep_group,
            explicitly_destroy=True,
            use_udma=self.communication_options["use_udma"],
            planning_use_udma=self.communication_options["planning_use_udma"],
            grad_reduce_use_udma=self.communication_options["grad_reduce_use_udma"],
            num_sms=self.communication_options["num_sms"],
            comm_stream_priority=self.communication_options["comm_stream_priority"],
        )
        self.trace("allocate.buffer.end")
        if self.communication_options["allocation_diagnostics"]:
            logger.warning(
                "MoonEP rank=%d buffer_symmetric_bytes=%d",
                self.ep_rank,
                self.buffer.symmetric_footprint,
            )
        # The public builders copy just this rank's slices. Expanded scalars
        # supply the logical tables without materializing all remote experts.
        zero = torch.zeros((), dtype=torch.float32, device="npu")
        weight_zero = zero.to(torch.bfloat16)
        ranks = self.ep_group.size()
        slots = self.num_local_experts
        for shape in projection_shapes:
            layout = (num_experts, slots, *shape, self.ep_rank, ranks)
            self.trace("allocate.weight.begin", str(shape))
            weight = self._create(
                "weight",
                create_full_weight,
                *layout,
                weight_zero.expand(num_experts, *shape),
            )
            self.trace("allocate.grad.begin", str(shape))
            grad, reduce_buffer = self._create(
                "gradient",
                create_full_grad_and_reduce_buffer,
                *layout,
                zero.expand(num_experts, *shape),
                zero.expand(ranks, slots, *shape),
            )
            projection = _projection(weight)
            pool = _projection(grad, reduce_carrier=reduce_buffer)
            self.weight_projections.append(projection)
            self.gradient_pools.append(pool)
            self.describe("weight", projection.home, projection.slots)
            self.describe("gradient", pool.home, pool.slots)
        self.incomplete = False

    def bind(self, w13, w2):
        """Reference modules, never a gathered Parameter that FSDP2 may replace."""
        return tuple(
            SimpleNamespace(**vars(projection), source=source)
            for projection, source in zip(
                self.weight_projections, (w13, w2), strict=True
            )
        )

    def stage_weights(self, projections):
        """The following dispatch publishes both homes before remote reads."""
        for projection in projections:
            weight = local_weight(projection.source.weight).detach()
            projection.home.view_as(weight).copy_(weight)

    def start(self):
        """Freeze descriptors after every layer has initialized its buffers."""
        if not self.started:
            from moonep import ShmemRuntime

            if self.closed or self.incomplete or not self.weight_projections:
                raise RuntimeError(
                    "Initialize MoonEP expert pools before starting SHMEM"
                )
            if ShmemRuntime.is_initialized():
                raise RuntimeError(
                    "Another owner initialized SHMEM before MoonEP start"
                )
            enable_udma = (
                self.communication_options["use_udma"]
                or self.communication_options["planning_use_udma"]
            )
            endpoint = _bootstrap_endpoint(
                self.ep_group,
                self.weight_projections[0].home.device,
                self.communication_options["shmem_ip_port"],
            )
            self.trace("bootstrap.begin", str(endpoint or "uid"))
            self.incomplete = True
            ShmemRuntime.init_with_buffer(
                group=self.ep_group,
                ip_port=endpoint,
                enable_udma=enable_udma,
                qp_count=self.communication_options["qp_count"] if enable_udma else 0,
            )
            self.incomplete = False
            self.started = True
            self.trace("bootstrap.end")
            logger.info(
                "MoonEP active: EP=%d, S=%d, E=%d, %s",
                self.ep_group.size(),
                self.resource_key[1],
                self.num_experts,
                self.communication_options,
            )

    def trace(self, stage, detail=""):
        """Optional host progress markers; synchronized markers deliberately serialize work."""
        if self.communication_options.get("trace") or self.communication_options.get(
            "trace_sync"
        ):
            if self.communication_options.get("trace_sync"):
                torch.npu.synchronize()
            logger.warning(
                "MoonEP rank=%d t=%.6f %s %s",
                self.ep_rank,
                time.monotonic(),
                stage,
                detail,
            )

    def _create(self, role, builder, *args, **kwargs):
        try:
            return builder(*args, **kwargs)
        except Exception:
            if self.communication_options["allocation_diagnostics"]:
                logger.exception(
                    "MoonEP allocation failed: role=%s rank=%d EP=%d E=%d shapes=%s; resources retained for process exit",
                    role,
                    self.ep_rank,
                    self.ep_group.size(),
                    self.num_experts,
                    self.projection_shapes,
                )
            raise

    def describe(self, role, *tensors):
        if self.communication_options["allocation_diagnostics"]:
            logger.warning(
                "MoonEP rank=%d allocation=%s shapes=%s physical_tensor_bytes=%d",
                self.ep_rank,
                role,
                [tuple(tensor.shape) for tensor in tensors],
                sum(tensor.nbytes for tensor in tensors),
            )

    def call(self, method, *args, **kwargs):
        """Order consumers after the communication event on the current stream."""
        async_finish = self.communication_options["async_finish"]
        self.trace(f"{method}.submit")
        result = getattr(self.buffer, method)(
            *args, **kwargs, async_finish=async_finish
        )
        if async_finish:
            event = result[-1] if isinstance(result, tuple) else result
            self.trace(f"{method}.wait")
            event.wait()
            if method == "dispatch":
                return result[:-1]
        self.trace(f"{method}.return")
        return result

    def _shmem_barrier(self):
        """Drain device work, then take the SHMEM barrier that also completes pending RMA for remote readers."""
        from moonep import ShmemRuntime

        torch.npu.synchronize()
        ShmemRuntime.barrier(group=self.ep_group)

    def prefetch(self, comm_plan, weight_projections):
        """Fetch all projections in consumption order with a single submission."""
        self.call(
            "prefetch_projections",
            plan=comm_plan,
            projections=tuple(p.full_projection for p in weight_projections),
        )
        return (
            (projection.full_projection, projection.group_indices)
            for projection in weight_projections
        )

    def reduce(self, comm_plan, grouped_weight_grads, weight_dtypes):
        """Publish FP32 slots and return independent, original-dtype home gradients."""
        for grad_pool, grouped_grad in zip(
            self.gradient_pools, grouped_weight_grads, strict=True
        ):
            grad_pool.home.copy_(grouped_grad[: self.num_local_experts])
            grad_pool.slots.copy_(grouped_grad[self.num_local_experts :])
        self.trace("grad.publish.begin")
        grad_publish = self.communication_options["grad_publish"]
        if grad_publish in ("shmem_host", "strong"):
            self._shmem_barrier()
        if grad_publish in ("collective", "strong"):
            dist.all_reduce(
                torch.zeros(1, device=grouped_weight_grads[0].device),
                group=self.ep_group,
            )
        self.trace("grad.publish.end")
        self.call(
            "reduce_projection_grads",
            plan=comm_plan,
            projection_grads=tuple(
                (grad_pool.full_projection, grad_pool.reduce_carrier)
                for grad_pool in self.gradient_pools
            ),
        )
        return tuple(
            grad_pool.home.to(dtype=weight_dtype, copy=True)
            for grad_pool, weight_dtype in zip(
                self.gradient_pools, weight_dtypes, strict=True
            )
        )

    def close(self):
        """Drain work and use public teardown; uncertain construction requires process exit."""
        if self.closed:
            return
        if not self.owns_heap:
            self.closed = True
            return
        from moonep import ShmemRuntime
        from moonep.buffer import release_owned

        self.trace("close.begin")
        torch.npu.synchronize()
        if self.started:
            ShmemRuntime.finalize()
            self.started = False
        elif ShmemRuntime.is_initialized():
            raise RuntimeError(
                "SHMEM has another owner or incomplete startup; retain backing and exit"
            )
        if self.incomplete:
            raise RuntimeError(
                "MoonEP construction left uncertain allocations; retain resources and exit"
            )
        # The public builders register all physical chunks and projection views.
        self.incomplete = True
        self.buffer.destroy()  # Surface any failure before releasing the backing.
        release_owned(buffers=(self.buffer,))
        if not self.buffer.destroyed:
            raise RuntimeError("MoonEP Buffer release failed; exit the process")
        self.incomplete = False
        self.gradient_pools.clear()
        self.weight_projections.clear()
        self.closed = True
        self.trace("close.end")


def get_runtime(
    ep_group, num_max_tokens_per_rank, hidden_dim, top_k, num_experts, **options
):
    """Share one process runtime; all layers must use identical communication settings."""
    global _runtime
    resource_key = (ep_group, num_max_tokens_per_rank, hidden_dim, top_k, num_experts)
    communication_options = MoonEPConfig(**options).options()
    if _retired:
        raise RuntimeError("Start a fresh process for a new MoonEP runtime")
    if _runtime is None:
        if ep_group.size() < 2 or num_experts % ep_group.size():
            raise ValueError(
                "MoonEP requires EP > 1 and an expert count divisible by EP"
            )
        _runtime = MoonEPRuntime(*resource_key, **communication_options)
    elif (
        _runtime.resource_key != resource_key
        or _runtime.communication_options != communication_options
        or _runtime.closed
    ):
        raise ValueError(
            "All MoonEP layers must share shapes, EP group and communication settings"
        )
    return _runtime


def current_runtime():
    """Return the initialized process runtime."""
    if _runtime is None:
        raise RuntimeError("Initialize MoonEP model buffers before dispatch")
    return _runtime


def close_runtime():
    """Release MoonEP before the process group; public teardown is not a re-init contract."""
    global _runtime, _retired
    if _runtime is not None:
        _runtime.close()
        from .ops import _plans

        _plans.clear()
        _runtime = None
        _retired = True
