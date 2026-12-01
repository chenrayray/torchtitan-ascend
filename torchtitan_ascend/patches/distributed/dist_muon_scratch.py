# Copyright (c) Meta Platforms, Inc. and affiliates.
# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
# Adapted from TorchTitan #5677 for v0.4.0. See LICENSE-BSD-3-Clause.

"""Backport the DistMuon scratch and Newton-Schulz lifetimes to v0.4.0.

The Newton-Schulz body also expands per-step coefficient schedules
(shared triples and schedules share one implementation, numerically
equivalent to the upstream loop).
"""

from collections.abc import Callable
from dataclasses import dataclass
from functools import wraps
from typing import ClassVar, TYPE_CHECKING

from torchtitan_ascend.overrides.dist_muon import _ns_coefficients_by_step
from torchtitan_ascend.patches import patch


@patch(
    target="torchtitan.distributed.flex_shard._optimizer_reshard_runtime:_reserve_tensor",
    kind="replace",
    deferred=True,
)
def _patch_reserve_tensor(original):
    import torch

    def _reserve_tensor(
        tensor: torch.Tensor | None,
        *,
        numel: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        """Prepare a tensor's fixed capacity without retaining backing storage."""
        if tensor is None or tensor.numel() < numel:
            tensor = torch.empty(numel, dtype=dtype, device=device)
        if (storage := tensor.untyped_storage()).nbytes():
            storage.resize_(0)
        return tensor

    return _reserve_tensor


@patch(
    target="torchtitan.distributed.flex_shard._optimizer_reshard_runtime:_BufferSlot",
    kind="replace",
    deferred=True,
)
def _patch_buffer_slot(original):
    import torch
    from torchtitan.distributed.flex_shard import _optimizer_reshard_runtime as runtime

    @dataclass(slots=True)
    class _BufferSlot(original):
        if TYPE_CHECKING:
            buffers: dict[runtime._BufferKey, runtime._ReservedBuffers]

        # Drop the v0.4.0 dataclass field and its per-slot set factory.
        _recorded_compute_streams: ClassVar[set[torch.Stream]]
        _tensors: tuple[torch.Tensor, ...] = ()

        def reserve(
            self,
            requirements: dict[runtime._BufferKey, runtime._BufferRequirements],
            *,
            device_handle=None,
            compute_stream=None,
            transfer_stream=None,
        ) -> None:
            # v0.4.0 passes stream arguments here. Only allocate() needs real storage.
            for (device, dtype), required in requirements.items():
                key = (device, dtype)
                if key not in self.buffers:
                    self.buffers[key] = runtime._ReservedBuffers()
                reserved = self.buffers[key]
                if required.storage_exchange_numel is not None:
                    reserved.storage_exchange = runtime._reserve_tensor(
                        reserved.storage_exchange,
                        numel=required.storage_exchange_numel,
                        dtype=dtype,
                        device=device,
                    )
                if required.compute_exchange_numel is not None:
                    reserved.compute_exchange = runtime._reserve_tensor(
                        reserved.compute_exchange,
                        numel=required.compute_exchange_numel,
                        dtype=dtype,
                        device=device,
                    )
                if required.storage_scratch_numel is not None:
                    reserved.storage_scratch = runtime._reserve_tensor(
                        reserved.storage_scratch,
                        numel=required.storage_scratch_numel,
                        dtype=dtype,
                        device=device,
                    )
                if required.compute_scratch_numel is not None:
                    reserved.compute_scratch = runtime._reserve_tensor(
                        reserved.compute_scratch,
                        numel=required.compute_scratch_numel,
                        dtype=dtype,
                        device=device,
                    )
            self._tensors = tuple(
                tensor
                for reserved in self.buffers.values()
                for tensor in (
                    reserved.storage_exchange,
                    reserved.compute_exchange,
                    reserved.compute_scratch,
                    reserved.storage_scratch,
                )
                if tensor is not None
            )

        def allocate(self) -> None:
            """Regrow cached tensors on the current caller stream before use."""
            for tensor in self._tensors:
                size = tensor.numel() * tensor.element_size()
                if (storage := tensor.untyped_storage()).nbytes() != size:
                    storage.resize_(size)

        def release(self) -> None:
            """Free accelerator storage, retaining host storage and tensor metadata."""
            for tensor in self._tensors:
                if (
                    tensor.device.type != "cpu"
                    and (storage := tensor.untyped_storage()).nbytes()
                ):
                    storage.resize_(0)

        # v0.4.0 run() calls this hook on the caller stream before any work.
        def record_compute_stream(self, stream) -> None:
            self.allocate()

    # Pickle resolves the installed class at the original module path.
    _BufferSlot.__module__ = original.__module__
    _BufferSlot.__qualname__ = original.__qualname__

    return _BufferSlot


@patch(
    target="torchtitan.distributed.flex_shard._optimizer_reshard_runtime:_BucketedRedistributionRuntime.release_buffers",
    kind="polyfill",
    deferred=True,
)
def _patch_release_buffers(original):
    def release_buffers(self):
        self._local_slot.release()
        if self._context is not None:
            for slot in self._context.slots:
                slot.buffers.release()

    return release_buffers


@patch(
    target="torchtitan.distributed.flex_shard.dist_muon:DistMuon.step",
    kind="replace",
    deferred=True,
)
def _patch_step(original):
    import torch

    @wraps(original)
    @torch.no_grad()
    def step(self, closure: Callable[[], float] | None = None) -> float | None:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        self._preflight_step()
        self._redistribution_runtime.run(
            self._bucket_plans,
            local_tensor_spec=self._local_tensor_spec,
            prepare=self._prepare_local,
            compute=self._compute_update,
            finalize=self._apply_update,
        )
        self._redistribution_runtime.release_buffers()
        return loss

    return step


@patch(
    target="torchtitan.distributed.flex_shard.dist_muon:_zeropower_via_newtonschulz",
    kind="replace",
    deferred=True,
)
def _patch_newton_schulz(original):
    import torch

    @wraps(original)
    def _zeropower_via_newtonschulz(
        update: torch.Tensor,
        *,
        ns_coefficients: tuple[float, float, float]
        | tuple[tuple[float, float, float], ...],
        ns_steps: int,
        eps: float,
    ) -> torch.Tensor:
        """Compute Muon's approximate polar factor without optimizer state."""
        coefficients_by_step = _ns_coefficients_by_step(ns_coefficients, ns_steps)
        result = update.to(dtype=torch.bfloat16, copy=True)
        transposed = result.shape[-2] > result.shape[-1]
        if transposed:
            result = result.transpose(-2, -1)
        result.div_(result.norm(dim=(-2, -1), keepdim=True).clamp_min(eps))

        if result.ndim == 2:
            for a, b, c in coefficients_by_step:
                gram = result @ result.T
                gram_update = torch.addmm(gram, gram, gram, beta=b, alpha=c)
                del gram
                result = torch.addmm(result, gram_update, result, beta=a)
                del gram_update
        else:
            original_shape = result.shape
            matrices = result.reshape(-1, *original_shape[-2:])
            # The loop replaces matrices; do not retain the initial BF16 storage.
            del result
            # Batched kernels and independent matrix calls can use different BF16
            # reduction orders.
            for a, b, c in coefficients_by_step:
                gram = matrices @ matrices.transpose(-2, -1)
                gram_update = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
                del gram
                matrices = torch.baddbmm(matrices, gram_update, matrices, beta=a)
                del gram_update
            result = matrices.reshape(original_shape)

        return result.transpose(-2, -1) if transposed else result

    return _zeropower_via_newtonschulz
