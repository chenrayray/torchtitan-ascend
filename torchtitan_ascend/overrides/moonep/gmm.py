# SPDX-License-Identifier: BSD-3-Clause
"""Select active MoonEP groups for BF16 and quantized grouped matmuls."""

from dataclasses import dataclass

import torch


def copy_group_ends(group_end_offsets, num_valid_rows):
    """Return the packed CPU tensor and its copy event as dispatch metadata.

    The last group end includes padding. Append the true row count so the
    host can distinguish an empty final slot from one with routed tokens.
    """
    offsets_and_count = torch.cat((group_end_offsets, num_valid_rows.view(1)))
    if offsets_and_count.device.type == "cpu":
        return offsets_and_count, None
    host_offsets_and_count = torch.empty_like(
        offsets_and_count, device="cpu", pin_memory=True
    )
    host_offsets_and_count.copy_(offsets_and_count, non_blocking=True)
    return host_offsets_and_count, torch.npu.current_stream().record_event()


@dataclass(frozen=True)
class ActiveGroups:
    """Compact MoonEP home groups and migration slots in dispatch order.

    Each range is (bank, start, stop) in the home (0) or prefetch (1) bank.
    """

    ends: torch.Tensor
    padded: bool
    ranges: tuple[tuple[int, int, int], ...]

    @classmethod
    def build(cls, group_end_offsets, num_valid_rows, device):
        # The dispatcher pads the last end to the GEMM capacity. Discard
        # zero-token slots, then attach padding to the last live expert.
        group_ends = group_end_offsets.tolist()
        valid_row_count = int(num_valid_rows)
        num_local_experts = len(group_ends) // 2
        active_ends, weight_ranges = [], []
        for group_index, group_end in enumerate(group_ends):
            valid_end = min(group_end, valid_row_count)
            if valid_end <= (active_ends[-1] if active_ends else 0):
                continue
            active_ends.append(valid_end)
            bank, slot = divmod(group_index, num_local_experts)
            if weight_ranges:
                prev_bank, prev_start, prev_stop = weight_ranges[-1]
                if bank == prev_bank and slot == prev_stop:
                    weight_ranges[-1] = (bank, prev_start, slot + 1)
                    continue
            weight_ranges.append((bank, slot, slot + 1))
        row_capacity = group_ends[-1]
        if active_ends:
            active_ends[-1] = row_capacity
        active_offsets = torch.tensor(active_ends, dtype=torch.int64, device="cpu")
        return cls(
            ends=active_offsets.to(device, non_blocking=True),
            padded=valid_row_count < row_capacity,
            ranges=tuple(weight_ranges),
        )

    def select(self, projection, *, allow_weight_view: bool):
        """Select active weights in dispatch order.

        A view is valid only until another layer reuses the workspace.
        A graph retained across layers must own an independent copy.
        """
        home_weights = projection.home
        if not self.ranges:
            return home_weights.new_empty((0, *home_weights.shape[1:]))
        weight_banks = (home_weights, projection.pool.weights)
        weight_slices = [
            weight_banks[bank][start:stop] for bank, start, stop in self.ranges
        ]
        if allow_weight_view and len(weight_slices) == 1:
            return weight_slices[0]
        return torch.cat(weight_slices)

    def scatter_bank(self, active_grads, target_bank, grad_buffer):
        """Restore one bank's gradient order and clear unused slots."""
        grad_offset = next_slot = 0
        for bank, start, stop in self.ranges:
            num_slots = stop - start
            if bank == target_bank:
                if start > next_slot:
                    grad_buffer[next_slot:start].zero_()
                grad_buffer[start:stop].copy_(
                    active_grads[grad_offset : grad_offset + num_slots]
                )
                next_slot = stop
            # The compact gradient contains both banks in dispatch order.
            grad_offset += num_slots
        if next_slot < grad_buffer.size(0):
            grad_buffer[next_slot:].zero_()
