# SPDX-License-Identifier: BSD-3-Clause
"""Use the DSv4 update RMS coefficient of 0.18 for DistMuon."""

from torchtitan_ascend.patches.registry import patch


@patch(
    target=(
        "torchtitan.distributed.flex_shard.dist_muon:" "_adjust_muon_learning_rate"
    ),
    kind="wrap",
    deferred=True,
)
def _patch_adjust_muon_lr(original):
    def adjust(lr, adjust_lr_fn, compute_matrix_shape):
        if adjust_lr_fn == "match_rms_adamw_dsv4":
            # DSv4/DSv4.1 rescale the update RMS to 0.18; keep other
            # adjust_lr_fn modes (including match_rms_adamw) untouched.
            return original(lr, "match_rms_adamw", compute_matrix_shape) * 0.18 / 0.2
        return original(lr, adjust_lr_fn, compute_matrix_shape)

    return adjust
