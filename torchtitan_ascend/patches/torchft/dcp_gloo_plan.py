# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
#
# Adapted from TorchTitan components/checkpointer/dcp.py at 45e33cd.

"""Exchange synchronous DCP save plans over the checkpointer's Gloo group, keeping the plan
exchange off the HCCL world group where torch_npu object collectives break under recovery churn
(see patches/README.md)."""

from typing import Any

from torchtitan_ascend.patches import patch


@patch(
    target="torchtitan.components.checkpointer.dcp:CheckpointManager.dcp_save",
    deferred=True,
)
def gloo_plan_dcp_save(original):
    def dcp_save(
        self,
        state_dict: dict[str, Any],
        checkpoint_id: str,
        async_mode: Any,
        enable_garbage_collection: bool = False,
        to_hf: bool = False,
    ) -> Any:
        import torch.distributed.checkpoint as dcp
        from torchtitan.components.checkpointer.dcp import AsyncMode
        from torchtitan.tools.garbage_collector import GarbageCollector

        if async_mode != AsyncMode.DISABLED or self.pg is None or to_hf:
            return original(
                self,
                state_dict,
                checkpoint_id=checkpoint_id,
                async_mode=async_mode,
                enable_garbage_collection=enable_garbage_collection,
                to_hf=to_hf,
            )
        ret = dcp.save(
            state_dict,
            storage_writer=None,
            checkpoint_id=checkpoint_id,
            process_group=self.pg,
        )
        if enable_garbage_collection:
            GarbageCollector.collect("GC collection invoked by checkpointer.")
        return ret

    return dcp_save
