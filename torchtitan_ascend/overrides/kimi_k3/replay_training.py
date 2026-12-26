# SPDX-License-Identifier: BSD-3-Clause
"""Kimi training resource ownership for activation swapping and URMA."""

from contextlib import ExitStack

import torch
from torchtitan.distributed import ParallelismContext
from torchtitan.training_engine import TrainingEngine


class AscendKimiTrainingEngine(TrainingEngine):
    parallelism_context: ParallelismContext
    model_parts: list[torch.nn.Module]

    def _initialize_model(self, *, hf_assets_path, create_seed_checkpoint=False):
        from torchtitan_ascend.overrides.kimi_k3.op_replay import KimiOpReplayConfig

        if isinstance(self.config.activation_remat, KimiOpReplayConfig):
            from fsdp_turbo.utils.device import set_accelerator_compatible

            set_accelerator_compatible(torch.npu)
        super()._initialize_model(
            hf_assets_path=hf_assets_path, create_seed_checkpoint=create_seed_checkpoint
        )

    def _initialize_forward_backward(self):
        self._urma_domain = ExitStack()
        try:
            if self.config.use_urma:
                from deep_ep_experimental.ep_gmm_fused import udma_group

                group = self.parallelism_context.get_mesh("ep").get_group()
                self._urma_domain.enter_context(udma_group(group=group))
            super()._initialize_forward_backward()
        except BaseException:
            self._urma_domain.close()
            raise

    def optim_step(self):
        grad_norm = super().optim_step()
        for model in self.model_parts:
            manager = getattr(model, "op_replay_manager", None)
            if manager is not None:
                manager.step_end()
        return grad_norm

    def close(self):
        try:
            super().close()
        finally:
            if hasattr(self, "_urma_domain"):
                self._urma_domain.close()
