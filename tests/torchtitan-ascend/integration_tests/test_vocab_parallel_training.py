# SPDX-License-Identifier: BSD-3-Clause
"""Check Hy4 training and Host vocabulary replication on four A5 NPUs."""

import math
import os
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from torch.distributed.elastic.utils.distributed import get_free_port


def _train(rank, port, dump_folder):
    os.environ.update(
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        RANK=str(rank),
        LOCAL_RANK=str(rank),
        WORLD_SIZE="4",
        LOCAL_WORLD_SIZE="4",
    )
    from torchtitan_ascend import setup

    setup()
    from torchtitan_ascend_recipes.models.hy4_flash import hy4_flash_debugmodel_npu
    from torchtitan_ascend_recipes.models.vocab_parallel import apply_vocab_parallel

    base = hy4_flash_debugmodel_npu()
    base.dump_folder = str(dump_folder)
    # A change due only to AdamW decay must not count as a dense update.
    base.optim.optimizer.optimizers[0].weight_decay = 0.0
    config = apply_vocab_parallel(
        base,
        vocab_parallel_size=2,
        vp_plan={"host_by_cpu": True},
        vocab_fsdp_plan={
            "param_dtype": base.training.mixed_precision_param,
            "reduce_dtype": base.training.mixed_precision_reduce,
        },
    )
    trainer = config.build()
    try:
        model = trainer.engine.model_parts[0]
        table = model.layers["1"].engram_layer.multi_head_embedding.embedding
        assert table.weight.to_local().device.type == "cpu"
        assert table.weight.device_mesh["vp"].size() == 2
        weights = [table.weight, model.lm_head.weight]
        before = [p.to_local().detach().clone() for p in weights]
        metrics = trainer.metrics_processor
        with patch.object(metrics, "log", wraps=metrics.log) as log:
            trainer.train()
        assert log.call_count == config.training.steps
        for call in log.call_args_list:
            step, loss, peak, norm = call.args
            print(f"rank={rank} step={step} loss={loss} grad_norm={norm}", flush=True)
            assert all(math.isfinite(value) for value in (loss, peak, norm))
        assert trainer.engine.num_completed_steps == config.training.steps
        for old, param in zip(before, weights, strict=True):
            updated = param.to_local()
            assert torch.isfinite(updated).all()
            assert not torch.equal(old, updated)
        shard = table.weight.to_local().detach()
        replicas = [torch.empty_like(shard) for _ in range(2)]
        dist.all_gather(
            replicas, shard, group=table.weight.device_mesh.get_group("vdp")
        )
        assert torch.equal(*replicas)
    finally:
        trainer.close()
        dist.destroy_process_group()


@pytest.mark.npu
@pytest.mark.multi_gpu
def test_hy4_host_vocab_training(tmp_path):
    if not hasattr(torch, "npu") or torch.npu.device_count() < 4:
        pytest.skip("requires four Ascend 950 devices")
    if not torch.npu.get_device_name(0).startswith("Ascend950"):
        pytest.skip("Hy4 FP8 embedding requires Ascend 950")
    torch.multiprocessing.spawn(_train, args=(get_free_port(), tmp_path), nprocs=4)
