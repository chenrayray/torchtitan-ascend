# SPDX-License-Identifier: BSD-3-Clause
"""Ownership of sparse gradients for materialized Qwen4 host tables."""

import gc
import weakref

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Shard

from torchtitan_ascend.overrides.qwen4.host_ple import (
    HostNGramTable,
    HostVocabAdam,
    ledger_of,
)


def test_host_table_and_ledger_follow_parameter_lifetime(tmp_path):
    dist.init_process_group(
        "gloo", init_method=(tmp_path / "rendezvous").as_uri(), rank=0, world_size=1
    )
    try:
        mesh = init_device_mesh("cpu", (1,), mesh_dim_names=("dp",))
        table = HostNGramTable.Config(
            num_embeddings=8,
            embedding_dim=2,
            param_init={"weight": torch.nn.init.zeros_},
        ).build()
        table.row_mesh = mesh
        table.weight = torch.nn.Parameter(
            DTensor.from_local(table.weight.detach(), mesh, [Shard(0)])
        )
        table.init_states()
        optimizer = HostVocabAdam.Config(pattern="weight").build(params=[table.weight])
        weight = weakref.ref(table.weight)
        ledger = weakref.ref(table.host_ledger)
        assert ledger_of(table.weight.detach()) is None

        del table
        assert weight() is not None
        assert ledger_of(weight()) is ledger()
        del optimizer
        gc.collect()
        assert weight() is None
        assert ledger() is None
    finally:
        dist.destroy_process_group()
