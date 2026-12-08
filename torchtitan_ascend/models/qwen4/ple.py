# SPDX-License-Identifier: Apache-2.0

"""Frozen vocabulary sharding for the Qwen4 PLE n-gram lookup."""

import torch
from torch import nn
from torch.distributed import all_gather_into_tensor, reduce_scatter_tensor
from torch.distributed.tensor import DTensor, Shard
from torch.nn import functional as F


class Qwen4FrozenVocabEmbedding(nn.Module):
    def __init__(self, table: nn.Embedding, mesh):
        super().__init__()
        if table.weight.requires_grad or table.padding_idx is not None:
            raise ValueError(
                "The Qwen4 PLE vocabulary table must be frozen and unpadded"
            )
        rows, width = table.weight.shape
        self.mesh_size = mesh.size()
        if rows % self.mesh_size:
            raise ValueError(
                "The PLE vocabulary must divide evenly across the FSDP ranks"
            )
        self.local_rows = rows // self.mesh_size
        self.start = mesh.get_local_rank() * self.local_rows
        self.group = mesh.get_group()
        local = table.weight.detach().narrow(0, self.start, self.local_rows)
        self.weight = nn.Parameter(
            DTensor.from_local(
                local,
                mesh,
                (Shard(0),),
                run_check=False,
                shape=torch.Size((rows, width)),
                stride=table.weight.stride(),
            ),
            requires_grad=False,
        )

    def forward(self, token_ids):
        # The recipe uses fixed-length padded microbatches across DP ranks.
        # Exchange each rank's requested IDs and reduce only the owning rows.
        flat = token_ids.flatten().contiguous()
        requests = flat.new_empty(self.mesh_size * flat.numel())
        all_gather_into_tensor(requests, flat, group=self.group)
        local_ids = requests - self.start
        owned = (local_ids >= 0) & (local_ids < self.local_rows)
        local_ids.masked_fill_(~owned, 0)
        values = F.embedding(local_ids, self.weight.to_local())
        values.masked_fill_(~owned.unsqueeze(-1), 0)
        output = values.new_empty((flat.numel(), values.shape[-1]))
        reduce_scatter_tensor(output, values, group=self.group)
        return output.view(*token_ids.shape, values.shape[-1])
