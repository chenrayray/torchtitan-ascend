# SPDX-License-Identifier: BSD-3-Clause
"""TP4 QSA projection and fixed-order attention. T: tokens, H: heads, K: head width."""

from dataclasses import dataclass

import torch

from torchtitan_ascend.models.qwen3_8_flash_next.attention import QSAAttention


def ordered_groups(compact_indices):
    # LI-v2 can return a score-ordered permutation once all 512 slots fill.
    # Keep incomplete-group token IDs separate from compressed group IDs.
    groups, tail = compact_indices.split((512, 3), dim=1)
    sentinel = 1 << 20
    ordered = groups.masked_fill(groups < 0, sentinel).sort(dim=1).values
    return torch.cat((ordered.masked_fill(ordered == sentinel, -1), tail), dim=1)


def project_qkv_gate(qkv, qw, kw, rotary, positions, eps):
    from vllm_ascend.ops.triton.linearnorm.split_qkv_rmsnorm_mrope import (
        triton_split_qkv_rmsnorm_mrope,
    )

    return triton_split_qkv_rmsnorm_mrope(
        qkv,
        qw,
        kw,
        rotary,
        4,
        1,
        256,
        eps,
        [11, 11, 10],
        True,
        positions=positions,
        rope_dim=64,
        has_gate=True,
        weight_offset=1.0,
    )


class _Project(torch.autograd.Function):
    @staticmethod
    def forward(ctx, qkv, qw, kw, rotary, positions, eps):
        ctx.save_for_backward(qkv, qw, kw, rotary)
        ctx.eps = eps
        q, k, v, gate = project_qkv_gate(qkv, qw, kw, rotary, positions, eps)
        return tuple(x.view(len(qkv), -1, 256) for x in (q, k, v, gate))

    @staticmethod
    def backward(ctx, *grads):
        qkv, qw, kw, rotary = ctx.saved_tensors
        cos, sin = rotary.float().unsqueeze(1).chunk(2, -1)

        def rotate(x, w):
            x = x.view(len(x), -1, 256).float()
            x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + ctx.eps)
            left, right, rest = (x * (1 + w).float()).split((32, 32, 192), -1)
            return torch.cat(
                (left * cos - right * sin, right * cos + left * sin, rest), -1
            ).to(qkv.dtype)

        with torch.enable_grad():
            x, wq, wk = [x.detach().requires_grad_() for x in (qkv, qw, kw)]
            qg, k, v = x.split((2048, 256, 256), -1)
            q, gate = qg.view(-1, 4, 512).chunk(2, -1)
            ys = (rotate(q, wq), rotate(k, wk), v[:, None], gate)
            return (*torch.autograd.grad(ys, (x, wq, wk), grads), None, None, None)


@torch.no_grad()
def _select(indexer, x, rotary):
    """Compute the actor's causal groups using the decoder's LI-v2 layout."""
    from types import SimpleNamespace

    from vllm_ascend.models.qwen4_exp.lightning_indexer import (
        qsa_select_paged_tokens_lightning_v2,
    )
    from vllm_ascend.ops.triton.qwen4_exp.qsa import qsa_compress_groups_with_ratio
    from vllm_ascend.ops.triton.qwen4_exp.qsa_rmsnorm_mrope import (
        triton_qsa_rmsnorm_mrope,
    )

    n = len(x)
    opts = {"device": x.device, "dtype": torch.int32}
    pos = torch.arange(n, **opts)
    cols = torch.arange(512, **opts)
    dense = torch.where(cols < ((pos[:2048, None] + 1) // 4), cols, -1)
    if n <= 2048:
        return dense
    # Prompts stop at 1024. All positions beyond the dense budget were
    # generated as single-query requests, one per visible prefix length.
    q, k = indexer.index_qk_proj(x).split((512, 128), -1)
    query = triton_qsa_rmsnorm_mrope(
        q[2048:].reshape(-1, 4, 128).contiguous(),
        indexer.q_layernorm.weight,
        rotary[2048:].contiguous(),
        indexer.q_layernorm.eps,
        [],
        64,
    )
    pages = (n + 511) // 512
    slots = torch.where(pos % 4 == 3, pos // 4, -1)
    cache = x.new_zeros((pages, 128, 1, 128))
    # Mirror AscendQSAIndexer's BF16 compression, including its single
    # 128-wide RMS reduction. The segmented 32+32+64 reduction can change a
    # key at a rounding boundary and swap groups at the top-512 cutoff.
    qsa_compress_groups_with_ratio(
        k.view(n, 1, 128),
        pos.long().view(n, 1, 1).expand(-1, 1, 3).contiguous(),
        x.new_zeros((1, 4, 1, 128)),
        torch.zeros((1, 1), **opts),
        torch.zeros_like(pos),
        torch.tensor([0, n], **opts),
        pos,
        slots,
        4,
        norm_weight=indexer.k_layernorm.weight,
        rotary_cache=rotary,
        compressed_cache=cache,
        norm_eps=indexer.k_layernorm.eps,
    )
    rows = n - 2048
    metadata = SimpleNamespace(
        seq_lens=pos[2048:] + 1,
        query_start_loc=torch.arange(rows + 1, **opts),
        num_actual_tokens=rows,
        token_to_req=torch.arange(rows, **opts),
        logical_positions=pos[2048:],
        block_table=torch.arange(pages, **opts).expand(rows, -1).contiguous(),
        slot_mapping=slots[2048:],
    )
    sparse = qsa_select_paged_tokens_lightning_v2(query, cache, metadata, 2048, 4)
    return torch.cat((dense, sparse[:, :512]))


class _FixedQSA(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, ids, padding):
        from .sparse import fixed_sparse_rows

        ctx.save_for_backward(q, k, v, ids, padding)
        opts = {"device": q.device, "dtype": torch.int32}
        pos = torch.arange(len(q), **opts)
        tail = ((pos + 1) // 4)[:, None] * 4 + torch.arange(3, **opts)
        compact = torch.cat((ids.int(), tail.masked_fill(tail > pos[:, None], -1)), -1)
        compact = ordered_groups(compact)
        pages = torch.arange(len(q) // 128, **opts).unsqueeze(0)
        rows = torch.zeros_like(pos)
        lengths = torch.tensor([len(q)], **opts)
        active = pos if padding is None else pos[~padding.reshape(-1).bool()]
        out = []
        for rank, query in enumerate(q.chunk(4, 1)):

            def cache(x, head=rank // 2):
                return x[:, head].contiguous().view(-1, 128, 1, 256)

            out.append(
                fixed_sparse_rows(
                    query.contiguous(),
                    cache(k),
                    cache(v),
                    compact,
                    pages,
                    rows,
                    pos,
                    lengths,
                    active,
                    torch.empty_like(query),
                )
            )
        result = torch.cat(out, 1)
        if padding is not None:
            result.masked_fill_(padding[:, None, None], 0)
        return result

    @staticmethod
    def backward(ctx, grad):
        from torchtitan_ascend.overrides.qwen4_native.qsa import attend_blocks

        # ID2Mask builds the dense prefix up to the 513th complete group.
        q, k, v, ids, padding = ctx.saved_tensors
        with torch.enable_grad():
            xs = [x.detach().requires_grad_() for x in (q, k, v)]
            out = attend_blocks(
                xs[0],
                xs[1],
                xs[2],
                ids[2051:].unsqueeze(0).contiguous(),
                scale=0.0625,
                padding_mask_T=padding,
                seq_len=len(q),
                budget=2048,
                ratio=4,
            )
            return (*torch.autograd.grad(out, xs, grad), None, None)


class AscendSamplerQSA(QSAAttention):
    @dataclass(kw_only=True, slots=True)
    class Config(QSAAttention.Config):
        pass

    def forward(
        self,
        x_TD,
        attention_metadata,
        positions=None,
        *,
        document_positions_T,
        padding_mask_T=None,
        aux_loss_denominator=None,
    ):
        from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

        from .consistent import tp4_parts, tp4_sum

        if positions is None:
            raise ValueError("Expected the shared text rotary cache")
        init_device_properties_triton()
        rotary = torch.cat(
            (positions[:, 0, :32], positions[:, 0, 64:96]), -1
        ).bfloat16()
        ids = _select(self.indexer, x_TD, rotary)
        qs = self.wq(x_TD).chunk(4, -1)
        ks, vs = self.wk(x_TD).chunk(2, -1), self.wv(x_TD).chunk(2, -1)
        pos = document_positions_T.int()
        shards = [
            _Project.apply(
                torch.cat((qs[i], ks[i // 2], vs[i // 2]), -1),
                self.q_norm.weight,
                self.k_norm.weight,
                rotary,
                pos,
                self.q_norm.eps,
            )
            for i in range(4)
        ]
        q, k, v, gate = zip(*shards, strict=True)
        # Each KV head is replicated on two TP ranks.
        out = _FixedQSA.apply(
            torch.cat(q, 1),
            torch.cat(k[::2], 1),
            torch.cat(v[::2], 1),
            ids,
            padding_mask_T,
        )
        gated = (out * torch.cat(gate, 1).sigmoid()).flatten(1)
        return tp4_sum(tp4_parts(gated, self.wo.weight))
