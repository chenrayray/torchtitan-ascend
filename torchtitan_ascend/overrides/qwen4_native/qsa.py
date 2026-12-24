# SPDX-License-Identifier: BSD-3-Clause
"""QSA over independent right-padded documents.

B: documents, T: tokens, H: heads, K/V: head widths, G: blocks,
J: selection width, R: tokens per block, P: prefix, S: suffix.
The indexer returns packed token IDs. Only the kernels use local block IDs.
"""
from functools import partial

import torch
from torchtitan.config import derive, Function, override

from torchtitan_ascend.models.qwen3_8_flash_next.attention import (
    QSAAttention,
    QSAIndexer,
    QSAInnerAttention,
    selected_block_scores,
)

from .layers import npu_offset_norm


def validate_documents(positions_T, *, seq_len: int, padding_mask):
    if (
        positions_T.ndim != 1
        or not positions_T.numel()
        or positions_T.numel() % seq_len
    ):
        raise ValueError(f"Expected flattened {seq_len}-token documents")
    positions_BT = positions_T.view(-1, seq_len)
    expected_T = torch.arange(
        seq_len, device=positions_T.device, dtype=positions_T.dtype
    )
    valid_BT = positions_BT == expected_T
    if padding_mask is not None:
        if padding_mask.dtype != torch.bool or padding_mask.shape != positions_T.shape:
            raise ValueError("Expected a bool padding mask matching the positions")
        pad_BT = padding_mask.view_as(positions_BT)
        torch._assert_async(
            (~pad_BT[:, :-1] | pad_BT[:, 1:]).all(),
            "Qwen4 fusion only supports right padding",
        )
        # Padding may restart at zero. Only real tokens must form one document.
        valid_BT.logical_or_(pad_BT)
    torch._assert_async(
        valid_BT.all(), f"Qwen4 fusion requires one document per {seq_len} positions"
    )


@torch.no_grad()
def lightning(query_BTHK, key_BGK, *, topk, ratio):
    num_docs, length, num_heads, width = query_BTHK.shape
    # Until the next block is complete, every visible block fits the budget.
    prefix = min(length, (topk + 1) * ratio - 1)
    device = query_BTHK.device
    cols_J = torch.arange(topk, dtype=torch.int32, device=device)
    rows_P = torch.arange(prefix, dtype=torch.int32, device=device)
    dense_PJ = torch.where(cols_J < ((rows_P[:, None] + 1) // ratio), cols_J, -1)
    dense_BPJ = dense_PJ.expand(num_docs, -1, -1)
    if prefix == length:
        return dense_BPJ

    from cann_ops_transformer.ops import lightning_indexer, lightning_indexer_metadata

    options = dict(
        cmp_residual_k=torch.zeros(num_docs, device=device, dtype=torch.int32),
        layout_q="BSND",
        layout_k="BSND",
        mask_mode=3,  # Right-aligned causal mask for the sparse suffix.
        cmp_ratio=ratio,
    )
    metadata = lightning_indexer_metadata(
        num_heads_q=num_heads,
        num_heads_k=1,
        head_dim=width,
        topk=topk,
        batch_size=num_docs,
        max_seqlen_q=length - prefix,
        max_seqlen_k=key_BGK.size(1),
        **options,
    )
    weights_BSH = torch.full(
        (num_docs, length - prefix, num_heads),
        width**-0.5,
        dtype=torch.float32,
        device=device,
    )
    sparse_BS1J, _ = lightning_indexer(
        query_BTHK[:, prefix:].contiguous(),
        key_BGK.unsqueeze(2).contiguous(),
        weights_BSH,
        topk,
        metadata=metadata,
        **options,
    )
    return torch.cat((dense_BPJ, sparse_BS1J.squeeze(2).int()), dim=1)


@torch.no_grad()
def triton_blocks(query_BTHK, key_BGK, *, topk, ratio, rms_norm_eps):
    from fsdp_turbo.ops.qsa import qsa_selected_token_mask

    batch, length = query_BTHK.shape[:2]
    if query_BTHK.dtype != torch.bfloat16 or key_BGK.dtype != query_BTHK.dtype:
        raise ValueError("Triton QSA expects BF16 index queries and block keys")
    causal_TT = torch.ones(
        length, length, dtype=torch.bool, device=query_BTHK.device
    ).tril_()
    budget = topk * ratio
    tokens_BTJ = qsa_selected_token_mask(
        query_BTHK,
        raw_keys=None,
        full_cos=None,
        full_sin=None,
        attention_mask=causal_TT.expand(batch, 1, -1, -1),
        k_norm_weight=None,
        rms_norm_eps=rms_norm_eps,
        token_budget=budget,
        compress_ratio=ratio,
        block_keys=key_BGK,
        return_token_ids=True,
        validate_prefix_mask=False,
    )
    # Sample the last lane of each block to exclude the incomplete causal tail.
    # Floor division preserves the -1 sentinel used by the distillation loss.
    return tokens_BTJ[..., ratio - 1 : budget : ratio].floor_divide(ratio).int()


def _mask_blocks(selected_indices_TJ, *, seq_len: int, budget, ratio):
    """Recover local block IDs only for the sparse suffix consumed by ID2Mask."""
    prefix = budget + ratio - 1
    # Skip the incomplete tail and sample the first token of each complete block.
    first_BTJ = selected_indices_TJ.unflatten(0, (-1, seq_len))[
        :, prefix:, : 1 - ratio : ratio
    ]
    blocks_BTJ = (first_BTJ % seq_len // ratio).masked_fill_(first_BTJ < 0, -1)
    # The native indexer caps the output width at the number of non-padding blocks.
    missing = budget // ratio - blocks_BTJ.size(-1)
    if missing:
        blocks_BTJ = torch.nn.functional.pad(blocks_BTJ, (0, missing), value=-1)
    return blocks_BTJ.contiguous()


def index_documents(
    query_THK,
    key_GK,
    metadata,
    *,
    padding_mask_T,
    topk,
    ratio,
    chunk_size,
    seq_len,
    select,
):
    """Select and score blocks per document, returning packed token IDs."""
    # Metadata packs only complete non-padding blocks across all documents.
    slots_G = metadata.block_indices_GR[:, 0] // ratio
    query_BTHK = query_THK.unflatten(0, (-1, seq_len))
    keys_GK = key_GK.new_zeros(query_THK.size(0) // ratio, key_GK.size(-1))
    key_BGK = keys_GK.index_copy(0, slots_G, key_GK).unflatten(
        0, (-1, seq_len // ratio)
    )
    blocks_BTJ = select(query_BTHK, key_BGK, topk=topk, ratio=ratio)
    if padding_mask_T is not None:
        # The native scorer already maps invalid block IDs to -inf.
        pad_BT1 = padding_mask_T.view(-1, seq_len, 1)
        blocks_BTJ = blocks_BTJ.masked_fill(pad_BT1, -1)
    # Match the native order and width, including short right-padded batches.
    sentinel = key_BGK.size(1)
    blocks_BTJ = blocks_BTJ.masked_fill(blocks_BTJ < 0, sentinel).sort(-1).values
    blocks_BTJ = blocks_BTJ[..., : key_GK.size(0)]
    blocks_BTJ = blocks_BTJ.masked_fill(blocks_BTJ == sentinel, -1)
    scores_TJ = torch.cat(
        [
            selected_block_scores(q_THK, k_GK, ids_TJ.long(), chunk_size=chunk_size)
            for q_THK, k_GK, ids_TJ in zip(query_BTHK, key_BGK, blocks_BTJ, strict=True)
        ]
    )
    starts_B = (
        torch.arange(blocks_BTJ.size(0), dtype=torch.int32, device=blocks_BTJ.device)
        * seq_len
    )
    lanes_R = torch.arange(ratio, dtype=torch.int32, device=blocks_BTJ.device)
    first_BTJ = starts_B[:, None, None] + blocks_BTJ * ratio
    tokens_BTJR = (first_BTJ[..., None] + lanes_R).masked_fill_(
        blocks_BTJ[..., None] < 0, -1
    )
    tokens_TJ = tokens_BTJR.flatten(0, 1).flatten(1)
    return torch.cat((tokens_TJ, metadata.tail_indices_TR.int()), -1), scores_TJ


def attend_documents(
    query_THK,
    key_THK,
    value_THV,
    selected_indices_TJ,
    *,
    scale,
    padding_mask_T,
    seq_len,
    budget,
    ratio,
):
    """Run masked attention independently for each right-padded document."""
    blocks = _mask_blocks(
        selected_indices_TJ, seq_len=seq_len, budget=budget, ratio=ratio
    )
    return attend_blocks(
        query_THK,
        key_THK,
        value_THV,
        blocks,
        scale=scale,
        padding_mask_T=padding_mask_T,
        seq_len=seq_len,
        budget=budget,
        ratio=ratio,
    )


def attend_blocks(
    query_THK,
    key_THK,
    value_THV,
    blocks,
    *,
    scale,
    padding_mask_T,
    seq_len,
    budget,
    ratio,
):
    """Apply attention given local four-token block IDs for the sparse suffix."""
    import torch_npu
    from fsdp_turbo.ops.qsa_id2mask.qsa_id2mask_triton import qsa_id2mask

    mask_B1TT = qsa_id2mask(
        blocks,
        query_length=seq_len,
        kv_length=seq_len,
        token_budget=budget,
        compress_ratio=ratio,
        dtype=torch.bool,
    ).logical_not_()
    output_THV = torch_npu.npu_fusion_attention(
        query_THK.unflatten(0, (-1, seq_len)).contiguous(),
        key_THK.unflatten(0, (-1, seq_len)).contiguous(),
        value_THV.unflatten(0, (-1, seq_len)).contiguous(),
        query_THK.size(1),
        "BSND",
        atten_mask=mask_B1TT,
        scale=scale,
        keep_prob=1.0,
        sparse_mode=0,
        inner_precise=2,
        next_tockens=0,
    )[0].flatten(0, 1)
    if padding_mask_T is not None:
        output_THV = output_THV.masked_fill(padding_mask_T[:, None, None], 0)
    return output_THV


@override(
    target=QSAAttention.Config, exact=True, description="Qwen4 fixed-document QSA"
)
def npu_qsa(cfg: QSAAttention.Config, *, seq_len: int, triton_indexer: bool = False):
    indexer = cfg.indexer
    inner = cfg.inner_attention
    if inner.attention_impl != "fusion" or seq_len > inner.fusion_max_tokens:
        raise ValueError("QSA requires fusion within the per-document token limit")
    if seq_len % indexer.compress_ratio:
        raise ValueError("QSA seq_len must be divisible by compress_ratio")
    if triton_indexer:
        if indexer.head_dim % 16:
            raise ValueError("Triton QSA requires a head_dim divisible by 16")
    elif indexer.head_dim != 128:
        raise ValueError("Lightning Indexer requires head_dim=128")
    select = (
        partial(triton_blocks, rms_norm_eps=indexer.k_layernorm.eps)
        if triton_indexer
        else lightning
    )
    return derive(
        cfg,
        QSAAttention.Config,
        q_norm=npu_offset_norm(cfg.q_norm),
        k_norm=npu_offset_norm(cfg.k_norm),
        indexer=derive(
            indexer,
            QSAIndexer.Config,
            index_kernel=Function.Config(
                fn=partial(index_documents, seq_len=seq_len, select=select)
            ),
            q_layernorm=npu_offset_norm(indexer.q_layernorm),
            k_layernorm=npu_offset_norm(indexer.k_layernorm),
        ),
        inner_attention=derive(
            inner,
            QSAInnerAttention.Config,
            attention_impl=Function.Config(
                fn=partial(
                    attend_documents,
                    seq_len=seq_len,
                    budget=indexer.token_budget,
                    ratio=indexer.compress_ratio,
                )
            ),
        ),
    )
