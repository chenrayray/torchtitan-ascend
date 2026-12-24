# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# Adapted from TorchTitan 45e33cd4, torchtitan/rl/trainer/losses/dapo.py.
"""Sampled token log-softmax over the actor's complete vocabulary. T: tokens, V: vocab."""

from dataclasses import dataclass

import torch
from torchtitan.rl.trainer.losses import GRPOLoss
from torchtitan.rl.trainer.losses.dapo import _MAX_LOG_RATIO, _normalize


def _token_logprobs(logits, ids):
    from vllm_ascend.worker.v2.sample.logprob import compute_token_logprobs

    return compute_token_logprobs(logits, ids)


class _SelectedLogSoftmax(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits_TV, labels_T):
        valid = labels_T >= 0
        ids = labels_T.masked_fill(~valid, 0).long().unsqueeze(-1)
        ctx.save_for_backward(logits_TV, ids, valid)
        scores = _token_logprobs(logits_TV, ids).flatten()
        return scores.masked_fill(~valid, 0.0)

    @staticmethod
    def backward(ctx, grad):
        logits, ids, valid = ctx.saved_tensors
        dz = -logits.softmax(-1)
        dz.scatter_add_(1, ids, torch.ones_like(ids, dtype=dz.dtype))
        return dz * grad.masked_fill(~valid, 0.0)[:, None], None


@torch.no_grad()
def check_exact_logprobs(actor, rollout, mask, labels):
    """Check every response before clipping or excluding nonfinite scores."""
    if actor.dtype != torch.float32 or rollout.dtype != torch.float32:
        raise TypeError("Expected FP32 actor and rollout log probabilities")
    if actor.shape != rollout.shape or mask.shape != actor.shape:
        raise ValueError("Actor, rollout and response mask must have identical shapes")
    different = actor.contiguous().view(torch.int32) != rollout.contiguous().view(
        torch.int32
    )
    bad = mask & (different | ~torch.isfinite(actor) | ~torch.isfinite(rollout))
    if bad.any().item():
        i = bad.nonzero()[0, 0].item()
        raise RuntimeError(
            f"Exact policy check failed: {bad.sum().item()}/{mask.sum().item()} "
            f"response tokens in chunk, first offset={i}, "
            f"label={labels[i].item()}, actor={actor[i].item()!r}, "
            f"rollout={rollout[i].item()!r}, "
            f"max_abs_logprob_diff={(actor - rollout)[mask].abs().max().item()!r}"
        )


class AscendExactGRPO(GRPOLoss):
    @dataclass(kw_only=True, slots=True)
    class Config(GRPOLoss.Config):
        pass

    def __call__(
        self,
        logits,
        labels,
        global_loss_token_counts=None,
        *,
        generator_logprobs,
        temperature,
        advantages,
        loss_mask,
    ):
        import torch_npu

        if torch_npu.npu._get_deterministic_level() != 3:
            raise RuntimeError("Trainer lost NPU deterministic level 3")
        if logits.shape[-1] != self.global_vocab_size:
            raise ValueError("Expected complete Qwen4 logits")

        scaled_TV = (logits / temperature.unsqueeze(-1)).float()
        scores_T = _SelectedLogSoftmax.apply(scaled_TV, labels)
        check_exact_logprobs(scores_T, generator_logprobs, loss_mask, labels)

        # The ratio is one on checked tokens, but its gradient drives the update.
        diff_T = torch.where(loss_mask, scores_T - generator_logprobs, 0.0)
        ratio_T = diff_T.clamp(-_MAX_LOG_RATIO, _MAX_LOG_RATIO).exp()
        clipped_T = ratio_T.clamp(1 - self.ratio_clip_low, 1 + self.ratio_clip_high)
        token_loss_T = -torch.min(ratio_T * advantages, clipped_T * advantages)
        loss = _normalize((token_loss_T * loss_mask).sum(), global_loss_token_counts)

        with torch.no_grad():
            entropy_T = scaled_TV.logsumexp(-1) - (
                scaled_TV.softmax(-1) * scaled_TV
            ).nan_to_num().sum(-1)

            def mean(values_T):
                return _normalize(
                    (values_T * loss_mask).sum(), global_loss_token_counts
                )

            metrics = {
                "loss/mean": loss.detach(),
                "loss/ratio_mean": mean(ratio_T),
                "loss/ratio_clipped_frac": mean(
                    ((ratio_T - clipped_T).abs() > 1e-6).float()
                ),
                "bit_wise/logprob_diff/mean": mean(diff_T),
                "bit_wise/ratio_tokens_different/mean": mean(
                    (diff_T.abs() > 1e-6).float()
                ),
                "bit_wise/logprob_diff/max": diff_T.abs().max(),
                "bit_wise/checked_tokens/frac": _normalize(
                    loss_mask.float().sum(), global_loss_token_counts
                ),
                "trainer/entropy/mean": mean(entropy_T),
            }
        return loss, metrics
