# SPDX-License-Identifier: BSD-3-Clause
"""Ordered local DAPO-Math rows, split after rendering with the rollout template."""

import json
import logging
import os
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

from torchtitan.components.renderer import RendererConfig
from torchtitan.components.tokenizer import HuggingFaceTokenizer
from torchtitan.rl.examples.dapo_math.data import _CyclingDataset, DapoMathSample
from torchtitan.rl.rollout.data import RLDataset
from torchtitan.rl.rollout.rubric import RewardFn
from transformers import AutoTokenizer

EOS = (248046, 248044)

PROMPT_LIMIT = 1024
RESPONSE_LIMIT = 2048
CONTEXT = PROMPT_LIMIT + RESPONSE_LIMIT
HOLDOUT = 30


class CompatTokenizer(HuggingFaceTokenizer):
    @dataclass(kw_only=True, slots=True)
    class Config(HuggingFaceTokenizer.Config):
        pass

    def __init__(self, config, *, tokenizer_path):
        super().__init__(
            config, tokenizer_path=str(Path(tokenizer_path) / "tokenizer-compat")
        )

    def set_chat_template(self, template):
        # The generation block requires Transformers' Jinja extension.
        # Rendering is owned by Chat, including special token variables.
        self._chat_template = None


class MathChat:
    def __init__(self, path):
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)

    def get_stop_token_ids(self):
        return EOS

    def parse_response(self, *, token_ids, tools, prompt_ids=None):
        # The template ends in <think>. A truncated thought can contain
        # tentative boxed answers, so only score text after the closing tag.
        text = self.tokenizer.decode(token_ids, skip_special_tokens=False)
        thought, _, answer = text.partition("</think>")
        return SimpleNamespace(
            content=answer, reasoning_content=thought, tool_calls=None
        )

    def render_ids(self, *, messages, tools, add_generation_prompt):
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=add_generation_prompt,
            return_dict=True,
        )["input_ids"]


@dataclass(kw_only=True, slots=True)
class MathChatConfig(RendererConfig):
    def build(self, *, tokenizer):
        return MathChat(tokenizer.tokenizer_path)


@lru_cache(maxsize=1)
def read_splits(path, assets):
    chat = MathChat(str(Path(assets) / "tokenizer-compat"))
    samples = []
    dropped = 0
    with open(path, encoding="utf-8") as rows:
        for index, line in enumerate(rows):
            row = json.loads(line)
            messages, label = row["prompt"], str(row["label"])
            if (
                len(messages) != 1
                or messages[0]["role"] != "user"
                or not re.fullmatch(r"-?[0-9]+", label)
            ):
                raise ValueError(f"Invalid DAPO row {index}")
            ids = chat.render_ids(
                messages=messages, tools=None, add_generation_prompt=True
            )
            if len(ids) > PROMPT_LIMIT:
                dropped += 1
                continue
            samples.append(
                DapoMathSample(prompt=messages[0]["content"], ground_truth=label)
            )
    held = {}
    for sample in reversed(samples):
        held.setdefault(sample.prompt, sample)
        if len(held) == HOLDOUT:
            break
    train = [s for s in samples if s.prompt not in held]
    if len(held) != HOLDOUT or len(train) < 16:
        raise ValueError("Not enough distinct eligible DAPO prompts")
    logging.getLogger(__name__).info(
        "DAPO train=%d validation=%d overlong=%d", len(train), len(held), dropped
    )
    return train, list(reversed(held.values()))


class DapoJSONL(_CyclingDataset):
    @dataclass(kw_only=True, slots=True)
    class Config(RLDataset.Config):
        path: str
        validation: bool = False

    def __init__(self, config):
        train, held = read_splits(config.path, os.environ["TITANRL_HF_ASSETS"])
        super().__init__(held if config.validation else train, seed=100, shuffle=False)


def reward(text, gold):
    # A box inside unfinished reasoning is not a final answer.
    if "<think>" in text and "</think>" not in text:
        return 0.0
    final = text.rsplit("</think>", 1)[-1]
    _, marker, tail = final.rpartition(r"\boxed")
    match = re.match(r"\s*\{\s*([+-]?[0-9]+)\s*\}", tail)
    return float(bool(marker) and match is not None and int(match[1]) == int(gold))


class BoxedInteger(RewardFn):
    @dataclass(kw_only=True, slots=True)
    class Config(RewardFn.Config):
        pass

    async def __call__(self, rollout, env_input):
        turn = rollout.turns[-1]
        return reward(turn.completion_message["content"], env_input.ground_truth)
