# SPDX-License-Identifier: BSD-3-Clause
"""Text similarity reward for alphabet-sort rollouts."""

import re
from dataclasses import dataclass
from difflib import SequenceMatcher

from torchtitan.rl.examples.alphabet_sort.data import AlphabetSortSample
from torchtitan.rl.rollout.rubric import RewardFn
from torchtitan.rl.rollout.types import Rollout


class AlphabetSortTextReward(RewardFn):
    @dataclass(kw_only=True, slots=True)
    class Config(RewardFn.Config):
        pass

    async def __call__(self, rollout: Rollout, env_input: AlphabetSortSample) -> float:
        expected = env_input.expected_names
        scores: list[float] = []
        for idx, (turn, names) in enumerate(zip(rollout.turns, expected)):
            text = (turn.completion_message or {}).get("content") or ""
            tag = "combined_alphabetical_sorted" if idx else "alphabetical_sorted"
            blocks = re.findall(rf"<\s*{tag}\s*>(.*?)</\s*{tag}\s*>", text, re.S | re.I)
            answer = re.sub(r"<[^<>]*>", "", blocks[-1] if blocks else text)
            predicted = "\n".join(
                line.strip() for line in answer.splitlines() if line.strip()
            )
            # Keep a learning signal for unformatted completions with a lower score ceiling.
            scores.append(
                SequenceMatcher(
                    None, predicted.lower(), "\n".join(names).lower(), autojunk=False
                ).ratio()
                * (1.0 if blocks else 0.5)
            )
        return sum(scores) / len(expected) if expected else 0.0
