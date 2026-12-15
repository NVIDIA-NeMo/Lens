# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""A small GRPO-style post-training loop. Telemetry is set up and nothing is traced yet.

``telemetry.py`` is the shim the ``lens-migrate-onelogger`` skill renders; ``main`` calls
its ``setup()`` and ``shutdown()``, and no span helper is used anywhere. The loop has
every unit of work a reinforcement learning loop has (startup, a model load, rollouts,
a reward, advantages, a policy update, checkpoints, validation) and runs in well under a
second with the standard library alone.

The policy is a table of scores, one per prompt and answer. A step samples a group of
answers for each prompt, scores them, subtracts the group's mean reward (the GRPO
baseline), and moves the scores along the policy gradient.

    python toyrl/train.py --ckpt-dir /tmp/toy-rl
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from pathlib import Path

import telemetry

PROMPTS = {"2+2": "4", "3+3": "6", "capital of France": "Paris", "opposite of up": "down"}
ANSWERS = sorted(set(PROMPTS.values()))


class Policy:
    """Scores per prompt and answer; sampling is a softmax over a prompt's scores."""

    def __init__(self, prompts: list[str]) -> None:
        self.scores = {prompt: dict.fromkeys(ANSWERS, 0.0) for prompt in prompts}
        self.version = 0

    def probabilities(self, prompt: str) -> dict[str, float]:
        scores = self.scores[prompt]
        peak = max(scores.values())
        weights = {answer: math.exp(score - peak) for answer, score in scores.items()}
        total = sum(weights.values())
        return {answer: weight / total for answer, weight in weights.items()}

    def generate(self, prompt: str, count: int, rng: random.Random) -> list[str]:
        probabilities = self.probabilities(prompt)
        return rng.choices(list(probabilities), weights=list(probabilities.values()), k=count)

    def update(self, batch: list[tuple[str, str, float]], learning_rate: float) -> float:
        """One policy-gradient update over ``batch``; returns the surrogate loss."""
        gradients = {prompt: dict.fromkeys(ANSWERS, 0.0) for prompt in self.scores}
        loss = 0.0
        for prompt, answer, advantage in batch:
            probabilities = self.probabilities(prompt)
            loss -= advantage * math.log(probabilities[answer])
            for candidate in ANSWERS:
                indicator = 1.0 if candidate == answer else 0.0
                gradients[prompt][candidate] += advantage * (indicator - probabilities[candidate])
        for prompt, row in gradients.items():
            for candidate, gradient in row.items():
                self.scores[prompt][candidate] += learning_rate * gradient / len(batch)
        self.version += 1
        return loss / len(batch)


def score(prompt: str, answer: str) -> float:
    return 1.0 if PROMPTS[prompt] == answer else 0.0


def compute_rewards(groups: list[tuple[str, list[str]]]) -> list[list[float]]:
    return [[score(prompt, answer) for answer in answers] for prompt, answers in groups]


def save_checkpoint(policy: Policy, ckpt_dir: Path, step: int) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    staged = ckpt_dir / "policy.json.tmp"
    staged.write_text(json.dumps({"step": step, "scores": policy.scores}))
    os.replace(staged, ckpt_dir / "policy.json")


def restore(policy: Policy, ckpt_dir: Path) -> int:
    """Load the last checkpoint into ``policy``; return the step it was written at."""
    path = ckpt_dir / "policy.json"
    if not path.exists():
        return 0
    state = json.loads(path.read_text())
    policy.scores = state["scores"]
    policy.version = state["step"]
    return state["step"]


def validate(policy: Policy, seed: int) -> float:
    """Mean reward of one sampled answer per prompt; advances no weights."""
    rng = random.Random(seed)
    groups = [(prompt, policy.generate(prompt, 1, rng)) for prompt in policy.scores]
    rewards = compute_rewards(groups)
    return sum(group[0] for group in rewards) / len(rewards)


def train(args: argparse.Namespace) -> Policy:
    rng = random.Random(args.seed)
    policy = Policy(list(PROMPTS))
    first_step = restore(policy, args.ckpt_dir) + 1

    for step in range(first_step, args.steps + 1):
        groups = [
            (prompt, policy.generate(prompt, args.group_size, rng)) for prompt in policy.scores
        ]
        rewards = compute_rewards(groups)
        baselines = [sum(group) / len(group) for group in rewards]
        advantages = [
            [reward - baseline for reward in group]
            for group, baseline in zip(rewards, baselines, strict=True)
        ]
        batch = [
            (prompt, answer, advantage)
            for (prompt, answers), group in zip(groups, advantages, strict=True)
            for answer, advantage in zip(answers, group, strict=True)
        ]
        loss = policy.update(batch, args.learning_rate)
        if step % args.save_interval == 0:
            save_checkpoint(policy, args.ckpt_dir, step)
        if step % args.val_interval == 0:
            reward = validate(policy, args.seed + step)
            print(f"step {step}: loss {loss:.4f}, validation reward {reward:.2f}")
    return policy


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ckpt-dir", type=Path, default=Path("toy-rl-ckpt"))
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--group-size", type=int, default=8, help="answers sampled per prompt")
    parser.add_argument("--learning-rate", type=float, default=2.0)
    parser.add_argument("--save-interval", type=int, default=10, help="steps between saves")
    parser.add_argument("--val-interval", type=int, default=5, help="steps between validations")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    telemetry.setup(service_name="toy-rl")
    try:
        train(args)
    finally:
        telemetry.shutdown()


if __name__ == "__main__":
    main()
