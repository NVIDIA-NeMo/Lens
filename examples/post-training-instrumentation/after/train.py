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

"""The GRPO-style loop of ``../before/train.py`` with the registry's ``rl.*`` spans added.

This is the "after" of the semconv instrumentation example, produced by the
``lens-instrument-semconv`` skill with the ``rl-grpo`` profile. Each unit of work of the
loop sits inside a helper from ``telemetry.py``, which emits the span the Lens semantic
conventions register for it and sets its ``rl.bucket``. ``telemetry.py`` is the only
module here that imports ``nemo.lens``; without Lens every helper is a no-op.

Two changes to the training code itself made that possible, and neither changes what is
computed (``../README.md`` lists them): ``Policy.update`` is split into ``gradients`` and
``apply`` so the policy update and the optimizer step are two spans, and ``validate``
takes the step so its spans can carry it.

Telemetry is off unless it is enabled, and the loop then runs exactly as before:

    python examples/post-training-instrumentation/after/train.py --ckpt-dir /tmp/toy-rl

    TOYRL_OTEL_ENABLED=1 TOYRL_OTEL_EXPORTER=console TOYRL_OTEL_SPAN_GROUPS=profiling \\
        python examples/post-training-instrumentation/after/train.py --ckpt-dir /tmp/toy-rl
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

    def gradients(
        self, batch: list[tuple[str, str, float]]
    ) -> tuple[float, dict[str, dict[str, float]]]:
        """Forward and backward over ``batch``: the surrogate loss and its gradients."""
        gradients = {prompt: dict.fromkeys(ANSWERS, 0.0) for prompt in self.scores}
        loss = 0.0
        for prompt, answer, advantage in batch:
            probabilities = self.probabilities(prompt)
            loss -= advantage * math.log(probabilities[answer])
            for candidate in ANSWERS:
                indicator = 1.0 if candidate == answer else 0.0
                gradients[prompt][candidate] += advantage * (indicator - probabilities[candidate])
        return loss / len(batch), gradients

    def apply(
        self, gradients: dict[str, dict[str, float]], learning_rate: float, batch_size: int
    ) -> None:
        """The optimizer step: move the scores along ``gradients``."""
        for prompt, row in gradients.items():
            for candidate, gradient in row.items():
                self.scores[prompt][candidate] += learning_rate * gradient / batch_size
        self.version += 1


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


def validate(policy: Policy, seed: int, step: int) -> float:
    """Mean reward of one sampled answer per prompt; advances no weights."""
    with telemetry.rl_grpo_evaluate_span(step):
        rng = random.Random(seed)
        groups = [(prompt, policy.generate(prompt, 1, rng)) for prompt in policy.scores]
        rewards = compute_rewards(groups)
        with telemetry.rl_grpo_reward_calculation_span(step):
            return sum(group[0] for group in rewards) / len(rewards)


def train(args: argparse.Namespace) -> Policy:
    rng = random.Random(args.seed)
    with telemetry.rl_startup_span():
        with telemetry.rl_policy_load_model_span():
            policy = Policy(list(PROMPTS))
        first_step = restore(policy, args.ckpt_dir) + 1

    with telemetry.rl_sc_job_span("grpo"):
        for step in range(first_step, args.steps + 1):
            with telemetry.rl_sc_step_span(step, policy.version):
                groups = []
                for prompt in policy.scores:
                    with telemetry.rl_sc_generate_and_push_span(0, target_step=policy.version):
                        groups.append((prompt, policy.generate(prompt, args.group_size, rng)))
                rewards = compute_rewards(groups)
                with telemetry.rl_grpo_reward_calculation_span(step):
                    baselines = [sum(group) / len(group) for group in rewards]
                with telemetry.rl_sc_advantage_calculation_span(step):
                    advantages = [
                        [reward - baseline for reward in group]
                        for group, baseline in zip(rewards, baselines, strict=True)
                    ]
                with telemetry.rl_sc_training_prep_span(step):
                    batch = [
                        (prompt, answer, advantage)
                        for (prompt, answers), group in zip(groups, advantages, strict=True)
                        for answer, advantage in zip(answers, group, strict=True)
                    ]
                with telemetry.rl_sc_policy_training_span(step):
                    loss, gradients = policy.gradients(batch)
                with telemetry.rl_sc_policy_optimizer_step_span(step):
                    policy.apply(gradients, args.learning_rate, len(batch))
                if step % args.save_interval == 0:
                    with telemetry.rl_sc_checkpointing_span(step):
                        save_checkpoint(policy, args.ckpt_dir, step)
            if step % args.val_interval == 0:
                reward = validate(policy, args.seed + step, step)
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
