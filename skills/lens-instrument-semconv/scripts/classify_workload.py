#!/usr/bin/env python3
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

"""Say which workload class a codebase is, with the evidence, before any span is audited.

Usage:
    python3 classify_workload.py <TARGET_PATH> [--format md|json]

Read-only. Counts the evidence for each profile of ``references/workload_profiles.json``:

- ``pretraining``  a loop with an optimizer update and none of the signals below
- ``sft``          an optimizer update plus supervised fine-tuning vocabulary
- ``rl-grpo``      an optimizer update, rollouts, a reward, and GRPO vocabulary
- ``rl-ppo``       an optimizer update, rollouts, a reward, and PPO vocabulary
- ``gym``          episodes run against an environment or sandbox, with no optimizer update

Names of a class that the code already holds count as the strongest evidence. When a
loop names both GRPO and PPO, the one mentioned less than a third as often is dropped. The output lists
each signal with its count and two example locations, then the candidate profiles.
One candidate is the answer. Several mean the tree holds several workloads: audit each,
or point ``<TARGET_PATH>`` at one of them. ``rl (algorithm not identified)`` means the
loop is reinforcement learning and the code does not say GRPO or PPO: ask the user.

Exit status: 0 at least one candidate, 2 bad arguments, 3 no candidate (not a training
or rollout workload: do not instrument it with this skill).
Standard library only; Python 3.9 or newer.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from semconv_lib import NAME_RE, load_catalog, python_files, relative  # noqa: E402

IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
WORD = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+[0-9]*|[A-Z]+[0-9]*")

# signal → the lower-case words that count for it. A word is one piece of an identifier:
# ``PPOTrainer`` and ``ppo_loss`` both hold ``ppo``; ``support`` does not.
SIGNALS = {
    "optimizer update": {
        "backward",
        "optimizer",
        "optim",
        "gradient",
        "gradients",
        "grad",
        "sgd",
        "adam",
        "adamw",
    },
    "rollouts": {"rollout", "rollouts", "trajectory", "trajectories"},
    "reward": {"reward", "rewards"},
    "advantage": {"advantage", "advantages"},
    "GRPO": {"grpo"},
    "PPO": {"ppo", "gae"},
    "supervised fine-tuning": {"sft", "finetune", "finetuning", "supervised"},
    "environment": {"sandbox", "episode", "episodes", "verifier"},
}
PREFIXES = {
    "nv.dl.training.": "pretraining",
    "rl.sft_v2.": "sft",
    "rl.sft.": "sft",
    "rl.grpo.": "rl-grpo",
    "rl.ppo.": "rl-ppo",
    "gym.": "gym",
}
ORDER = ["pretraining", "sft", "rl-grpo", "rl-ppo", "gym"]


def _words(source: str) -> Counter:
    counts: Counter = Counter()
    for ident in IDENT.findall(source):
        for piece in ident.split("_"):
            for word in WORD.findall(piece):
                counts[word.lower()] += 1
    return counts


def _first_line(source: str, words: set[str]) -> int:
    for number, line in enumerate(source.splitlines(), 1):
        if words & set(_words(line)):
            return number
    return 1


def scan(target: Path) -> dict:
    """Signal counts, emitted-name counts and candidate profiles for ``target``."""
    catalog = load_catalog()
    attribute_names = set(catalog["attributes"])
    signal_counts: Counter = Counter()
    signal_where: dict[str, list[str]] = defaultdict(list)
    name_counts: Counter = Counter()
    name_where: dict[str, list[str]] = defaultdict(list)
    files = python_files(target)
    for path in files:
        source = path.read_text(encoding="utf-8", errors="replace")
        rel = relative(path, target)
        words = _words(source)
        for signal, wanted in SIGNALS.items():
            hits = sum(words[w] for w in wanted)
            if hits:
                signal_counts[signal] += hits
                if len(signal_where[signal]) < 2:
                    signal_where[signal].append(f"{rel}:{_first_line(source, wanted)}")
        try:
            tree = ast.parse(source, filename=str(path))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Constant) and isinstance(node.value, str)):
                continue
            value = node.value
            if not NAME_RE.match(value) or value in attribute_names:
                continue
            for prefix, profile in PREFIXES.items():
                if value.startswith(prefix):
                    name_counts[profile] += 1
                    if len(name_where[profile]) < 2:
                        name_where[profile].append(f"{rel}:{node.lineno} ({value})")
                    break

    has = {signal: signal_counts[signal] > 0 for signal in SIGNALS}
    trains = has["optimizer update"]
    rl_loop = trains and has["rollouts"] and has["reward"]
    candidates: dict[str, list[str]] = {}

    def add(profile: str, reason: str) -> None:
        candidates.setdefault(profile, []).append(reason)

    for profile in ORDER:
        if name_counts[profile]:
            add(profile, f"holds {name_counts[profile]} name(s) of this class already")
    # Each loop mentions the other in passing, so the minor one needs a third of the
    # major one's count to stand as a workload of its own.
    grpo, ppo = signal_counts["GRPO"], signal_counts["PPO"]
    if rl_loop and grpo and grpo * 3 >= ppo:
        add("rl-grpo", "optimizer update + rollouts + reward + GRPO vocabulary")
    if rl_loop and ppo and ppo * 3 >= grpo:
        add("rl-ppo", "optimizer update + rollouts + reward + PPO vocabulary")
    if trains and has["supervised fine-tuning"]:
        add("sft", "optimizer update + supervised fine-tuning vocabulary")
    if has["environment"] and not trains:
        add("gym", "episodes against an environment or sandbox, and no optimizer update")
    unknown_rl = rl_loop and not (has["GRPO"] or has["PPO"])
    if trains and not candidates and not unknown_rl:
        add("pretraining", "optimizer update and no rollout, reward or fine-tuning signal")

    return {
        "target": str(target),
        "python_files": len(files),
        "signals": [
            {"signal": s, "count": signal_counts[s], "examples": signal_where[s]} for s in SIGNALS
        ],
        "emitted_names": [
            {"profile": p, "count": name_counts[p], "examples": name_where[p]}
            for p in ORDER
            if name_counts[p]
        ],
        "candidates": [{"profile": p, "reasons": candidates[p]} for p in ORDER if p in candidates],
        "algorithm_unknown": unknown_rl,
    }


def render(result: dict) -> str:
    lines = [
        f"target: {result['target']}   python files: {result['python_files']}",
        "",
        "| Signal | Count | Examples |",
        "|---|---|---|",
    ]
    for row in result["signals"]:
        lines.append(f"| {row['signal']} | {row['count']} | {', '.join(row['examples']) or '—'} |")
    if result["emitted_names"]:
        lines += [
            "",
            "| Names of this class already in the code | Count | Examples |",
            "|---|---|---|",
        ]
        for row in result["emitted_names"]:
            lines.append(f"| {row['profile']} | {row['count']} | {', '.join(row['examples'])} |")
    lines.append("")
    if result["candidates"]:
        for cand in result["candidates"]:
            lines.append(f"candidate profile: {cand['profile']}  ({'; '.join(cand['reasons'])})")
        if len(result["candidates"]) > 1:
            lines.append(
                "several candidates: the tree holds more than one workload. Audit each "
                "profile, or point <TARGET_PATH> at one workload."
            )
    if result["algorithm_unknown"]:
        lines.append(
            "candidate profile: rl (algorithm not identified)  (optimizer update + rollouts "
            "+ reward, and neither GRPO nor PPO vocabulary). Ask the user which it is."
        )
    if not result["candidates"] and not result["algorithm_unknown"]:
        lines.append(
            "no candidate profile: no optimizer update and no episodes against an "
            "environment. This is not a training or rollout workload."
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("target", type=Path, help="package or file to classify")
    parser.add_argument("--format", choices=["md", "json"], default="md")
    args = parser.parse_args(argv)
    if not args.target.exists():
        print(f"error: {args.target} does not exist", file=sys.stderr)
        return 2
    result = scan(args.target)
    if args.format == "json":
        print(json.dumps(result, indent=2))
    else:
        print(render(result), end="")
    return 0 if result["candidates"] or result["algorithm_unknown"] else 3


if __name__ == "__main__":
    sys.exit(main())
