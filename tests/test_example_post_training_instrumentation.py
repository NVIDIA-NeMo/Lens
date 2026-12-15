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

"""The post-training instrumentation example: spans are added, training is unchanged.

Runs ``examples/post-training-instrumentation/before/train.py`` and ``after/train.py``
and checks that the instrumented loop trains to the same policy with telemetry off and
on, that what it emits is what the semconv registry defines, and that the numbers the
example's README reports are the ones the skill's scripts print. Needs no torch.
"""

from __future__ import annotations

import argparse
import atexit
import json
import os
import signal
import subprocess
import sys
from collections import Counter

import pytest

import nemo.lens.semconv.attributes as attributes
from nemo.lens.semconv import spans
from tests.conftest import InMemorySpanExporter
from tests.test_skill_instrument_semconv import EXAMPLE, SKILL
from tests.test_skill_onelogger_migration import assert_conformant, load_module

STEPS = 20
GROUP_SIZE = 8
SAVE_INTERVAL = 10
VAL_INTERVAL = 5
PROMPTS = 4

BUCKET = attributes.RL_BUCKET
ITERATION = attributes.RL_ITERATION

# Units of the rl-grpo profile this single-process loop does not have, as the README lists.
NOT_APPLICABLE = [
    spans.RL_VLLM_LOAD_MODEL,
    spans.RL_SC_POLICY_AND_REFERENCE_LOGPROBS,
    spans.RL_SC_LOGPROB_INFERENCE_PREP,
    spans.RL_GYM_RUN_ROLLOUTS,
    spans.RL_DATA_PLANE_PUT,
    spans.RL_DATA_PLANE_GET,
    spans.RL_DATA_PLANE_CAPTURE_CHECKPOINT,
    spans.RL_DATA_PLANE_SAVE_CHECKPOINT,
    spans.RL_DATA_PLANE_LOAD_CHECKPOINT,
    spans.RL_DATA_PLANE_RESTORE_SHARDS,
    spans.RL_WEIGHT_SYNC,
    spans.RL_SC_ROLLOUT_CHECKPOINT_SAVE,
    spans.RL_CHECKPOINT_FINALIZE,
    spans.RL_IDLE_BUFFER_STARVATION,
    spans.RL_IDLE_REFIT_BUBBLE,
]


def _args(ckpt_dir, steps: int = STEPS) -> argparse.Namespace:
    return argparse.Namespace(
        ckpt_dir=ckpt_dir,
        steps=steps,
        group_size=GROUP_SIZE,
        learning_rate=2.0,
        save_interval=SAVE_INTERVAL,
        val_interval=VAL_INTERVAL,
        seed=0,
    )


@pytest.fixture
def before():
    module = load_module("lens_example_post_training_before", EXAMPLE / "before" / "train.py")
    yield module
    sys.modules.pop(module.__name__, None)


@pytest.fixture
def after(monkeypatch):
    """``after/train.py`` with its sibling ``telemetry`` shim, freshly imported."""
    monkeypatch.syspath_prepend(str(EXAMPLE / "after"))
    monkeypatch.delitem(sys.modules, "telemetry", raising=False)
    sigterm = signal.getsignal(signal.SIGTERM)
    module = load_module("lens_example_post_training_after", EXAMPLE / "after" / "train.py")
    yield module
    module.telemetry.shutdown()
    atexit.unregister(module.telemetry.shutdown)
    signal.signal(signal.SIGTERM, sigterm)
    sys.modules.pop(module.__name__, None)
    sys.modules.pop("telemetry", None)


def _run_with_spans(after, monkeypatch, ckpt_dir, groups="profiling"):
    """Train with telemetry on; return the policy and the spans."""
    exporter = InMemorySpanExporter()
    monkeypatch.setenv("TOYRL_OTEL_SPAN_GROUPS", groups)
    after.telemetry.setup(enabled=True, service_name="toy-rl", span_exporter=exporter)
    policy = after.train(_args(ckpt_dir))
    after.telemetry.shutdown()
    return policy, exporter.get_finished_spans()


def _named(finished, name):
    return [s for s in finished if s.name == name]


def _children(finished, parent):
    return [s for s in finished if s.parent and s.parent.span_id == parent.context.span_id]


def test_training_is_unchanged_with_telemetry_off(before, after, tmp_path, capsys):
    base = before.train(_args(tmp_path / "before"))
    base_out = capsys.readouterr().out
    policy = after.train(_args(tmp_path / "after"))

    assert capsys.readouterr().out == base_out
    assert "validation reward" in base_out
    assert policy.scores == base.scores and policy.version == base.version == STEPS
    assert (tmp_path / "after" / "policy.json").read_bytes() == (
        tmp_path / "before" / "policy.json"
    ).read_bytes()


def test_training_is_unchanged_with_telemetry_on(before, after, monkeypatch, tmp_path):
    base = before.train(_args(tmp_path / "before"))
    policy, finished = _run_with_spans(after, monkeypatch, tmp_path / "after")

    assert finished
    assert policy.scores == base.scores
    assert (tmp_path / "after" / "policy.json").read_bytes() == (
        tmp_path / "before" / "policy.json"
    ).read_bytes()


def test_a_resumed_run_continues_from_the_checkpoint(before, after, monkeypatch, tmp_path):
    base = before.train(_args(tmp_path / "before"))
    after.train(_args(tmp_path / "after", steps=SAVE_INTERVAL))
    policy, finished = _run_with_spans(after, monkeypatch, tmp_path / "after")

    steps = _named(finished, spans.RL_SC_STEP)
    assert [s.attributes[ITERATION] for s in steps] == list(range(SAVE_INTERVAL + 1, STEPS + 1))
    assert policy.version == base.version
    # generation is seeded per run, so a resumed run samples differently; the shape holds
    assert set(policy.scores) == set(base.scores)


def test_emits_only_registry_spans_with_the_registry_attributes(after, monkeypatch, tmp_path):
    _, finished = _run_with_spans(after, monkeypatch, tmp_path)
    assert_conformant(finished)
    assert Counter(s.name for s in finished) == {
        spans.RL_STARTUP: 1,
        spans.RL_POLICY_LOAD_MODEL: 1,
        spans.RL_SC_JOB: 1,
        spans.RL_SC_STEP: STEPS,
        spans.RL_SC_GENERATE_AND_PUSH: STEPS * PROMPTS,
        spans.RL_GRPO_REWARD_CALCULATION: STEPS + STEPS // VAL_INTERVAL,
        spans.RL_SC_ADVANTAGE_CALCULATION: STEPS,
        spans.RL_SC_TRAINING_PREP: STEPS,
        spans.RL_SC_POLICY_TRAINING: STEPS,
        spans.RL_SC_POLICY_OPTIMIZER_STEP: STEPS,
        spans.RL_SC_CHECKPOINTING: STEPS // SAVE_INTERVAL,
        spans.RL_GRPO_EVALUATE: STEPS // VAL_INTERVAL,
    }


def test_each_step_holds_its_phases_as_siblings(after, monkeypatch, tmp_path):
    _, finished = _run_with_spans(after, monkeypatch, tmp_path)
    (job,) = _named(finished, spans.RL_SC_JOB)
    steps = _named(finished, spans.RL_SC_STEP)
    assert [s.attributes[ITERATION] for s in steps] == list(range(1, STEPS + 1))
    # the weights a step generates with are the ones the step before it wrote
    assert [s.attributes[attributes.RL_WEIGHT_VERSION] for s in steps] == list(range(STEPS))

    phases = [
        spans.RL_SC_GENERATE_AND_PUSH,
        spans.RL_GRPO_REWARD_CALCULATION,
        spans.RL_SC_ADVANTAGE_CALCULATION,
        spans.RL_SC_TRAINING_PREP,
        spans.RL_SC_POLICY_TRAINING,
        spans.RL_SC_POLICY_OPTIMIZER_STEP,
    ]
    for step in steps:
        assert step.parent.span_id == job.context.span_id
        children = _children(finished, step)
        names = [s.name for s in sorted(children, key=lambda s: s.start_time)]
        expected = [spans.RL_SC_GENERATE_AND_PUSH] * PROMPTS + phases[1:]
        if step.attributes[ITERATION] % SAVE_INTERVAL == 0:
            expected.append(spans.RL_SC_CHECKPOINTING)
        assert names == expected
        # a bucketed span holds no other span: the split of Policy.update is what allows it
        for child in children:
            if BUCKET in child.attributes:
                assert _children(finished, child) == []


def test_buckets_are_the_registrys_and_validation_is_overhead(after, monkeypatch, tmp_path):
    _, finished = _run_with_spans(after, monkeypatch, tmp_path)
    for name in (spans.RL_SC_JOB, spans.RL_SC_STEP, spans.RL_STARTUP, spans.RL_GRPO_EVALUATE):
        assert all(BUCKET not in s.attributes for s in _named(finished, name)), name
    productive = {spans.RL_SC_POLICY_TRAINING, spans.RL_SC_POLICY_OPTIMIZER_STEP}
    for span in finished:
        if span.name in productive:
            assert span.attributes[BUCKET] == "productive"

    evaluations = _named(finished, spans.RL_GRPO_EVALUATE)
    assert [s.attributes[ITERATION] for s in evaluations] == [5, 10, 15, 20]
    inside = [s for e in evaluations for s in _children(finished, e)]
    assert [s.name for s in inside] == [spans.RL_GRPO_REWARD_CALCULATION] * len(evaluations)
    assert {s.attributes[BUCKET] for s in inside} == {"overhead"}
    # the generation a validation pass does is not a training rollout, and is not named one
    in_training = [s for s in _named(finished, spans.RL_GRPO_REWARD_CALCULATION) if s not in inside]
    assert len(in_training) == STEPS


def test_the_default_preset_emits_no_per_step_spans(after, monkeypatch, tmp_path):
    _, finished = _run_with_spans(after, monkeypatch, tmp_path, groups="default")
    assert Counter(s.name for s in finished) == {
        spans.RL_STARTUP: 1,
        spans.RL_POLICY_LOAD_MODEL: 1,
        spans.RL_SC_JOB: 1,
        spans.RL_SC_CHECKPOINTING: STEPS // SAVE_INTERVAL,
        spans.RL_GRPO_EVALUATE: STEPS // VAL_INTERVAL,
    }


def test_telemetry_is_off_unless_enabled(after, monkeypatch, tmp_path):
    exporter = InMemorySpanExporter()
    monkeypatch.delenv("TOYRL_OTEL_ENABLED", raising=False)
    monkeypatch.delenv("NEMO_LENS_ENABLED", raising=False)
    after.telemetry.setup(span_exporter=exporter)
    after.train(_args(tmp_path))
    after.telemetry.shutdown()
    assert exporter.get_finished_spans() == []


def test_a_console_run_passes_the_skills_validator(tmp_path):
    """What SKILL.md step 7 does: run with the console exporter, validate the log."""
    env = {
        **os.environ,
        "TOYRL_OTEL_ENABLED": "1",
        "TOYRL_OTEL_EXPORTER": "console",
        "TOYRL_OTEL_SPAN_GROUPS": "profiling",
        "TOYRL_OTEL_METRICS_ENABLED": "0",
        "PYTHONPATH": os.pathsep.join(p for p in sys.path if p),
    }
    run = subprocess.run(
        [sys.executable, str(EXAMPLE / "after" / "train.py"), "--ckpt-dir", str(tmp_path / "c")],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    assert run.returncode == 0, run.stderr
    log = tmp_path / "run.log"
    log.write_text(run.stdout)
    check = subprocess.run(
        [
            sys.executable,
            str(SKILL / "scripts" / "validate_spans.py"),
            "--profile=rl-grpo",
            f"--log={log}",
            "--namespace=toyrl",
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert check.returncode == 0, check.stdout + check.stderr
    assert "DIFF" not in check.stdout
    assert check.stdout.count("PASS ") == 5
    assert "213 spans, 12 names" in check.stdout


def test_readme_reports_what_the_audit_prints():
    audit = load_module("lens_example_post_training_audit", SKILL / "scripts" / "audit_spans.py")
    after = EXAMPLE / "after"
    reasons = dict.fromkeys(NOT_APPLICABLE, "this loop has no such unit")
    result = audit.audit(after, "rl-grpo", [after / "telemetry.py"], not_applicable=reasons)
    assert result["summary"] == {"instrumented": 12, "no registered name": 1, "not applicable": 15}
    assert result["not_in_registry"] == [] and result["telemetry_importers"] == []

    readme = (EXAMPLE / "README.md").read_text()
    assert "12 instrumented, 0 missing, 1 no registered name, 15 not applicable" in readme
    for row in result["rows"]:
        if row["status"] == "instrumented":
            assert f"`{row['span']}`" in readme, row["span"]
    before = audit.audit(EXAMPLE / "before", "rl-grpo", [])
    assert before["summary"] == {"missing": 27, "no registered name": 1}
    assert json.dumps(before["summary"])  # the summary is plain data, as --format json prints
