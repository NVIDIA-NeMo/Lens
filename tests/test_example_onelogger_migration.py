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

"""The OneLogger migration example: spans are added, and nothing else changes.

Runs ``examples/onelogger-migration/before/train.py`` and ``after/train.py`` and checks
that the migrated loop trains to the same weights and sends OneLogger the same calls,
with telemetry off and on, and that what it emits is what the semconv registry defines.
Skipped when torch is not installed.
"""

from __future__ import annotations

import argparse
import atexit
import functools
import signal
import sys

import pytest

torch = pytest.importorskip("torch")

import nemo.lens.semconv.attributes as attributes  # noqa: E402
from nemo.lens.semconv import spans  # noqa: E402
from tests.conftest import InMemorySpanExporter  # noqa: E402
from tests.test_skill_onelogger_migration import (  # noqa: E402
    EXAMPLE,
    assert_conformant,
    load_module,
)

SAMPLES = 24  # 6 iterations at the example's micro-batch size of 4
ITERATIONS = 6
SAVE_INTERVAL = 3
EVAL_BATCHES = 4

STEP = attributes.NV_DL_TRAINING_STEP


def _args(ckpt_dir) -> argparse.Namespace:
    return argparse.Namespace(
        ckpt_dir=ckpt_dir, epochs=1, samples=SAMPLES, save_interval=SAVE_INTERVAL
    )


def _calls(one_logger) -> list:
    """The callbacks OneLogger was sent, minus the one wall-clock argument."""
    return [
        (name, {k: v for k, v in kwargs.items() if k != "app_start_time"})
        for name, kwargs in one_logger.calls
    ]


def _same_weights(a, b) -> bool:
    a, b = a.state_dict(), b.state_dict()
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


@pytest.fixture
def before():
    module = load_module("lens_example_onelogger_before", EXAMPLE / "before" / "train.py")
    yield module
    sys.modules.pop(module.__name__, None)


@pytest.fixture
def after(monkeypatch):
    """``after/train.py`` with its sibling ``telemetry`` shim, freshly imported."""
    monkeypatch.syspath_prepend(str(EXAMPLE / "after"))
    monkeypatch.delitem(sys.modules, "telemetry", raising=False)
    sigterm = signal.getsignal(signal.SIGTERM)
    module = load_module("lens_example_onelogger_after", EXAMPLE / "after" / "train.py")
    yield module
    module.telemetry.shutdown()
    atexit.unregister(module.telemetry.shutdown)
    signal.signal(signal.SIGTERM, sigterm)
    sys.modules.pop(module.__name__, None)
    sys.modules.pop("telemetry", None)


def _run_with_spans(after, monkeypatch, ckpt_dir, groups="per_step"):
    """Train with telemetry on; return the model, the OneLogger stand-in and the spans."""
    exporter = InMemorySpanExporter()
    monkeypatch.setenv("EXAMPLE_OTEL_ENABLED", "1")
    monkeypatch.setenv("EXAMPLE_OTEL_SPAN_GROUPS", groups)
    monkeypatch.setattr(
        after.telemetry,
        "setup",
        functools.partial(after.telemetry.setup, span_exporter=exporter),
    )
    model, one_logger = after.train(_args(ckpt_dir))
    after.telemetry.shutdown()
    return model, one_logger, exporter.get_finished_spans()


def _named(finished, name):
    return [s for s in finished if s.name == name]


def test_adding_spans_changes_neither_training_nor_the_onelogger_calls(
    before, after, monkeypatch, tmp_path
):
    base_model, base_logger = before.train(_args(tmp_path / "before"))
    model, one_logger, finished = _run_with_spans(after, monkeypatch, tmp_path / "after")

    assert finished
    assert len(base_logger.calls) > 2 * ITERATIONS
    assert _calls(one_logger) == _calls(base_logger)
    assert _same_weights(model, base_model)
    assert sorted(p.name for p in (tmp_path / "after").iterdir()) == sorted(
        p.name for p in (tmp_path / "before").iterdir()
    )


def test_telemetry_is_off_unless_enabled(before, after, monkeypatch, tmp_path):
    exporter = InMemorySpanExporter()
    monkeypatch.setattr(
        after.telemetry,
        "setup",
        functools.partial(after.telemetry.setup, span_exporter=exporter),
    )
    base_model, base_logger = before.train(_args(tmp_path / "before"))
    model, one_logger = after.train(_args(tmp_path / "after"))
    after.telemetry.shutdown()

    assert exporter.get_finished_spans() == []
    assert _calls(one_logger) == _calls(base_logger)
    assert _same_weights(model, base_model)


def test_everything_emitted_is_what_the_registry_defines(after, monkeypatch, tmp_path):
    _, _, finished = _run_with_spans(after, monkeypatch, tmp_path)
    assert_conformant(finished)
    resource = finished[0].resource.attributes
    assert resource[attributes.NV_DL_RANK] == 0
    assert resource[attributes.NV_DL_WORLD_SIZE] == 1
    assert resource[attributes.NV_DL_TRAINING_CONFIG_MICRO_BATCH_SIZE] == 4
    assert resource[attributes.NV_DL_TRAINING_CONFIG_GLOBAL_BATCH_SIZE] == 32
    assert resource[attributes.NV_DL_TRAINING_TARGET_TRAIN_ITERS] == 1000


def test_one_iteration_span_per_onelogger_train_batch(after, monkeypatch, tmp_path):
    _, one_logger, finished = _run_with_spans(after, monkeypatch, tmp_path)
    batches = [name for name, _ in one_logger.calls if name == "on_train_batch_start"]
    iterations = _named(finished, spans.NV_DL_TRAINING_ITERATION)
    passes = _named(finished, spans.NV_DL_TRAINING_ITER_BLOCK)

    assert len(iterations) == len(batches) == ITERATIONS
    assert [s.attributes[STEP] for s in iterations] == list(range(1, ITERATIONS + 1))
    is_first = attributes.NV_DL_TRAINING_ITERATION_IS_FIRST
    assert [s.attributes[is_first] for s in iterations] == [True] + [False] * (ITERATIONS - 1)
    # Each pass is a fresh root holding its iteration, which holds the two phases.
    assert [s.parent for s in passes] == [None] * ITERATIONS
    assert [s.parent.span_id for s in iterations] == [s.context.span_id for s in passes]
    for name in (
        spans.NV_DL_TRAINING_ITERATION_FORWARD_BACKWARD,
        spans.NV_DL_TRAINING_ITERATION_OPTIMIZER_STEP,
    ):
        assert [s.parent.span_id for s in _named(finished, name)] == [
            s.context.span_id for s in iterations
        ]


def test_startup_spans_nest_under_the_startup_root(after, monkeypatch, tmp_path):
    _, _, finished = _run_with_spans(after, monkeypatch, tmp_path)
    (startup,) = _named(finished, spans.NV_DL_TRAINING_STARTUP)
    assert startup.parent is None
    assert startup.resource.attributes["service.name"] == "nv.dl.training"
    for name in (spans.NV_DL_TRAINING_STARTUP_MODEL_INIT, spans.NV_DL_TRAINING_STARTUP_DATALOADER):
        (child,) = _named(finished, name)
        assert child.parent.span_id == startup.context.span_id
    assert not _named(finished, spans.NV_DL_TRAINING_CHECKPOINT_LOAD)


def test_each_save_is_reported_durable_in_its_own_pass(after, monkeypatch, tmp_path):
    _, _, finished = _run_with_spans(after, monkeypatch, tmp_path)
    save_steps = list(range(SAVE_INTERVAL, ITERATIONS + 1, SAVE_INTERVAL))
    saves = _named(finished, spans.NV_DL_TRAINING_CHECKPOINT_SAVE)
    exposed = _named(finished, spans.NV_DL_TRAINING_CHECKPOINT_EXPOSED_SAVE)
    finalize = _named(finished, spans.NV_DL_TRAINING_CHECKPOINT_SAVE_FINALIZE)
    durable = attributes.NV_DL_TRAINING_CHECKPOINT_LAST_ITERATION_STEP

    assert [s.attributes[STEP] for s in saves] == save_steps
    assert [s.parent.span_id for s in saves] == [s.context.span_id for s in exposed]
    # One finalize per pass; only the passes that saved report a durable step.
    assert [s.attributes[STEP] for s in finalize] == list(range(1, ITERATIONS + 1))
    assert [s.attributes[durable] for s in finalize if durable in s.attributes] == save_steps


def test_validation_becomes_one_evaluate_span_with_a_step_per_batch(after, monkeypatch, tmp_path):
    _, _, finished = _run_with_spans(after, monkeypatch, tmp_path)
    (evaluate,) = _named(finished, spans.NV_DL_TRAINING_EVALUATE)
    steps = _named(finished, spans.NV_DL_TRAINING_EVALUATE_STEP)
    assert evaluate.attributes[STEP] == ITERATIONS
    assert evaluate.attributes[attributes.NV_DL_TRAINING_EVALUATE_ITERATION_COUNT] == EVAL_BATCHES
    assert [s.attributes[attributes.NV_DL_TRAINING_EVALUATE_ITERATION] for s in steps] == list(
        range(EVAL_BATCHES)
    )
    assert all(s.parent.span_id == evaluate.context.span_id for s in steps)


def test_a_pretrained_checkpoint_is_loaded_under_a_load_span(after, monkeypatch, tmp_path):
    pretrained = tmp_path / "pretrained.ckpt"
    torch.save(after.SimpleModel().state_dict(), pretrained)
    _, one_logger, finished = _run_with_spans(after, monkeypatch, tmp_path)
    (load,) = _named(finished, spans.NV_DL_TRAINING_CHECKPOINT_LOAD)
    # A root span, though the load runs while the startup span is open.
    assert load.parent is None
    assert load.attributes[attributes.NV_DL_TRAINING_CHECKPOINT_SOURCE_PATH] == str(pretrained)
    assert "on_load_checkpoint_start" in [name for name, _ in one_logger.calls]


def test_the_default_preset_keeps_the_per_iteration_spans_off(after, monkeypatch, tmp_path):
    _, _, finished = _run_with_spans(after, monkeypatch, tmp_path, groups="default")
    names = {s.name for s in finished}
    assert spans.NV_DL_TRAINING_ITERATION not in names
    assert len(_named(finished, spans.NV_DL_TRAINING_ITER_BLOCK)) == ITERATIONS
    assert spans.NV_DL_TRAINING_CHECKPOINT_SAVE in names
    assert spans.NV_DL_TRAINING_EVALUATE in names
