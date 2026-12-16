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

"""The PyTorch training example emits only what the semconv registry defines.

Runs ``examples/pytorch-training/train.py`` against an in-memory exporter, with
asynchronous and synchronous checkpoints, then checks every span and event against
``semconv/model/``: the name is registered, and every attribute it carries is one its
record ``ref``s. Also checks when a checkpoint is reported durable. Skipped when torch
is not installed.
"""

from __future__ import annotations

import copy
import importlib.util
import sys
from collections import Counter
from concurrent.futures import Future
from pathlib import Path

import pytest
import yaml

pytest.importorskip("torch")

# Distributed Checkpoint warns that it is saving in a single process, which is the intent.
pytestmark = pytest.mark.filterwarnings("ignore:torch.distributed is disabled:UserWarning")

from opentelemetry.sdk.trace import TracerProvider  # noqa: E402
from opentelemetry.sdk.trace.export import SimpleSpanProcessor  # noqa: E402
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (  # noqa: E402
    InMemorySpanExporter,
)

import nemo.lens.semconv.attributes as attributes  # noqa: E402
from nemo.lens.semconv import spans  # noqa: E402
from nemo.lens.semconv.events import ALL_EVENTS  # noqa: E402
from nemo.lens.state import set_enabled_span_groups  # noqa: E402

_EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "pytorch-training" / "train.py"
_MODEL_DIR = Path(attributes.__file__).parent / "model"

ITERATIONS = 6
SAVE_INTERVAL = 3
EVAL_INTERVAL = 3

STEP = attributes.NV_DL_TRAINING_STEP
DURABLE = attributes.NV_DL_TRAINING_CHECKPOINT_LAST_ITERATION_STEP


@pytest.fixture(scope="module")
def example():
    spec = importlib.util.spec_from_file_location("lens_example_pytorch_training", _EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
        yield module
    finally:
        sys.modules.pop(spec.name, None)


def _refs() -> dict[str, frozenset[str]]:
    """Span or event name -> the attribute keys its model record ``ref``s."""
    out = {}
    for path in sorted(_MODEL_DIR.glob("*.yaml")):
        for group in yaml.safe_load(path.read_text()).get("groups", []):
            if group.get("type") == "span":
                name = group["id"].removeprefix("span.")
            elif group.get("type") == "event":
                name = group["name"]
            else:
                continue
            out[name] = frozenset(a["ref"] for a in group.get("attributes", []) if "ref" in a)
    return out


def _run(example, ckpt_dir: Path, iterations: int, groups=None, **kwargs):
    # run_training is called without setup_telemetry, and conftest empties the enabled
    # groups around every test, so pin them here: all of them unless the test says otherwise.
    set_enabled_span_groups(frozenset(example.GROUPS if groups is None else groups))
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    final = example.run_training(
        provider.get_tracer("test"),
        ckpt_dir=ckpt_dir,
        iterations=iterations,
        save_interval=SAVE_INTERVAL,
        eval_interval=EVAL_INTERVAL,
        **kwargs,
    )
    provider.shutdown()
    return final, exporter.get_finished_spans()


def _named(finished, name):
    return [s for s in finished if s.name == name]


def _durable_reports(finished):
    """``(finalize step, durable step)`` for every finalize that commits a checkpoint."""
    return [
        (s.attributes[STEP], s.attributes[DURABLE])
        for s in _named(finished, spans.NV_DL_TRAINING_CHECKPOINT_SAVE_FINALIZE)
        if DURABLE in s.attributes
    ]


@pytest.fixture(scope="module", params=["async", "sync"])
def runs(request, example, tmp_path_factory):
    """A fresh run to ITERATIONS, then a resumed run to 2 * ITERATIONS."""
    ckpt_dir = tmp_path_factory.mktemp(f"ckpt-{request.param}")
    sync = request.param == "sync"
    return (
        _run(example, ckpt_dir, ITERATIONS, sync_save=sync),
        _run(example, ckpt_dir, 2 * ITERATIONS, sync_save=sync),
    )


def _all_spans(runs):
    return [s for _, finished in runs for s in finished]


def test_every_span_and_event_name_is_registered(runs):
    for span in _all_spans(runs):
        assert span.name in spans.ALL_SPANS, span.name
        for event in span.events:
            assert event.name in ALL_EVENTS, event.name


def test_every_attribute_is_one_its_record_refs(runs):
    refs = _refs()
    for span in _all_spans(runs):
        extra = set(span.attributes) - refs[span.name]
        assert not extra, f"{span.name} carries unregistered {sorted(extra)}"
        for event in span.events:
            extra = set(event.attributes) - refs[event.name]
            assert not extra, f"{event.name} carries unregistered {sorted(extra)}"


def test_one_iteration_span_per_step(runs):
    (first_final, first), (second_final, second) = runs
    assert first_final == ITERATIONS
    assert second_final == 2 * ITERATIONS
    for finished, expected in (
        (first, range(1, ITERATIONS + 1)),
        (second, range(ITERATIONS + 1, 2 * ITERATIONS + 1)),
    ):
        iterations = _named(finished, spans.NV_DL_TRAINING_ITERATION)
        assert [s.attributes[STEP] for s in iterations] == list(expected)
        is_first = attributes.NV_DL_TRAINING_ITERATION_IS_FIRST
        assert [s.attributes[is_first] for s in iterations] == [True] + [False] * (
            len(iterations) - 1
        )


def test_every_save_is_reported_durable_once_after_it_was_handed_off(runs):
    (_, first), _ = runs
    saves = _named(first, spans.NV_DL_TRAINING_CHECKPOINT_SAVE)
    finalize = _named(first, spans.NV_DL_TRAINING_CHECKPOINT_SAVE_FINALIZE)
    save_steps = [s.attributes[STEP] for s in saves]
    assert save_steps == list(range(SAVE_INTERVAL, ITERATIONS + 1, SAVE_INTERVAL))
    # One finalize per pass, plus the drain at exit.
    assert len(finalize) == ITERATIONS + 1
    assert [durable for _, durable in _durable_reports(first)] == save_steps
    # Finish order, not timestamps: a commit is reported after the save that handed it off.
    order = {id(s): i for i, s in enumerate(first)}
    save_at = {s.attributes[STEP]: order[id(s)] for s in saves}
    for span in finalize:
        if DURABLE in span.attributes:
            assert order[id(span)] > save_at[span.attributes[DURABLE]]
            assert span.attributes[STEP] >= span.attributes[DURABLE]


def test_resume_loads_the_last_durable_checkpoint(runs, example):
    (_, first), (_, second) = runs
    assert not _named(first, spans.NV_DL_TRAINING_CHECKPOINT_LOAD)
    (load,) = _named(second, spans.NV_DL_TRAINING_CHECKPOINT_LOAD)
    assert load.attributes[attributes.NV_DL_TRAINING_CHECKPOINT_SOURCE_ITERATION] == ITERATIONS
    assert load.attributes[attributes.NV_DL_TRAINING_RESUME_ITERATION] == ITERATIONS


def test_each_pass_is_an_iter_block_root_holding_its_finalize(runs):
    for _, finished in runs:
        by_id = {s.context.span_id: s for s in finished}
        blocks = _named(finished, spans.NV_DL_TRAINING_ITER_BLOCK)
        steps = [s.attributes[STEP] for s in _named(finished, spans.NV_DL_TRAINING_ITERATION)]
        assert [s.attributes[STEP] for s in blocks] == steps
        assert all(s.parent is None for s in blocks)
        finalize = _named(finished, spans.NV_DL_TRAINING_CHECKPOINT_SAVE_FINALIZE)
        in_pass = [s for s in finalize if s.parent is not None]
        # Every pass finalizes once; only the drain at exit runs outside a pass.
        assert len(in_pass) == len(blocks) == len(finalize) - 1
        for span in in_pass:
            block = by_id[span.parent.span_id]
            assert block.name == spans.NV_DL_TRAINING_ITER_BLOCK
            assert block.attributes[STEP] == span.attributes[STEP]


def test_children_nest_under_their_parents(runs):
    by_id = {s.context.span_id: s for s in _all_spans(runs)}
    expected_parent = {
        spans.NV_DL_TRAINING_ITERATION: spans.NV_DL_TRAINING_ITER_BLOCK,
        spans.NV_DL_TRAINING_CHECKPOINT_EXPOSED_SAVE: spans.NV_DL_TRAINING_ITER_BLOCK,
        spans.NV_DL_TRAINING_EVALUATE: spans.NV_DL_TRAINING_ITER_BLOCK,
        spans.NV_DL_TRAINING_STARTUP_MODEL_INIT: spans.NV_DL_TRAINING_STARTUP,
        spans.NV_DL_TRAINING_STARTUP_DATALOADER: spans.NV_DL_TRAINING_STARTUP,
        spans.NV_DL_TRAINING_ITERATION_FORWARD_BACKWARD: spans.NV_DL_TRAINING_ITERATION,
        spans.NV_DL_TRAINING_ITERATION_OPTIMIZER_STEP: spans.NV_DL_TRAINING_ITERATION,
        spans.NV_DL_TRAINING_CHECKPOINT_SAVE: spans.NV_DL_TRAINING_CHECKPOINT_EXPOSED_SAVE,
        spans.NV_DL_TRAINING_CHECKPOINT_SAVE_STATE_DICT: spans.NV_DL_TRAINING_CHECKPOINT_SAVE,
        spans.NV_DL_TRAINING_CHECKPOINT_SAVE_IO_WRITE: spans.NV_DL_TRAINING_CHECKPOINT_SAVE,
        spans.NV_DL_TRAINING_CHECKPOINT_LOAD_IO_READ: spans.NV_DL_TRAINING_CHECKPOINT_LOAD,
        spans.NV_DL_TRAINING_EVALUATE_STEP: spans.NV_DL_TRAINING_EVALUATE,
    }
    seen = Counter()
    for span in by_id.values():
        if span.name in expected_parent:
            assert by_id[span.parent.span_id].name == expected_parent[span.name], span.name
            seen[span.name] += 1
    assert set(seen) == set(expected_parent)


class _SlowWrite(Future):
    """An async-save future whose write runs only when someone waits on it.

    Stands in for a write that is still in flight on every non-blocking finalize.
    """

    def __init__(self, write):
        super().__init__()
        self._write = write

    def result(self, timeout=None):
        if not self.done():
            self._write()
            self.set_result(None)
        return super().result(timeout)


@pytest.fixture
def slow_writes(example, monkeypatch):
    real_save = example.dcp.save

    def async_save(state_dict, *, checkpoint_id, **_):
        staged = copy.deepcopy(state_dict)
        return _SlowWrite(lambda: real_save(staged, checkpoint_id=checkpoint_id))

    monkeypatch.setattr(example.dcp, "async_save", async_save)


def test_an_in_flight_write_is_reported_on_the_pass_that_commits_it(example, slow_writes, tmp_path):
    _, finished = _run(example, tmp_path, ITERATIONS)
    # Saved at 3; still writing on passes 4 and 5; committed when the save at 6 waits
    # for it. The save at 6 commits in the drain at exit.
    assert _durable_reports(finished) == [(6, 3), (6, 6)]
    assert example.latest_durable_step(tmp_path) == ITERATIONS


def test_a_run_killed_mid_write_resumes_from_the_previous_checkpoint(
    example, slow_writes, tmp_path
):
    _, killed = _run(example, tmp_path, ITERATIONS, drain_at_exit=False)
    assert _durable_reports(killed) == [(6, 3)]
    assert example.latest_durable_step(tmp_path) == SAVE_INTERVAL

    _, resumed = _run(example, tmp_path, ITERATIONS)
    (load,) = _named(resumed, spans.NV_DL_TRAINING_CHECKPOINT_LOAD)
    assert load.attributes[attributes.NV_DL_TRAINING_CHECKPOINT_SOURCE_ITERATION] == SAVE_INTERVAL
    iterations = _named(resumed, spans.NV_DL_TRAINING_ITERATION)
    assert [s.attributes[STEP] for s in iterations] == list(
        range(SAVE_INTERVAL + 1, ITERATIONS + 1)
    )


def test_the_default_preset_leaves_out_the_per_step_spans_and_events(example, tmp_path):
    _, finished = _run(example, tmp_path, ITERATIONS, groups=example.PRESETS["default"])
    names = {s.name for s in finished}
    assert {
        spans.NV_DL_TRAINING_STARTUP,
        spans.NV_DL_TRAINING_ITER_BLOCK,
        spans.NV_DL_TRAINING_CHECKPOINT_SAVE,
        spans.NV_DL_TRAINING_CHECKPOINT_SAVE_FINALIZE,
        spans.NV_DL_TRAINING_EVALUATE,
    } <= names
    assert not names & {
        spans.NV_DL_TRAINING_ITERATION,
        spans.NV_DL_TRAINING_ITERATION_FORWARD_BACKWARD,
        spans.NV_DL_TRAINING_ITERATION_OPTIMIZER_STEP,
    }
    assert not any(s.events for s in finished)
    # Gating spans off never changes what is trained or saved.
    assert _durable_reports(finished)
