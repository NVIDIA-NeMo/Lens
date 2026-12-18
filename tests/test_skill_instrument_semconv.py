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

"""The ``lens-instrument-semconv`` skill stays in step with the semconv registry.

The skill ships a snapshot of the registry, a map from each workload class to the spans
it should emit, and scripts that classify a codebase, audit it, write shim helpers and
validate a run. These tests fail when the snapshot or the map drifts from the model,
when a generated helper emits something the model does not allow, or when a script stops
telling instrumented code from uninstrumented code. None of them needs torch.
"""

from __future__ import annotations

import atexit
import json
import signal
import sys
from pathlib import Path

import pytest
from opentelemetry import trace

import nemo.lens.semconv.attributes as attributes
from nemo.lens.semconv import events, spans
from tests.conftest import InMemorySpanExporter
from tests.test_skill_onelogger_migration import SKILL as STAGE_ONE
from tests.test_skill_onelogger_migration import assert_conformant, load_module

_REPO = Path(__file__).resolve().parents[1]
SKILL = _REPO / "skills" / "lens-instrument-semconv"
EXAMPLE = _REPO / "examples" / "post-training-instrumentation"
STAGE_ONE_EXAMPLE = _REPO / "examples" / "onelogger-migration"
_MODEL_DIR = Path(attributes.__file__).parent / "model"

CATALOG = json.loads((SKILL / "references" / "semconv_catalog.json").read_text())
PROFILES = json.loads((SKILL / "references" / "workload_profiles.json").read_text())
PROFILE_NAMES = sorted(PROFILES["profiles"])
EMITTED = {**CATALOG["spans"], **CATALOG["events"]}

BUCKET = attributes.RL_BUCKET
SAMPLE = {"int": 7, "string": "x", "double": 0.5, "boolean": True}


class _Exporter(InMemorySpanExporter):
    """Reads back what has ended so far: the batch processor is flushed before each read."""

    def get_finished_spans(self):
        trace.get_tracer_provider().force_flush()
        return super().get_finished_spans()


def _script(name: str):
    return load_module(f"lens_skill_semconv_{name}", SKILL / "scripts" / f"{name}.py")


@pytest.fixture(scope="module")
def build_catalog():
    return _script("build_catalog")


@pytest.fixture(scope="module")
def classify():
    return _script("classify_workload")


@pytest.fixture(scope="module")
def audit():
    return _script("audit_spans")


@pytest.fixture(scope="module")
def extend():
    return _script("extend_shim")


@pytest.fixture(scope="module")
def validate():
    return _script("validate_spans")


@pytest.fixture(scope="module")
def base_shim() -> str:
    """The stage-one shim, rendered for a demo package."""
    render = load_module("lens_skill_semconv_render", STAGE_ONE / "scripts" / "render_shim.py")
    return render.render("demo", "DEMO_OTEL")


@pytest.fixture(scope="module")
def full_shim(extend, base_shim) -> str:
    """The shim with the helpers of every profile."""
    text = base_shim
    for profile in PROFILE_NAMES:
        text, _ = extend.extend(text, profile)
    return text


@pytest.fixture(scope="module")
def generated(extend, base_shim) -> set[str]:
    """Names of the helpers stage two writes; the rest are stage one's, tested there."""
    names = set()
    for profile in PROFILE_NAMES:
        _, report = extend.extend(base_shim, profile)
        names.update(helper for helper, _ in report["added"])
    return names


@pytest.fixture
def shim(full_shim, tmp_path, monkeypatch):
    """The full shim as a live module with every span group on, and its exporter."""
    path = tmp_path / "telemetry.py"
    path.write_text(full_shim)
    sigterm = signal.getsignal(signal.SIGTERM)
    monkeypatch.setenv("DEMO_OTEL_SPAN_GROUPS", "profiling")
    module = load_module("lens_skill_semconv_shim", path)
    exporter = _Exporter()
    module.setup(enabled=True, span_exporter=exporter)
    yield module, exporter
    module.shutdown()
    atexit.unregister(module.shutdown)
    signal.signal(signal.SIGTERM, sigterm)
    sys.modules.pop(module.__name__, None)


def _units(profile: str, shapes=("block", "record", "event")) -> list[dict]:
    return [u for u in PROFILES["profiles"][profile]["units"] if u["span"] and u["shape"] in shapes]


def _arguments(extend, unit: dict) -> tuple[list, dict, dict]:
    """(positional, keyword, the attributes they should produce) for a unit's helper."""
    record = EMITTED[unit["span"]]
    fixed = unit.get("fixed", {})
    args, kwargs, expected = [], {}, dict(fixed)
    for ref in record["attributes"]:
        name = ref["name"]
        if name == BUCKET or name in fixed:
            continue
        value = SAMPLE[CATALOG["attributes"][name]["type"]]
        expected[name] = value
        if ref["requirement"] == "required":
            args.append(value)
        else:
            kwargs[extend._param(name)] = value
    return args, kwargs, expected


# ---------------------------------------------------------------------------
# The snapshot and the profiles against the model
# ---------------------------------------------------------------------------


def test_catalog_is_the_model(build_catalog) -> None:
    """Fails when model/*.yaml changed and build_catalog.py was not rerun."""
    on_disk = dict(CATALOG)
    on_disk.pop("generated_on")
    assert build_catalog.build(_MODEL_DIR) == on_disk
    assert build_catalog.main(["--check"]) == 0


def test_catalog_constants_resolve_to_the_generated_names() -> None:
    assert set(CATALOG["spans"]) == set(spans.ALL_SPANS)
    assert set(CATALOG["events"]) == set(events.ALL_EVENTS)
    for name, record in CATALOG["spans"].items():
        assert getattr(spans, record["constant"]) == name
    for name, record in CATALOG["events"].items():
        assert getattr(events, record["constant"]) == name
    for name, record in CATALOG["attributes"].items():
        assert getattr(attributes, record["constant"]) == name


@pytest.mark.parametrize("profile", PROFILE_NAMES)
def test_profile_names_only_what_the_registry_holds(profile: str) -> None:
    spec = PROFILES["profiles"][profile]
    assert spec["step_span"] in CATALOG["spans"]
    for unit in spec["units"]:
        span = unit["span"]
        assert unit["expect"] in ("core", "conditional")
        assert (unit["expect"] == "conditional") == ("when" in unit), unit
        if span is None:
            assert unit["gap"], unit
            continue
        assert span in EMITTED, f"{profile}: {span} is not registered"
        assert unit["shape"] in ("block", "record", "event", "external")
        assert (unit["shape"] == "event") == (span in CATALOG["events"])
        if unit["shape"] != "external":
            assert unit["group"] in PROFILES["groups"], unit
            assert unit["helper"].isidentifier()
        if unit["parent"]:
            assert unit["parent"] in CATALOG["spans"], unit
        allowed = {a["name"] for a in EMITTED[span]["attributes"]}
        assert set(unit.get("fixed", {})) <= allowed, unit


def test_every_registered_span_is_in_a_profile() -> None:
    """A name added to the registry must be given a unit of work, or a stated reason."""
    used = {u["span"] for spec in PROFILES["profiles"].values() for u in spec["units"]}
    unassigned = set(PROFILES["unassigned"])
    names = {n for n in EMITTED if n.startswith(("nv.dl.", "rl.", "gym."))}
    assert not names - used - unassigned
    assert not unassigned & used


def test_a_name_that_says_its_loop_stays_in_that_loops_profile() -> None:
    """``rl.grpo.*`` on an SFT loop would label the data with another algorithm."""
    owners = {"rl.grpo.": {"rl-grpo"}, "rl.ppo.": {"rl-ppo"}, "rl.sft_v2.": {"sft"}}
    namespaces = {"pretraining": ("nv.dl.",), "gym": ("gym.",)}
    for profile, spec in PROFILES["profiles"].items():
        for unit in spec["units"]:
            span = unit["span"]
            if span is None:
                continue
            for prefix, allowed in owners.items():
                if span.startswith(prefix):
                    assert profile in allowed, f"{span} in {profile}"
            if profile in namespaces:
                assert span.startswith(namespaces[profile]), f"{span} in {profile}"
            else:
                assert span.startswith("rl."), f"{span} in {profile}"


def test_skill_md_states_the_snapshot_it_ships() -> None:
    text = (SKILL / "SKILL.md").read_text()
    assert f"generated\n{CATALOG['generated_on']}" in text or CATALOG["generated_on"] in text
    assert f"({len(CATALOG['spans'])} spans, {len(CATALOG['events'])} events)" in text
    for profile in PROFILE_NAMES:
        assert f"`{profile}`" in text


# ---------------------------------------------------------------------------
# extend_shim.py
# ---------------------------------------------------------------------------


def test_extending_is_repeatable_and_order_free(extend, base_shim) -> None:
    forward = base_shim
    for profile in PROFILE_NAMES:
        forward, _ = extend.extend(forward, profile)
    again, report = extend.extend(forward, PROFILE_NAMES[0])
    assert again == forward
    assert report["profiles"] == sorted(PROFILE_NAMES, key=list(PROFILES["profiles"]).index)
    backward = base_shim
    for profile in reversed(PROFILE_NAMES):
        backward, _ = extend.extend(backward, profile)
    assert backward == forward


def test_stage_one_helpers_are_kept_not_written_twice(extend, base_shim) -> None:
    text, report = extend.extend(base_shim, "pretraining")
    kept = dict((span, helper) for helper, span in report["kept"])
    assert kept[spans.NV_DL_TRAINING_ITERATION] == "iteration_span"
    assert kept[spans.NV_DL_TRAINING_CHECKPOINT_SAVE] == "checkpoint_save_span"
    assert kept[events.NV_DL_TRAINING_OBJECTIVE] == "record_objective"
    added = dict((span, helper) for helper, span in report["added"])
    assert not set(kept) & set(added)
    assert spans.NV_DL_TRAINING_CHECKPOINT_SAVE_IO_WRITE in added
    assert set(report["external"]) == {n for n in spans.ALL_SPANS if n.startswith("nv.dl.launch")}
    assert text.count("def iteration_span(") == 1
    # every pretraining span that Python can emit now has exactly one helper
    by_constant, _ = extend.existing_helpers(text)
    for unit in _units("pretraining"):
        assert EMITTED[unit["span"]]["constant"] in by_constant, unit["span"]


def test_package_helpers_above_the_region_survive(extend, base_shim) -> None:
    private = '\n\n_SPAN_ENV = "nv.demo.env_setup"\n\n\ndef env_setup_span():\n    return None\n'
    first, _ = extend.extend(base_shim + private, "sft")
    second, _ = extend.extend(first, "gym")
    assert second.count("def env_setup_span()") == 1
    assert second.index("def env_setup_span()") < second.index(extend.BEGIN)
    assert second.rstrip().endswith(extend.END)


def test_a_module_that_is_not_the_shim_is_refused(extend, tmp_path, capsys) -> None:
    other = tmp_path / "instrumentation.py"
    other.write_text("import logging\n\nlogger = logging.getLogger(__name__)\n")
    assert extend.main(["--shim", str(other), "--profile", "sft"]) == 3
    assert "not a shim rendered by lens-migrate-onelogger" in capsys.readouterr().err
    assert extend.BEGIN not in other.read_text()


def test_a_taken_helper_name_stops_the_run(extend, base_shim) -> None:
    clash = base_shim + "\n\ndef rl_startup_span():\n    return None\n"
    with pytest.raises(extend.ShimError) as raised:
        extend.extend(clash, "sft")
    assert raised.value.code == 4


def test_create_renders_the_stage_one_shim_first(extend, base_shim, tmp_path, capsys) -> None:
    path = tmp_path / "pkg" / "telemetry.py"
    assert extend.main(["--shim", str(path), "--profile", "sft"]) == 2
    assert "--create" in capsys.readouterr().err
    args = ["--shim", str(path), "--profile", "sft", "--create"]
    assert extend.main([*args, "--namespace", "demo", "--env-prefix", "DEMO_OTEL"]) == 0
    assert path.read_text() == extend.extend(base_shim, "sft")[0]


def test_example_shim_is_what_the_scripts_generate(extend) -> None:
    """The committed shim is the generated one, so ruff also checks the generator's output."""
    render = load_module("lens_skill_semconv_render2", STAGE_ONE / "scripts" / "render_shim.py")
    expected, _ = extend.extend(render.render("toyrl", "TOYRL_OTEL"), "rl-grpo")
    assert (EXAMPLE / "after" / "telemetry.py").read_text() == expected


# ---------------------------------------------------------------------------
# What the generated helpers emit
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("profile", PROFILE_NAMES)
def test_block_helpers_emit_their_span_with_the_registry_bucket(
    profile, shim, extend, generated
) -> None:
    module, exporter = shim
    checked = 0
    for unit in _units(profile, shapes=("block",)):
        if unit["helper"] not in generated:
            continue
        helper = getattr(module, unit["helper"])
        checked += 1
        exporter.clear()
        args, kwargs, expected = _arguments(extend, unit)
        with helper(*args, **kwargs) as span:
            assert span is not None, unit["helper"]
        (finished,) = exporter.get_finished_spans()
        assert finished.name == unit["span"]
        bucket = CATALOG["spans"][unit["span"]]["bucket"]
        if bucket:
            expected[BUCKET] = bucket
        assert dict(finished.attributes) == expected, unit["helper"]
        assert_conformant([finished])
    assert checked >= 5


def test_an_umbrella_never_carries_a_bucket(shim) -> None:
    module, exporter = shim
    with module.rl_sc_step_span(3, 2), module.rl_sc_generate_and_push_span(0):
        pass
    for finished in exporter.get_finished_spans():
        assert BUCKET not in finished.attributes, finished.name


def test_a_validation_pass_charges_its_leaves_to_overhead(shim) -> None:
    module, exporter = shim
    with module.rl_sc_policy_training_span(1):
        pass
    with module.rl_grpo_evaluate_span(1):
        with module.rl_sc_policy_training_span(1):
            pass
        with module.rl_grpo_reward_calculation_span(1):
            pass
    with module.rl_sc_policy_training_span(2):
        pass
    by_order = [(s.name, s.attributes.get(BUCKET)) for s in exporter.get_finished_spans()]
    assert by_order == [
        (spans.RL_SC_POLICY_TRAINING, "productive"),
        (spans.RL_SC_POLICY_TRAINING, "overhead"),
        (spans.RL_GRPO_REWARD_CALCULATION, "overhead"),
        (spans.RL_GRPO_EVALUATE, None),
        (spans.RL_SC_POLICY_TRAINING, "productive"),
    ]


def test_a_per_item_put_can_be_left_without_a_bucket(shim) -> None:
    module, exporter = shim
    with module.rl_data_plane_put_span():
        pass
    with module.rl_data_plane_put_span(bucketed=False, iteration=4):
        pass
    first, second = exporter.get_finished_spans()
    assert first.attributes[BUCKET] == "overhead"
    assert dict(second.attributes) == {attributes.RL_ITERATION: 4}


def test_record_helpers_write_a_span_between_the_two_times(shim, extend) -> None:
    module, exporter = shim
    start, end = 1_700_000_000_000_000_000, 1_700_000_002_500_000_000
    with module.startup_span():
        module.startup_imports_record(start, end)
    recorded, parent = exporter.get_finished_spans()
    assert recorded.name == spans.NV_DL_TRAINING_STARTUP_IMPORTS
    assert (recorded.start_time, recorded.end_time) == (start, end)
    assert recorded.parent.span_id == parent.context.span_id
    for profile in PROFILE_NAMES:
        for unit in _units(profile, shapes=("record",)):
            exporter.clear()
            args, kwargs, expected = _arguments(extend, unit)
            getattr(module, unit["helper"])(start, end, *args, **kwargs)
            (finished,) = exporter.get_finished_spans()
            assert finished.name == unit["span"]
            assert dict(finished.attributes) == expected
            assert_conformant([finished])


def test_event_helper_attaches_the_registry_event(shim, extend) -> None:
    module, exporter = shim
    (unit,) = [u for u in _units("pretraining", ("event",)) if u["helper"] == "record_numerics"]
    args, kwargs, expected = _arguments(extend, unit)
    with module.iteration_span(5) as span:
        module.record_numerics(span, *args, **kwargs)
        module.record_numerics(None, *args)  # a disabled group yields None: a no-op
    (finished,) = exporter.get_finished_spans()
    (event,) = finished.events
    assert event.name == events.NV_DL_TRAINING_NUMERICS
    assert dict(event.attributes) == expected


def test_helpers_cost_nothing_when_their_group_is_off(full_shim, tmp_path, monkeypatch) -> None:
    path = tmp_path / "telemetry.py"
    path.write_text(full_shim)
    sigterm = signal.getsignal(signal.SIGTERM)
    monkeypatch.setenv("DEMO_OTEL_SPAN_GROUPS", "default")
    module = load_module("lens_skill_semconv_shim_default", path)
    exporter = _Exporter()
    module.setup(enabled=True, span_exporter=exporter)
    try:
        with module.rl_sc_step_span(1, 0) as step, module.rl_sc_job_span("grpo") as job:
            assert step is None  # TRAIN is not in the default preset
            assert job is not None
        module.rl_sc_rollout_checkpoint_save_record(1, 2)
        assert [s.name for s in exporter.get_finished_spans()] == [
            spans.RL_SC_JOB,
            spans.RL_SC_ROLLOUT_CHECKPOINT_SAVE,
        ]
    finally:
        module.shutdown()
        atexit.unregister(module.shutdown)
        signal.signal(signal.SIGTERM, sigterm)
        sys.modules.pop(module.__name__, None)


def test_extended_shim_is_a_no_op_without_lens(full_shim, tmp_path, monkeypatch) -> None:
    path = tmp_path / "telemetry.py"
    path.write_text(full_shim)
    monkeypatch.setitem(sys.modules, "nemo.lens", None)
    module = load_module("lens_skill_semconv_shim_absent", path)
    try:
        assert module._AVAILABLE is False
        with module.rl_sc_policy_training_span(1) as span:
            assert span is None
        with module.rl_grpo_evaluate_span(1) as span:
            assert span is None
        module.startup_python_record(1, 2)
        module.record_numerics(None, 1)
    finally:
        sys.modules.pop(module.__name__, None)


# ---------------------------------------------------------------------------
# classify_workload.py
# ---------------------------------------------------------------------------


def _candidates(classify, target: Path) -> list[str]:
    return [c["profile"] for c in classify.scan(target)["candidates"]]


def test_classifies_the_examples(classify) -> None:
    assert _candidates(classify, EXAMPLE / "before") == ["rl-grpo"]
    assert _candidates(classify, STAGE_ONE_EXAMPLE / "before") == ["pretraining"]
    assert _candidates(classify, _REPO / "examples" / "pytorch-training") == ["pretraining"]


def test_a_service_that_trains_nothing_has_no_profile(classify, capsys) -> None:
    target = SKILL / "evals" / "dont-act" / "files" / "eval_service"
    assert classify.main([str(target)]) == 3
    assert "no candidate profile" in capsys.readouterr().out


def test_names_already_in_the_code_decide_the_class(classify, tmp_path) -> None:
    (tmp_path / "loop.py").write_text(
        'def run(span, optimizer):\n    with span("rl.sft_v2.step"):\n        optimizer.step()\n'
    )
    assert _candidates(classify, tmp_path) == ["sft"]


def test_an_rl_loop_that_names_no_algorithm_is_left_to_the_user(classify, tmp_path, capsys) -> None:
    (tmp_path / "loop.py").write_text(
        "def step(optimizer, rollouts):\n"
        "    reward = sum(r.reward for r in rollouts)\n"
        "    optimizer.step()\n"
        "    return reward\n"
    )
    result = classify.scan(tmp_path)
    assert result["candidates"] == [] and result["algorithm_unknown"]
    assert classify.main([str(tmp_path)]) == 0
    assert "Ask the user which it is" in capsys.readouterr().out


def test_a_passing_mention_of_the_other_algorithm_is_not_a_workload(classify, tmp_path) -> None:
    body = "def step(optimizer, rollouts, reward):\n    optimizer.step()\n"
    (tmp_path / "grpo.py").write_text(body + "grpo = 1\n" * 30 + "# unlike ppo\nppo_like = 0\n")
    assert _candidates(classify, tmp_path) == ["rl-grpo"]
    (tmp_path / "ppo.py").write_text(body + "ppo = 1\n" * 30)
    assert _candidates(classify, tmp_path) == ["rl-grpo", "rl-ppo"]


# ---------------------------------------------------------------------------
# audit_spans.py
# ---------------------------------------------------------------------------


def _rows(result: dict) -> dict[str, dict]:
    return {row["span"] or row["unit"]: row for row in result["rows"]}


def test_audit_of_the_uninstrumented_example_finds_nothing(audit) -> None:
    result = audit.audit(EXAMPLE / "before", "rl-grpo", [])
    assert result["summary"] == {"missing": 27, "no registered name": 1}
    assert result["not_in_registry"] == []


def test_audit_of_the_instrumented_example_counts_helper_calls(audit) -> None:
    shim = EXAMPLE / "after" / "telemetry.py"
    result = audit.audit(EXAMPLE / "after", "rl-grpo", [shim])
    assert result["summary"] == {"instrumented": 12, "missing": 15, "no registered name": 1}
    rows = _rows(result)
    for row in result["rows"]:
        if row["status"] == "instrumented":
            assert all(s["evidence"].startswith("helper call") for s in row["sites"]), row
            assert all(s["file"] == "train.py" for s in row["sites"])
    assert "is defined and never called" in rows[spans.RL_WEIGHT_SYNC]["note"]
    assert rows[spans.RL_SC_POLICY_TRAINING]["bucket"] == "productive"
    assert result["telemetry_importers"] == []


def test_audit_reads_a_rendered_shim_as_a_helper_module_without_the_flag(
    audit, base_shim, tmp_path
) -> None:
    # An uninstrumented loop beside a shim nothing calls: no span is emitted.
    (tmp_path / "train.py").write_text("def train():\n    pass\n")
    (tmp_path / "telemetry.py").write_text(base_shim)
    result = audit.audit(tmp_path, "pretraining", [])
    assert "instrumented" not in result["summary"]
    assert result["shims"] == ["telemetry.py"]
    assert result["telemetry_importers"] == []
    assert any("without --shim" in note for note in result["notes"])
    assert "helper modules: telemetry.py" in audit.render(result)

    # With or without the flag the instrumented example reads the same.
    after = STAGE_ONE_EXAMPLE / "after"
    named = audit.audit(after, "pretraining", [after / "telemetry.py"])
    found = audit.audit(after, "pretraining", [])
    assert found["summary"] == named["summary"]
    assert [row["status"] for row in found["rows"]] == [row["status"] for row in named["rows"]]
    assert not named["notes"]


def test_audit_says_when_telemetry_importers_were_read_as_ordinary_code(audit, tmp_path) -> None:
    (tmp_path / "my_telemetry.py").write_text(
        "from nemo.lens.semconv import spans\n"
        "def iteration_span(managed_span, group):\n"
        "    return managed_span(group, spans.NV_DL_TRAINING_ITERATION)\n"
    )
    result = audit.audit(tmp_path, "pretraining", [])
    assert result["telemetry_importers"] == ["my_telemetry.py"]
    assert any("rerun with --shim" in note for note in result["notes"])
    named = audit.audit(tmp_path, "pretraining", [tmp_path / "my_telemetry.py"])
    assert not named["notes"]
    assert "instrumented" not in named["summary"]


def test_audit_of_the_stage_one_example_lists_what_stage_two_adds(audit) -> None:
    after = STAGE_ONE_EXAMPLE / "after"
    result = audit.audit(after, "pretraining", [after / "telemetry.py"])
    assert result["summary"] == {"instrumented": 13, "missing": 15}
    rows = _rows(result)
    assert rows[events.NV_DL_TRAINING_OBJECTIVE]["note"] == (
        "helper record_objective() is defined and never called"
    )
    assert "launch script" in rows[spans.NV_DL_LAUNCH]["note"]
    # one helper emits both spans, and both rows point at its call
    assert (
        rows[spans.NV_DL_TRAINING_CHECKPOINT_SAVE]["sites"]
        == (rows[spans.NV_DL_TRAINING_CHECKPOINT_EXPOSED_SAVE]["sites"])
    )


def test_a_unit_emitted_under_another_loops_name_is_not_called_missing(audit, tmp_path) -> None:
    (tmp_path / "grpo.py").write_text(
        "def step(managed_span, group, i):\n"
        '    with managed_span(group, "rl.grpo.step", **{"rl.epoch": i}):\n'
        '        with managed_span(group, "rl.grpo.generation"):\n'
        "            pass\n"
        '        with managed_span(group, "rl.grpo.reward_calculation"):\n'
        "            pass\n"
    )
    result = audit.audit(tmp_path, "rl-grpo", [])
    rows = _rows(result)
    assert rows[spans.RL_SC_STEP]["status"] == "instrumented under an unregistered name"
    assert rows[spans.RL_SC_STEP]["note"] == "emitted as `rl.grpo.step`"
    assert rows[spans.RL_GRPO_REWARD_CALCULATION]["status"] == "instrumented"
    assert rows[spans.RL_GRPO_REWARD_CALCULATION]["sites"][0]["evidence"] == "literal"
    # the attribute key is not a span; the name with no registered twin is only listed
    listed = {item["name"]: item["kind"] for item in result["not_in_registry"]}
    assert listed == {"rl.grpo.step": "unregistered", "rl.grpo.generation": "unregistered"}


def test_templates_count_only_for_the_names_they_can_produce(audit, tmp_path) -> None:
    (tmp_path / "telemetry_names.py").write_text(
        "def evaluate_span(managed_span, group, algorithm):\n"
        '    return managed_span(group, f"rl.{algorithm}.evaluate")\n'
        "\n\n"
        "def idle_span(managed_span, group, category):\n"
        "    return managed_span(group, f\"rl.{category.replace('/', '.')}\")\n"
        "\n\n"
        "def op_span(managed_span, group, op):\n"
        '    return managed_span(group, "rl.data_plane.%s" % op)\n'
    )
    rows = _rows(audit.audit(tmp_path, "rl-grpo", []))
    assert rows[spans.RL_GRPO_EVALUATE]["sites"][0]["evidence"] == "template rl.{…}.evaluate"
    assert rows[spans.RL_DATA_PLANE_PUT]["sites"][0]["evidence"] == "template rl.data_plane.{…}"
    # `rl.{…}` fixes nothing but the namespace: evidence for no row, and the row says where
    idle = rows[spans.RL_IDLE_REFIT_BUBBLE]
    assert idle["status"] == "missing"
    assert "the template `rl.{…}` at telemetry_names.py:6 can produce any name" in idle["note"]
    assert rows[spans.RL_SC_STEP]["status"] == "missing" and rows[spans.RL_SC_STEP]["sites"] == []


def test_overrides_show_their_reason_in_the_row(audit, capsys) -> None:
    target = str(EXAMPLE / "before")
    code = audit.main(
        [
            target,
            "--profile=rl-grpo",
            "--not-applicable=rl.weight_sync=one process holds the weights",
            "--instrumented=rl.idle.refit_bubble=built in idle.py:10",
            "--missing=rl.startup=the template cannot produce it",
            "--format=json",
        ]
    )
    assert code == 0
    rows = _rows(json.loads(capsys.readouterr().out))
    assert rows[spans.RL_WEIGHT_SYNC]["status"] == "not applicable"
    assert rows[spans.RL_WEIGHT_SYNC]["note"] == "one process holds the weights"
    assert rows[spans.RL_IDLE_REFIT_BUBBLE]["status"] == "instrumented"
    assert rows[spans.RL_STARTUP]["note"] == "the template cannot produce it"
    assert audit.main([target, "--profile=rl-grpo", "--missing=nonsense"]) == 2


def test_a_second_importer_of_lens_is_named(audit, tmp_path) -> None:
    (tmp_path / "telemetry.py").write_text("from nemo.lens import managed_span\n")
    (tmp_path / "train.py").write_text("from opentelemetry import trace\nimport telemetry\n")
    result = audit.audit(tmp_path, "pretraining", [tmp_path / "telemetry.py"])
    assert result["telemetry_importers"] == ["train.py"]
    assert "telemetry importers outside the helper modules: train.py" in audit.render(result)


def test_launch_spans_are_found_in_the_launch_scripts(audit) -> None:
    result = audit.audit(_REPO / "examples" / "slurm-launch", "pretraining", [])
    rows = _rows(result)
    assert rows[spans.NV_DL_LAUNCH]["status"] == "instrumented"
    assert rows[spans.NV_DL_LAUNCH]["sites"][0]["file"].endswith(".sbatch")


# ---------------------------------------------------------------------------
# validate_spans.py
# ---------------------------------------------------------------------------


class _Log:
    """Builds console-exporter span objects."""

    def __init__(self) -> None:
        self.spans: list[dict] = []

    def add(self, name, parent=None, resource="controller", events=(), **attrs) -> dict:
        span = {
            "name": name,
            "context": {"trace_id": "0x1", "span_id": f"0x{len(self.spans) + 1:x}"},
            "parent_id": parent["context"]["span_id"] if parent else None,
            "attributes": attrs,
            "events": list(events),
            "resource": {"attributes": {"service.instance.id": resource}},
        }
        self.spans.append(span)
        return span

    def step(self, iteration: int = 1) -> dict:
        job = self.add(spans.RL_SC_JOB, **{"rl.algorithm": "grpo"})
        step = self.add(
            spans.RL_SC_STEP, job, **{"rl.iteration": iteration, "rl.weight_version": 0}
        )
        self.add(
            spans.RL_SC_POLICY_TRAINING,
            step,
            **{"rl.iteration": iteration, BUCKET: "productive"},
        )
        return step


def _results(validate, log: _Log, profile="rl-grpo", namespace="demo") -> dict[str, list[str]]:
    result = validate.validate(log.spans, profile, namespace)
    return {c["check"]: c["lines"] for c in result["checks"] if c["result"] == "DIFF"}


def test_a_conformant_run_has_no_difference(validate) -> None:
    log = _Log()
    log.step()
    log.add("nv.demo.env_setup")
    assert _results(validate, log) == {}


def test_validate_reports_each_kind_of_difference(validate) -> None:
    log = _Log()
    step = log.step()
    log.add("rl.grpo.generation", step)
    assert list(_results(validate, log)) == ["names"]

    log = _Log()
    step = log.step()
    log.add(spans.RL_SC_ADVANTAGE_CALCULATION, step, **{BUCKET: "overhead"})
    assert _results(validate, log) == {
        "required-attributes": ["rl.sc.advantage_calculation: 1 of 1 lack required `rl.iteration`"]
    }

    log = _Log()
    step = log.step()
    log.add(spans.RL_SC_ADVANTAGE_CALCULATION, step, **{"rl.iteration": 1, BUCKET: "productive"})
    (line,) = _results(validate, log)["bucket"]
    assert "carries rl.bucket='productive', registry says 'overhead'" in line

    log = _Log()
    log.spans.clear()
    job = log.add(spans.RL_SC_JOB, **{"rl.algorithm": "grpo", BUCKET: "overhead"})
    assert "registry gives it no bucket" in _results(validate, log)["bucket"][0]
    assert job["attributes"][BUCKET] == "overhead"

    log = _Log()
    step = log.step()
    outer = log.spans[-1]
    log.add(spans.RL_SC_POLICY_OPTIMIZER_STEP, outer, **{"rl.iteration": 1, BUCKET: "productive"})
    (line,) = _results(validate, log)["bucket-nesting"]
    assert "sit inside bucketed `rl.sc.policy_training` in the same process" in line

    log = _Log()
    log.step()
    log.add(spans.RL_SC_TRAINING_PREP, None, **{"rl.iteration": 1, BUCKET: "overhead"})
    assert _results(validate, log) == {
        "parents": ["rl.sc.training_prep: 1 of 1 have no `rl.sc.step` ancestor"]
    }


def test_a_worker_leaf_under_a_controller_leaf_is_another_process(validate) -> None:
    log = _Log()
    log.step()
    controller_leaf = log.spans[-1]
    log.add(spans.RL_DATA_PLANE_GET, controller_leaf, resource="worker-3", **{BUCKET: "overhead"})
    assert _results(validate, log) == {}


def test_validation_reclassification_is_expected_not_reported(validate) -> None:
    log = _Log()
    log.step()
    evaluate = log.add(spans.RL_GRPO_EVALUATE, None, **{"rl.iteration": 1})
    log.add(spans.RL_GRPO_REWARD_CALCULATION, evaluate, **{"rl.iteration": 1, BUCKET: "overhead"})
    assert _results(validate, log) == {}
    log.spans[-1]["attributes"][BUCKET] = "productive"
    assert list(_results(validate, log)) == ["bucket"]


def test_events_are_checked_like_spans(validate) -> None:
    log = _Log()
    block = log.add(spans.NV_DL_TRAINING_ITER_BLOCK, **{"nv.dl.training.step": 1})
    log.add(
        spans.NV_DL_TRAINING_ITERATION,
        block,
        events=[{"name": events.NV_DL_TRAINING_NUMERICS, "attributes": {}}],
        **{
            "nv.dl.training.step": 1,
            "nv.dl.training.iteration.is_first": True,
            "nv.dl.training.iteration.skipped": False,
        },
    )
    assert _results(validate, log, profile="pretraining") == {
        "required-attributes": [
            "nv.dl.training.numerics: 1 of 1 lack required `nv.dl.training.step`"
        ]
    }


def test_log_reader_skips_what_is_not_a_span(validate, tmp_path, capsys) -> None:
    log = _Log()
    log.step()
    text = "step 1: loss 0.5 {not json}\n"
    text += "\n".join(json.dumps(span, indent=4) for span in log.spans)
    text += '\n{"resource_metrics": []}\ndone\n'
    assert [s["name"] for s in validate.read_spans(text)] == [s["name"] for s in log.spans]
    path = tmp_path / "run.log"
    path.write_text(text)
    assert validate.main(["--profile", "rl-grpo", "--log", str(path)]) == 0
    out = capsys.readouterr().out
    assert out.count("PASS ") == 5 and "INFO not emitted in this run" in out
    path.write_text("no spans here\n")
    assert validate.main(["--profile", "rl-grpo", "--log", str(path)]) == 3


# ---------------------------------------------------------------------------
# describe_span.py and the eval fixtures
# ---------------------------------------------------------------------------


def test_describe_prints_the_registry_text_and_the_profile_row(capsys) -> None:
    describe = _script("describe_span")
    assert describe.main([spans.RL_SC_POLICY_TRAINING, "--profile", "rl-grpo"]) == 0
    out = capsys.readouterr().out
    assert CATALOG["spans"][spans.RL_SC_POLICY_TRAINING]["brief"] in out
    assert "bucket     productive" in out and "parent     rl.sc.step" in out
    assert describe.main(["rl.sc.nonsense"]) == 2


def test_eval_cases_are_complete_and_their_fixtures_are_what_they_claim(extend) -> None:
    cases = sorted(p for p in (SKILL / "evals").iterdir() if p.is_dir())
    assert len(cases) >= 3 and (SKILL / "evals" / "dont-act").is_dir()
    for case in cases:
        assert (case / "case.yaml").is_file() and (case / "prompt.md").is_file()
        assert list((case / "graders").glob("*.md")), case.name
    render = load_module("lens_skill_semconv_render3", STAGE_ONE / "scripts" / "render_shim.py")
    files = SKILL / "evals"
    assert (files / "rl-grpo-instrument/files/toyrl/telemetry.py").read_text() == render.render(
        "toyrl", "TOYRL_OTEL"
    )
    assert (files / "needs-code-change/files/mini/telemetry.py").read_text() == render.render(
        "mini", "MINI_OTEL"
    )
    for name in ("train.py", "telemetry.py"):
        fixture = files / "pretraining-audit-only" / "files" / "mytrainer" / name
        assert fixture.read_text() == (STAGE_ONE_EXAMPLE / "after" / name).read_text()


def test_eval_fixtures_audit_as_their_cases_describe(audit) -> None:
    files = SKILL / "evals"
    toyrl = files / "rl-grpo-instrument" / "files" / "toyrl"
    result = audit.audit(toyrl, "rl-grpo", [toyrl / "telemetry.py"])
    assert result["summary"] == {"missing": 27, "no registered name": 1}
    mini = files / "needs-code-change" / "files" / "mini"
    rows = _rows(audit.audit(mini, "pretraining", [mini / "telemetry.py"]))
    done = {name for name, row in rows.items() if row["status"] == "instrumented"}
    assert done == {
        spans.NV_DL_TRAINING_STARTUP,
        spans.NV_DL_TRAINING_STARTUP_MODEL_INIT,
        spans.NV_DL_TRAINING_ITER_BLOCK,
        spans.NV_DL_TRAINING_ITERATION,
    }
    for name in (
        spans.NV_DL_TRAINING_ITERATION_FORWARD_BACKWARD,
        spans.NV_DL_TRAINING_ITERATION_OPTIMIZER_STEP,
    ):
        assert "is defined and never called" in rows[name]["note"]
