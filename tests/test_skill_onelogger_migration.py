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

"""The ``lens-migrate-onelogger`` skill stays in step with the semconv registry.

The skill ships a OneLogger-callback-to-span map, a shim template and two scripts.
These tests fail when the map names a constant the registry does not define, when the
shim emits a name or attribute the model does not allow, or when the scripts stop
telling the migrated example from the unmigrated one. None of them needs torch.
"""

from __future__ import annotations

import ast
import atexit
import importlib.util
import json
import shutil
import signal
import sys
from pathlib import Path

import pytest
import yaml

import nemo.lens.semconv.attributes as attributes
from nemo.lens.semconv import spans
from tests.conftest import InMemorySpanExporter

_REPO = Path(__file__).resolve().parents[1]
SKILL = _REPO / "skills" / "lens-migrate-onelogger"
EXAMPLE = _REPO / "examples" / "onelogger-migration"
_MODEL_DIR = Path(attributes.__file__).parent / "model"

SPAN_MAP = json.loads((SKILL / "references" / "onelogger_span_map.json").read_text())


def load_module(name: str, path: Path):
    """Import ``path`` as a fresh module called ``name``."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def span_records() -> dict[str, dict[str, frozenset[str]]]:
    """Span name -> the attribute keys its model record allows and requires."""
    out = {}
    for path in sorted(_MODEL_DIR.glob("*.yaml")):
        for group in yaml.safe_load(path.read_text()).get("groups", []):
            if group.get("type") != "span":
                continue
            refs = [a for a in group.get("attributes", []) if "ref" in a]
            out[group["id"].removeprefix("span.")] = {
                "allowed": frozenset(a["ref"] for a in refs),
                "required": frozenset(
                    a["ref"] for a in refs if a.get("requirement_level") == "required"
                ),
            }
    return out


def assert_conformant(finished) -> None:
    """Every span is registered, carries only its record's attributes, and all required ones."""
    records = span_records()
    for span in finished:
        assert span.name in spans.ALL_SPANS, span.name
        record = records[span.name]
        extra = set(span.attributes) - record["allowed"]
        assert not extra, f"{span.name} carries unregistered {sorted(extra)}"
        missing = record["required"] - set(span.attributes)
        assert not missing, f"{span.name} lacks required {sorted(missing)}"


@pytest.fixture
def load_shim():
    """Load a shim file as a fresh module; undo its exit hooks afterwards."""
    loaded = []
    sigterm = signal.getsignal(signal.SIGTERM)

    def _load(path: Path = EXAMPLE / "after" / "telemetry.py"):
        module = load_module(f"lens_skill_shim_{len(loaded)}", path)
        loaded.append(module)
        return module

    yield _load
    for module in loaded:
        module.shutdown()
        atexit.unregister(module.shutdown)
        sys.modules.pop(module.__name__, None)
    signal.signal(signal.SIGTERM, sigterm)


@pytest.fixture(scope="module")
def find_calls():
    return load_module(
        "lens_skill_find_onelogger_calls", SKILL / "scripts" / "find_onelogger_calls.py"
    )


@pytest.fixture(scope="module")
def check_migration():
    return load_module("lens_skill_check_migration", SKILL / "scripts" / "check_migration.py")


@pytest.fixture(scope="module")
def render_shim():
    return load_module("lens_skill_render_shim", SKILL / "scripts" / "render_shim.py")


def _template_functions() -> set[str]:
    tree = ast.parse((SKILL / "assets" / "telemetry_shim.py").read_text())
    return {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}


# -- the map -----------------------------------------------------------------------


def test_every_constant_the_map_names_is_in_the_registry():
    for timer in SPAN_MAP["timers"]:
        records = [timer, timer.get("override_when_present", {})]
        for record in records:
            for constant in [
                *record.get("spans", []),
                *record.get("child_spans", []),
                *([record["parent_span"]] if "parent_span" in record else []),
            ]:
                assert getattr(spans, constant) in spans.ALL_SPANS, constant
            for constant in record.get("attributes", []):
                assert hasattr(attributes, constant), constant
    for constant in SPAN_MAP["config"]["resource_attributes"].values():
        assert hasattr(attributes, constant), constant


def test_a_timer_has_a_span_exactly_when_it_is_not_a_gap():
    for timer in SPAN_MAP["timers"]:
        assert timer["match"] in SPAN_MAP["match_levels"], timer["timer"]
        if timer["match"] in ("gap", "derived"):
            assert not timer["spans"], timer["timer"]
        else:
            assert timer["spans"] and timer["helpers"], timer["timer"]


def test_every_helper_the_map_names_is_in_the_shim_template():
    functions = _template_functions()
    for timer in SPAN_MAP["timers"]:
        for record in (timer, timer.get("override_when_present", {})):
            for helper in [*record.get("helpers", []), *record.get("optional_helpers", [])]:
                assert helper in functions, f"{timer['timer']}: {helper}"


def test_the_shim_maps_the_same_config_keys_as_the_map(load_shim):
    shim = load_shim()
    in_map = dict(SPAN_MAP["config"]["resource_attributes"])
    # world_size goes through setup(world_size=...) with the rank, not through the config.
    assert in_map.pop("world_size") == "NV_DL_WORLD_SIZE"
    assert in_map == shim._CONFIG_RESOURCE_KEYS


# -- the scripts --------------------------------------------------------------------


def test_the_example_shim_is_the_rendered_template(render_shim):
    rendered = render_shim.render("example", "EXAMPLE_OTEL")
    assert rendered == (EXAMPLE / "after" / "telemetry.py").read_text()
    assert "__NAMESPACE__" not in rendered and "__ENV_PREFIX__" not in rendered
    assert 'SERVICE_NAME = "nv.dl.training"' in rendered
    assert 'SERVICE_NAME = "my-trainer"' in render_shim.render(
        "example", "EXAMPLE_OTEL", "my-trainer"
    )
    with pytest.raises(ValueError):
        render_shim.render("Not-A-Namespace", "EXAMPLE_OTEL")
    with pytest.raises(ValueError):
        render_shim.render("example", "EXAMPLE_OTEL", "not a name")


def test_inventory_lists_every_timer_of_the_before_example(find_calls):
    inventory = find_calls.scan(EXAMPLE / "before", find_calls.load_map())
    by_timer = {row["timer"]: row for row in inventory["rows"]}
    expected = {t["timer"] for t in SPAN_MAP["timers"]} - {"train_step"}
    assert set(by_timer) == expected
    assert inventory["variant"] == "standard"
    assert inventory["unpaired"] == []
    assert inventory["lens_importers"] == []
    assert by_timer["save_checkpoint_success"]["pairing"] == "point"
    assert all(
        row["pairing"] == "same-scope"
        for timer, row in by_timer.items()
        if timer != "save_checkpoint_success"
    )
    assert inventory["match_counts"] == {"exact": 7, "partial": 2, "gap": 2, "derived": 1}
    assert inventory["config"][0]["resource_attributes"]["micro_batch_size"] == (
        "NV_DL_TRAINING_CONFIG_MICRO_BATCH_SIZE"
    )
    assert "enable_for_current_rank" in inventory["config"][0]["not_carried"]
    assert "timers found: 12" in find_calls.render(inventory)


def test_inventory_reads_the_cosmos_variant_and_split_pairs(find_calls, tmp_path):
    (tmp_path / "trainer.py").write_text(
        "class Trainer:\n"
        "    def step_start(self):\n"
        "        self.one_logger.on_train_step_start()\n"
        "    def step_end(self):\n"
        "        self.one_logger.on_train_step_end()\n"
        "    def training_step(self):\n"
        "        self.one_logger.on_train_batch_start()\n"
        "        self.one_logger.on_train_batch_end()\n"
        "        self.one_logger.on_validation_start()\n"
    )
    (tmp_path / "lightning_module.py").write_text(
        "class Module:\n    def hook(self):\n        super().on_train_batch_start()\n"
    )
    inventory = find_calls.scan(tmp_path, find_calls.load_map())
    by_timer = {row["timer"]: row for row in inventory["rows"]}
    assert inventory["variant"] == "cosmos"
    assert by_timer["train_step"]["pairing"] == "split"
    assert by_timer["train_step"]["spans"] == ["NV_DL_TRAINING_ITERATION"]
    assert by_timer["train_iterations"]["spans"] == ["NV_DL_TRAINING_ITERATION_FORWARD_BACKWARD"]
    assert by_timer["train_iterations"]["start"] == "trainer.py:7"
    assert inventory["unpaired"] == ["on_validation_start at trainer.py:9 has no on_validation_end"]
    # A file that never mentions OneLogger is not scanned for callbacks by default.
    everything = find_calls.scan(tmp_path, find_calls.load_map(), all_receivers=True)
    assert len(everything["rows"]) == len(inventory["rows"]) + 1


def test_check_passes_on_the_after_example_and_fails_on_the_before(check_migration):
    after = check_migration.check(
        EXAMPLE / "after", EXAMPLE / "after" / "telemetry.py", EXAMPLE / "before"
    )
    assert [r["name"] for r in after] == [
        "shim-only-importer",
        "no-literal-names",
        "hooks",
        "onelogger-kept",
    ]
    assert all(r["ok"] for r in after), [r for r in after if not r["ok"]]

    before = {
        r["name"]: r
        for r in check_migration.check(EXAMPLE / "before", EXAMPLE / "before" / "telemetry.py")
    }
    assert not before["shim-only-importer"]["ok"]
    assert not before["hooks"]["ok"]
    assert len(before["hooks"]["details"]) == 10


def test_check_catches_a_literal_name_a_second_importer_and_a_dropped_call(
    check_migration, tmp_path
):
    tree = tmp_path / "after"
    shutil.copytree(EXAMPLE / "after", tree)
    # The second line is the shim's own service name; outside the shim it is a literal.
    (tree / "extra.py").write_text(
        "from opentelemetry import trace\n"
        'NAME = "nv.dl.training.iteration"\n'
        'SERVICE_NAME = "nv.dl.training"\n'
    )
    train = tree / "train.py"
    train.write_text(
        train.read_text().replace("            one_logger_callbacks.on_model_init_end()\n", "")
    )
    results = {
        r["name"]: r for r in check_migration.check(tree, tree / "telemetry.py", EXAMPLE / "before")
    }
    assert results["shim-only-importer"]["details"] == ["extra.py: imports opentelemetry"]
    assert results["no-literal-names"]["details"] == [
        'extra.py:2: literal "nv.dl.training.iteration"',
        'extra.py:3: literal "nv.dl.training"',
    ]
    assert results["onelogger-kept"]["details"] == [
        "on_model_init_end: 1 call(s) in the baseline, 0 now"
    ]
    assert check_migration.main([str(tree), "--shim", str(tree / "telemetry.py")]) == 1


def _two_file_trainer(root: Path) -> None:
    """A trainer whose loop receives the OneLogger object and never names OneLogger."""
    root.mkdir()
    (root / "main.py").write_text(
        "from one_logger_utils.core import OneLoggerUtils\n"
        "from loop import run\n"
        "def main():\n"
        "    cb = OneLoggerUtils({})\n"
        "    cb.on_app_start()\n"
        "    run(cb)\n"
        "    cb.on_app_end()\n"
    )
    (root / "loop.py").write_text(
        "def run(callbacks):\n"
        "    for step in range(3):\n"
        "        callbacks.on_train_batch_start()\n"
        "        callbacks.on_train_batch_end()\n"
    )
    (root / "module.py").write_text(
        "class Module:\n    def hook(self):\n        super().on_train_batch_start()\n"
    )


def test_inventory_names_a_file_whose_callbacks_it_did_not_scan(find_calls, tmp_path):
    _two_file_trainer(tmp_path / "pkg")
    inventory = find_calls.scan(tmp_path / "pkg", find_calls.load_map())
    assert [row["timer"] for row in inventory["rows"]] == ["app_run"]
    # The loop is reported; the Lightning-style super() call is not.
    assert inventory["unscanned"] == [
        {
            "file": "loop.py",
            "calls": 2,
            "callbacks": ["on_train_batch_end", "on_train_batch_start"],
            "first_line": 3,
        }
    ]
    text = find_calls.render(inventory)
    assert "UNSCANNED FILES\nloop.py:3  2 call(s) to" in text
    assert text.endswith("unscanned files: 1")

    everything = find_calls.scan(tmp_path / "pkg", find_calls.load_map(), all_receivers=True)
    assert everything["unscanned"] == []
    assert "train_iterations" in {row["timer"] for row in everything["rows"]}
    assert "UNSCANNED FILES" not in find_calls.render(everything)


def test_check_fails_while_a_file_with_callback_calls_is_unchecked(
    check_migration, render_shim, tmp_path
):
    before, after = tmp_path / "before", tmp_path / "after"
    _two_file_trainer(before)
    shutil.copytree(before, after)
    shim = after / "telemetry.py"
    shim.write_text(render_shim.render("pkg", "PKG_OTEL"))
    # Only main.py is migrated; the loop is untouched.
    (after / "main.py").write_text(
        "from one_logger_utils.core import OneLoggerUtils\n"
        "from loop import run\n"
        "import telemetry\n"
        "def main():\n"
        "    cb = OneLoggerUtils({})\n"
        "    cb.on_app_start()\n"
        "    telemetry.setup()\n"
        "    try:\n"
        "        run(cb)\n"
        "        cb.on_app_end()\n"
        "    finally:\n"
        "        telemetry.shutdown()\n"
    )

    def hooks(**kwargs):
        results = check_migration.check(after, shim, before, **kwargs)
        return next(r for r in results if r["name"] == "hooks")

    default = hooks()
    assert not default["ok"]
    assert len(default["details"]) == 1
    assert default["details"][0].startswith("loop.py:3: 2 call(s) to on_train_batch_end")
    assert "--not-onelogger loop.py" in default["details"][0]

    # Told the object is OneLogger's, the check reads the loop and finds it unmigrated.
    everything = hooks(all_receivers=True)
    assert not everything["ok"]
    assert any("loop.py:3: on_train_batch_start is not inside" in d for d in everything["details"])

    # Told the calls are not OneLogger's, the file is left out and the rest passes.
    assert hooks(not_onelogger=["loop.py"])["ok"]
    argv = [str(after), "--shim", str(shim), "--baseline", str(before)]
    assert check_migration.main(argv) == 1
    assert check_migration.main([*argv, "--not-onelogger", "loop.py"]) == 0


# -- the shim -----------------------------------------------------------------------


def _exercise(shim) -> None:
    """Call every helper the way a migrated training loop does: two passes, one save."""
    with shim.startup_span():
        with shim.model_init_span():
            pass
        with shim.checkpoint_load_span(source_path=Path("ckpt"), resume_iteration=0):
            pass
        with shim.dataloader_init_span():
            pass
    for step in (1, 2):
        with shim.loop_pass_span(step):
            with shim.iteration_span(step, is_first=step == 1) as iteration:
                with shim.forward_backward_span():
                    pass
                with shim.optimizer_step_span():
                    pass
                shim.record_objective(iteration, step, "loss", 0.5)
            if step == 2:
                with shim.checkpoint_save_span(step):
                    shim.note_checkpoint_durable(step)
            shim.checkpoint_finalize(step)
    with shim.evaluate_span(2):
        for _ in range(3):
            with shim.evaluate_step_span():
                pass


def test_the_shim_is_a_noop_without_lens(load_shim, monkeypatch):
    # Undone inside the test: the autouse fixtures import nemo.lens again on teardown.
    with monkeypatch.context() as patch:
        for name in [m for m in sys.modules if m == "nemo.lens" or m.startswith("nemo.lens.")]:
            patch.delitem(sys.modules, name)
        patch.setitem(sys.modules, "nemo.lens", None)
        shim = load_shim()
    assert shim._AVAILABLE is False
    assert shim.setup(rank=0, world_size=1, enabled=True) is None
    assert shim.config_resource_attributes({"micro_batch_size": 4}) == {}
    assert not shim.is_enabled(shim.TRAIN)
    with shim.iteration_span(1) as span:
        assert span is None
    assert shim.begin(shim.iteration_span, 1) is None
    shim.end(shim.iteration_span)
    _exercise(shim)
    shim.shutdown()


def test_the_shim_emits_only_what_the_registry_defines(load_shim, monkeypatch):
    monkeypatch.setenv("EXAMPLE_OTEL_SPAN_GROUPS", "per_step")
    shim = load_shim()
    exporter = InMemorySpanExporter()
    shim.setup(
        rank=3,
        world_size=8,
        enabled=True,
        resource_attributes=shim.config_resource_attributes(
            {"micro_batch_size": 4, "app_tag": "x", "seq_length": None}
        ),
        span_exporter=exporter,
    )
    _exercise(shim)
    shim.shutdown()
    finished = exporter.get_finished_spans()

    assert_conformant(finished)
    assert {s.name for s in finished} == set(spans.ALL_SPANS) & {
        s for s in spans.ALL_SPANS if s.startswith("nv.dl.training.")
    } - {
        spans.NV_DL_TRAINING_STARTUP_ARG_PARSE,
        spans.NV_DL_TRAINING_STARTUP_IMPORTS,
        spans.NV_DL_TRAINING_STARTUP_IN_JOB_SETUP,
        spans.NV_DL_TRAINING_STARTUP_PYTHON,
        spans.NV_DL_TRAINING_CHECKPOINT_LOAD_IO_READ,
        spans.NV_DL_TRAINING_CHECKPOINT_SAVE_IO_WRITE,
        spans.NV_DL_TRAINING_CHECKPOINT_SAVE_STATE_DICT,
    }

    def named(name):
        return [s for s in finished if s.name == name]

    resource = finished[0].resource.attributes
    assert resource[attributes.NV_DL_RANK] == 3
    assert resource[attributes.NV_DL_WORLD_SIZE] == 8
    assert resource[attributes.NV_DL_TRAINING_CONFIG_MICRO_BATCH_SIZE] == 4

    passes = named(spans.NV_DL_TRAINING_ITER_BLOCK)
    assert [s.parent for s in passes] == [None, None]
    assert len({s.context.trace_id for s in passes}) == 2

    finalize = named(spans.NV_DL_TRAINING_CHECKPOINT_SAVE_FINALIZE)
    durable = attributes.NV_DL_TRAINING_CHECKPOINT_LAST_ITERATION_STEP
    assert [s.attributes.get(durable) for s in finalize] == [None, 2]

    (evaluate,) = named(spans.NV_DL_TRAINING_EVALUATE)
    assert evaluate.attributes[attributes.NV_DL_TRAINING_EVALUATE_ITERATION_COUNT] == 3
    assert [
        s.attributes[attributes.NV_DL_TRAINING_EVALUATE_ITERATION]
        for s in named(spans.NV_DL_TRAINING_EVALUATE_STEP)
    ] == [0, 1, 2]

    (objective,) = named(spans.NV_DL_TRAINING_ITERATION)[0].events
    assert objective.name == "nv.dl.training.objective"


def test_the_default_preset_leaves_per_iteration_spans_off(load_shim):
    shim = load_shim()
    exporter = InMemorySpanExporter()
    shim.setup(rank=0, world_size=1, enabled=True, span_exporter=exporter)
    _exercise(shim)
    shim.shutdown()
    names = {s.name for s in exporter.get_finished_spans()}
    assert spans.NV_DL_TRAINING_ITER_BLOCK in names
    assert spans.NV_DL_TRAINING_CHECKPOINT_SAVE in names
    assert spans.NV_DL_TRAINING_EVALUATE in names
    assert not names & {
        spans.NV_DL_TRAINING_ITERATION,
        spans.NV_DL_TRAINING_ITERATION_FORWARD_BACKWARD,
        spans.NV_DL_TRAINING_ITERATION_OPTIMIZER_STEP,
    }


def test_disabled_telemetry_emits_nothing(load_shim, monkeypatch):
    monkeypatch.setenv("EXAMPLE_OTEL_SPAN_GROUPS", "per_step")
    shim = load_shim()
    exporter = InMemorySpanExporter()
    shim.setup(rank=0, world_size=1, span_exporter=exporter)
    _exercise(shim)
    shim.shutdown()
    assert exporter.get_finished_spans() == []


def test_begin_and_end_span_a_pair_split_across_functions(load_shim, monkeypatch):
    monkeypatch.setenv("EXAMPLE_OTEL_SPAN_GROUPS", "per_step")
    shim = load_shim()
    exporter = InMemorySpanExporter()
    shim.setup(rank=0, world_size=1, enabled=True, span_exporter=exporter)

    def on_step_start(step):
        shim.begin(shim.iteration_span, step)

    def on_step_end():
        shim.end(shim.iteration_span)

    on_step_start(1)
    with shim.optimizer_step_span():
        pass
    on_step_end()
    on_step_start(2)  # never ended: the next begin closes it, as OneLogger resets a timer
    on_step_start(3)
    shim.end(shim.iteration_span, error=RuntimeError("boom"))
    on_step_end()  # nothing open: a no-op
    shim.shutdown()

    finished = exporter.get_finished_spans()
    assert_conformant(finished)
    iterations = [s for s in finished if s.name == spans.NV_DL_TRAINING_ITERATION]
    assert [s.attributes[attributes.NV_DL_TRAINING_STEP] for s in iterations] == [1, 2, 3]
    (child,) = [s for s in finished if s.name == spans.NV_DL_TRAINING_ITERATION_OPTIMIZER_STEP]
    assert child.parent.span_id == iterations[0].context.span_id
    assert [s.status.is_ok or s.status.status_code.name for s in iterations][2] == "ERROR"


def test_a_checkpoint_load_inside_startup_is_still_a_root_span(load_shim):
    shim = load_shim()
    exporter = InMemorySpanExporter()
    shim.setup(rank=0, world_size=1, enabled=True, span_exporter=exporter)
    with shim.startup_span():
        with shim.model_init_span():
            pass
        with shim.checkpoint_load_span(source_path=Path("ckpt")):
            pass
        with shim.dataloader_init_span():
            pass
    shim.shutdown()
    by_name = {s.name: s for s in exporter.get_finished_spans()}
    startup = by_name[spans.NV_DL_TRAINING_STARTUP]
    load = by_name[spans.NV_DL_TRAINING_CHECKPOINT_LOAD]

    assert load.parent is None
    assert load.context.trace_id != startup.context.trace_id
    # The spans opened after the load are children of startup again.
    for name in (spans.NV_DL_TRAINING_STARTUP_MODEL_INIT, spans.NV_DL_TRAINING_STARTUP_DATALOADER):
        assert by_name[name].parent.span_id == startup.context.span_id


@pytest.mark.parametrize(
    ("env", "argument", "expected"),
    [
        (None, None, "nv.dl.training"),  # the name the shim was rendered with
        ("from-env", None, "from-env"),
        ("from-env", "from-caller", "from-caller"),
    ],
)
def test_setup_exports_a_training_service_name_by_default(
    load_shim, monkeypatch, env, argument, expected
):
    monkeypatch.delenv("OTEL_SERVICE_NAME", raising=False)
    if env:
        monkeypatch.setenv("OTEL_SERVICE_NAME", env)
    shim = load_shim()
    assert shim.SERVICE_NAME == "nv.dl.training"
    exporter = InMemorySpanExporter()
    shim.setup(service_name=argument, rank=0, world_size=1, enabled=True, span_exporter=exporter)
    with shim.startup_span():
        pass
    shim.shutdown()
    (startup,) = exporter.get_finished_spans()
    assert startup.resource.attributes["service.name"] == expected


# -- the skill's eval fixtures --------------------------------------------------------


def test_the_happy_path_eval_migrates_the_before_example():
    """The eval's input is a copy of the example; a stale copy would test something else."""
    fixture = SKILL / "evals" / "happy-path" / "files" / "mytrainer" / "train.py"
    assert fixture.read_text() == (EXAMPLE / "before" / "train.py").read_text()


def test_the_dont_act_eval_has_nothing_to_migrate(find_calls):
    inventory = find_calls.scan(
        SKILL / "evals" / "dont-act" / "files" / "eval_service", find_calls.load_map()
    )
    assert inventory["call_sites"] == 0
    assert inventory["lens_importers"] == ["telemetry.py"]


# -- timers with no registered span ------------------------------------------------


def test_inventory_lists_timers_the_map_does_not_know(find_calls, tmp_path):
    (tmp_path / "train.py").write_text(
        "from one_logger_utils import OneLoggerUtils\n"
        "class TrainerLogger(OneLoggerUtils):\n"
        "    def on_env_setup_start(self):\n"
        "        self._on_start('env_setup')\n"  # the wrapper's own call: not a second site
        "def main(cfg):\n"
        "    callbacks = TrainerLogger(cfg)\n"
        "    callbacks.on_app_start()\n"
        "    callbacks.on_env_setup_start()\n"
        "    callbacks.on_env_setup_end()\n"
        "    callbacks._on_start('tokenizer_build')\n"
        "    callbacks._on_end('tokenizer_build')\n"
        "    callbacks.timer.start('warm_cache')\n"
        "    callbacks.log_metrics({'loss': 1.0})\n"  # a value, not a timer
        "    other.on_thing_start()\n"  # not a OneLogger object
        "    callbacks.on_app_end()\n"
    )
    inventory = find_calls.scan(tmp_path, find_calls.load_map())
    assert inventory["unmapped"] == [
        {"timer": "env_setup", "start": ["train.py:8"], "end": ["train.py:9"]},
        {"timer": "tokenizer_build", "start": ["train.py:10"], "end": ["train.py:11"]},
        {"timer": "warm_cache", "start": ["train.py:12"], "end": []},
    ]
    report = find_calls.render(inventory)
    assert "env_setup  start: train.py:8  end: train.py:9" in report
    assert "unmapped: 3;" in report

    before = find_calls.scan(EXAMPLE / "before", find_calls.load_map())
    assert before["unmapped"] == []
    assert "UNMAPPED TIMERS\nnone" in find_calls.render(before)


def test_the_unregistered_timer_eval_has_one_unmapped_timer(find_calls):
    inventory = find_calls.scan(
        SKILL / "evals" / "unregistered-timer" / "files" / "mytrainer", find_calls.load_map()
    )
    assert [entry["timer"] for entry in inventory["unmapped"]] == ["env_setup"]


def _private_span_helper(namespace: str) -> str:
    """The shim half of pattern 8 in hook-patterns.md, for ``namespace``."""
    text = (SKILL / "references" / "hook-patterns.md").read_text()
    section = text.split("## 8. A private span", 1)[1]
    code = section.split("```python\n", 1)[1].split("```", 1)[0]
    assert "nv.mytrainer.env_setup" in code
    return code.replace("nv.mytrainer.", f"nv.{namespace}.")


@pytest.fixture
def shim_with_private_span(tmp_path):
    """A copy of the example's ``after`` whose shim has the documented private helper."""
    tree = tmp_path / "after"
    shutil.copytree(EXAMPLE / "after", tree)
    shim = tree / "telemetry.py"
    shim.write_text(shim.read_text() + "\n\n" + _private_span_helper("example"))
    return tree


def test_check_allows_a_private_name_and_rejects_an_nv_dl_one(
    check_migration, shim_with_private_span
):
    tree = shim_with_private_span
    shim = tree / "telemetry.py"
    assert check_migration.main([str(tree), "--shim", str(shim)]) == 0

    shim.write_text(shim.read_text().replace("nv.example.env_setup", "nv.dl.training.env_setup"))
    results = {r["name"]: r for r in check_migration.check(tree, shim)}
    assert not results["no-literal-names"]["ok"]
    (detail,) = results["no-literal-names"]["details"]
    assert detail.endswith('literal "nv.dl.training.env_setup"')


@pytest.mark.parametrize(
    ("spec", "emitted"),
    [("default", False), ("per_step", False), ("default,example.detail", True)],
)
def test_a_private_span_is_emitted_only_when_its_group_is_on(
    load_shim, shim_with_private_span, monkeypatch, spec, emitted
):
    monkeypatch.setenv("EXAMPLE_OTEL_SPAN_GROUPS", spec)
    shim = load_shim(shim_with_private_span / "telemetry.py")
    exporter = InMemorySpanExporter()
    shim.setup(rank=0, world_size=1, enabled=True, span_exporter=exporter)
    with shim.env_setup_span():
        pass
    with shim.loop_pass_span(1), shim.iteration_span(1, is_first=True):
        pass
    shim.shutdown()

    names = [s.name for s in exporter.get_finished_spans()]
    assert ("nv.example.env_setup" in names) is emitted
    # Naming the detail group next to ``default`` does not switch the iteration spans on.
    assert (spans.NV_DL_TRAINING_ITERATION in names) is (spec == "per_step")
    assert spans.NV_DL_TRAINING_ITER_BLOCK in names
