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

"""GC observer invariants without changing the application's GC policy."""

import gc
import logging
from unittest.mock import MagicMock

import pytest

from nemo.lens import NemoLensConfig, setup_telemetry
from nemo.lens import _gc_diagnostics as diagnostics
from nemo.lens._gc_diagnostics import _GCDiagnostics
from nemo.lens.semconv import NEMO_GC_GENERATION


@pytest.fixture
def probe(monkeypatch):
    meter = MagicMock()
    meter.create_counter.side_effect = lambda *args, **kwargs: MagicMock()
    observer = _GCDiagnostics(
        meter,
        NemoLensConfig(
            gc_buffer_size=2,
            gc_slow_collection_seconds=0.5,
            gc_stack_depth=2,
        ),
    )
    clock = {"wall": 0, "cpu": 0}
    monkeypatch.setattr(diagnostics.time, "perf_counter_ns", lambda: clock["wall"])
    monkeypatch.setattr(diagnostics.time, "thread_time_ns", lambda: clock["cpu"])
    return observer, meter, clock


def collect(observer, clock, *, generation=2, wall=1.0, cpu=0.2):
    observer._callback("start", {"generation": generation})
    clock["wall"] += int(wall * 1e9)
    clock["cpu"] += int(cpu * 1e9)
    observer._callback(
        "stop",
        {
            "generation": generation,
            "collected": 7,
            "uncollectable": 1,
        },
    )


def test_callback_only_buffers_observations(probe, caplog):
    observer, meter, clock = probe
    meter.reset_mock()
    with caplog.at_level(logging.WARNING):
        collect(observer, clock)
    assert not meter.mock_calls
    assert not caplog.records
    assert observer._totals[2] == [1, 1.0, 0.2, 7, 1]
    assert len(observer._pending) == 1
    assert len(observer._pending[0].stack) == 2
    assert all(isinstance(frame[0], str) for frame in observer._pending[0].stack)


def test_flush_exports_generation_deltas_and_samples(probe, caplog):
    observer, _, clock = probe
    collect(observer, clock, generation=1)
    with caplog.at_level(logging.WARNING):
        observer._flush()
    attributes = {NEMO_GC_GENERATION: 1}
    observer._counters[0].add.assert_any_call(1, attributes=attributes)
    observer._counters[1].add.assert_any_call(1.0, attributes=attributes)
    observer._counters[2].add.assert_any_call(0.2, attributes=attributes)
    observer._duration.record.assert_called_once_with(1.0, attributes=attributes)
    assert "Slow cyclic GC" in caplog.text
    before = observer._counters[0].add.call_count
    observer._flush()
    assert observer._counters[0].add.call_count == before
    assert not observer._pending


def test_overflow_drops_samples_not_totals(probe):
    observer, _, clock = probe
    for generation in range(3):
        collect(observer, clock, generation=generation)
    assert len(observer._pending) == 2
    observer._flush()
    observer._dropped_counter.add.assert_called_once_with(1)
    assert observer._counters[0].add.call_count == 3
    assert observer._duration.record.call_count == 2


def test_unmatched_stop_unknown_phase_and_generation_are_ignored(probe):
    observer, _, _ = probe
    observer._callback("stop", {"generation": 2})
    observer._callback("unknown", {"generation": 1})
    observer._callback("start", {"generation": 9})
    assert not observer._pending
    assert not observer._starts


def test_interleaved_collecting_threads_do_not_share_start(probe, monkeypatch):
    observer, _, clock = probe
    monkeypatch.setattr(diagnostics.threading, "get_ident", lambda: 1)
    observer._callback("start", {"generation": 2})
    clock["wall"] = 100
    monkeypatch.setattr(diagnostics.threading, "get_ident", lambda: 2)
    observer._callback("stop", {"generation": 2})
    assert len(observer._starts) == 1
    monkeypatch.setattr(diagnostics.threading, "get_ident", lambda: 1)
    observer._callback("stop", {"generation": 2, "collected": 0, "uncollectable": 0})
    assert len(observer._pending) == 1


def test_inherited_callback_does_not_touch_locks(probe, monkeypatch):
    observer, _, _ = probe
    monkeypatch.setattr(diagnostics.os, "getpid", lambda: observer._pid + 1)
    observer._lock = MagicMock()
    observer._callback("start", {"generation": 0})
    observer.close()
    assert not observer._lock.mock_calls


@pytest.mark.parametrize(
    "enabled,metrics,observe",
    [
        (False, True, True),
        (True, False, True),
        (True, True, False),
    ],
)
def test_disabled_paths_install_no_callback(monkeypatch, enabled, metrics, observe):
    factory = MagicMock()
    monkeypatch.setattr("nemo.lens.handle._GCDiagnostics", factory)
    handle = setup_telemetry(
        NemoLensConfig(
            enabled=enabled,
            metrics_enabled=metrics,
            gc_diagnostics_enabled=observe,
            exporter="console",
        )
    )
    factory.assert_not_called()
    handle.shutdown()


def test_lifecycle_is_idempotent_and_preserves_gc_policy(monkeypatch):
    callbacks = []
    monkeypatch.setattr(gc, "callbacks", callbacks)
    policy = (gc.isenabled(), gc.get_threshold(), gc.get_freeze_count())
    handle = setup_telemetry(
        NemoLensConfig(
            enabled=True,
            exporter="console",
            gc_diagnostics_enabled=True,
            gc_poll_interval_seconds=60,
        )
    )
    observer = handle._gc_diagnostics
    assert observer is not None
    assert observer._callback in callbacks
    assert observer._thread.is_alive()
    handle.shutdown()
    handle.shutdown()
    assert observer._callback not in callbacks
    assert not observer._thread.is_alive()
    assert (gc.isenabled(), gc.get_threshold(), gc.get_freeze_count()) == policy


@pytest.mark.parametrize(
    "kwargs",
    [
        {"gc_slow_collection_seconds": -1},
        {"gc_slow_collection_seconds": float("nan")},
        {"gc_poll_interval_seconds": 0},
        {"gc_poll_interval_seconds": float("inf")},
        {"gc_buffer_size": 0},
        {"gc_stack_depth": 65},
    ],
)
def test_invalid_bounds_rejected_before_setup(kwargs):
    with pytest.raises(ValueError):
        NemoLensConfig(**kwargs)


def test_prefixed_env_overrides_fallback(monkeypatch):
    monkeypatch.setenv("NEMO_LENS_GC_DIAGNOSTICS_ENABLED", "1")
    monkeypatch.setenv("NEMO_LENS_GC_STACK_DEPTH", "8")
    monkeypatch.setenv("APP_GC_STACK_DEPTH", "3")
    config = NemoLensConfig.from_env("APP", "NEMO_LENS")
    observer = _GCDiagnostics(MagicMock(), config)
    assert config.gc_diagnostics_enabled
    assert observer._depth == 3


def test_no_stack_capture_when_not_requested(probe):
    observer, _, clock = probe
    observer._depth = 0
    collect(observer, clock)
    assert observer._pending[0].stack == ()


def test_partial_export_failure_does_not_duplicate_counters(probe):
    observer, _, clock = probe
    collect(observer, clock)
    observer._counters[1].add.side_effect = RuntimeError("unavailable instrument")
    with pytest.raises(RuntimeError):
        observer._flush()
    observer._counters[1].add.side_effect = None
    observer._flush()
    observer._counters[0].add.assert_called_once()


def test_thread_start_failure_removes_own_callback(probe, monkeypatch):
    observer, _, _ = probe
    callbacks = [lambda *args: None]
    monkeypatch.setattr(gc, "callbacks", callbacks)
    monkeypatch.setattr(observer._thread, "start", MagicMock(side_effect=RuntimeError("no threads")))
    with pytest.raises(RuntimeError, match="no threads"):
        observer.start()
    assert len(callbacks) == 1


def test_real_sdk_receives_generation_totals():
    from opentelemetry.sdk.metrics.export import InMemoryMetricReader

    reader = InMemoryMetricReader()
    handle = setup_telemetry(
        NemoLensConfig(enabled=True, exporter="console"),
        metric_reader=reader,
    )
    observer = _GCDiagnostics(handle.meter, NemoLensConfig())
    observer._callback("start", {"generation": 2})
    observer._callback("stop", {"generation": 2, "collected": 7, "uncollectable": 0})
    observer._flush()
    metrics = {
        metric.name: metric
        for resource in reader.get_metrics_data().resource_metrics
        for scope in resource.scope_metrics
        for metric in scope.metrics
    }
    point = metrics["runtime.python.gc.collections"].data.data_points[0]
    assert point.value == 1
    assert point.attributes[NEMO_GC_GENERATION] == 2
    assert metrics["runtime.python.gc.duration"].data.data_points[0].count == 1
    handle.shutdown()
