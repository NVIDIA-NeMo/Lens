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

"""Shared fixtures for nemo-lens unit tests."""

import opentelemetry.metrics._internal as _metrics_mod
import opentelemetry.trace as _trace_mod
import pytest
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult
from opentelemetry.util._once import Once


class InMemorySpanExporter(SpanExporter):
    """Simple in-memory span exporter for tests."""

    def __init__(self):
        self._spans = []
        self._stopped = False

    def export(self, spans):
        if self._stopped:
            return SpanExportResult.FAILURE
        self._spans.extend(spans)
        return SpanExportResult.SUCCESS

    def get_finished_spans(self):
        return list(self._spans)

    def clear(self):
        self._spans.clear()

    def shutdown(self):
        self._stopped = True

    def force_flush(self, timeout_millis=0):
        return True


def _reset_otel_globals() -> None:
    """Reset the global OTel tracer/meter providers to an unset state."""
    _trace_mod._TRACER_PROVIDER = None
    _trace_mod._TRACER_PROVIDER_SET_ONCE = Once()
    _metrics_mod._METER_PROVIDER = None
    _metrics_mod._METER_PROVIDER_SET_ONCE = Once()

    # Reset the initialization guard
    import nemo.lens.handle as _handle_mod

    _handle_mod._INITIALIZED = False

    # The job-config capture is once per process for the same reason, and a test
    # that emits one would otherwise make every later test's capture a no-op.
    import nemo.lens.job_config as _job_config_mod

    _job_config_mod._EMITTED = False


@pytest.fixture(autouse=True)
def reset_otel_providers():
    """Reset global OTel providers before and after each test."""
    _reset_otel_globals()
    yield
    _reset_otel_globals()


def _reset_span_group_state() -> None:
    """Pin an empty enabled set, then empty the registry.

    Order matters. Pinning first drops the stored spec, so a registration inside
    the next test cannot reopen groups it did not ask for -- and so the clear()
    below re-resolves nothing, which keeps an "unresolved span groups" warning
    out of every single test teardown.
    """
    from nemo.lens.groups import SpanRegistry
    from nemo.lens.state import set_enabled_span_groups, set_pp_trace_carrier

    set_enabled_span_groups(frozenset())
    SpanRegistry.clear()
    set_pp_trace_carrier(None)


@pytest.fixture(autouse=True)
def reset_span_groups():
    """Reset registry + span group state before and after each test."""
    _reset_span_group_state()
    yield
    _reset_span_group_state()


@pytest.fixture
def demo_groups():
    """Register a small span-group set for tests that need live groups.

    Lens ships no groups of its own, so a test that wants one must register it.
    """
    from nemo.lens.groups import SpanRegistry

    SpanRegistry.register(
        "demo",
        groups={"job", "checkpoint", "step", "forward_backward"},
        presets={
            "default": {"job", "checkpoint"},
            "per_step": {"job", "checkpoint", "step", "forward_backward"},
        },
    )
    return SpanRegistry


@pytest.fixture(autouse=True)
def isolate_otel_resource_env(monkeypatch):
    """Detach the ambient ``OTEL_RESOURCE_ATTRIBUTES`` from every test.

    ``build_providers`` resolves identity from two channels -- the caller's
    ``resource_attributes`` and this variable, via ``OTELResourceDetector``. That
    makes an inherited value load-bearing: a runner exporting
    ``OTEL_RESOURCE_ATTRIBUTES=nv.dl.rank=7`` silently supplies a rank to tests
    written to assert the no-rank path, and one exporting a ``service.instance.id``
    suppresses the derivation outright. Either way six tests fail for reasons that
    have nothing to do with the code under test.

    OTel-instrumented CI runners set this routinely, so clear it rather than
    trusting the environment to be empty.
    """
    monkeypatch.delenv("OTEL_RESOURCE_ATTRIBUTES", raising=False)


@pytest.fixture(autouse=True)
def reset_metric_registry():
    """Snapshot the metric-group registry before each test, restore after.

    Groups are process-global once registered, so a test that registers one must
    not leak it into the next.
    """
    from nemo.lens.instruments.registry import (
        _REGISTRY,
        _REGISTRY_LOCK,
        _WARN_LOCK,
        _WARNED,
    )

    with _REGISTRY_LOCK:
        snapshot = dict(_REGISTRY)
    with _WARN_LOCK:
        _WARNED.clear()
    yield
    with _REGISTRY_LOCK:
        _REGISTRY.clear()
        _REGISTRY.update(snapshot)
    with _WARN_LOCK:
        _WARNED.clear()
