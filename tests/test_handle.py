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

"""Unit tests for TelemetryHandle and setup_telemetry."""

import pytest

from nemo.lens.config import NemoLensConfig
from nemo.lens.groups import SpanRegistry
from nemo.lens.handle import TelemetryHandle, ensure_run_id, setup_telemetry
from nemo.lens.state import is_span_group_enabled


class TestSetupTelemetryDisabled:
    def test_returns_handle(self):
        cfg = NemoLensConfig(enabled=False)
        handle = setup_telemetry(cfg)
        assert isinstance(handle, TelemetryHandle)

    def test_tracer_accessible(self):
        cfg = NemoLensConfig(enabled=False)
        handle = setup_telemetry(cfg)
        assert handle.tracer is not None

    def test_meter_accessible(self):
        cfg = NemoLensConfig(enabled=False)
        handle = setup_telemetry(cfg)
        assert handle.meter is not None

    def test_noop_span_creation(self):
        cfg = NemoLensConfig(enabled=False)
        handle = setup_telemetry(cfg)
        with handle.tracer.start_as_current_span("test") as span:
            assert span is not None

    def test_shutdown_completes(self):
        cfg = NemoLensConfig(enabled=False)
        handle = setup_telemetry(cfg)
        handle.shutdown(timeout_ms=100)

    def test_is_not_exporting(self):
        cfg = NemoLensConfig(enabled=False)
        handle = setup_telemetry(cfg)
        assert handle.is_exporting is False


class TestSetupTelemetryEnabled:
    def test_ensure_run_id_preserves_explicit_value(self):
        cfg = NemoLensConfig(run_id="explicit-run")

        assert ensure_run_id(cfg, {}) == "explicit-run"
        assert cfg.run_id == "explicit-run"

    def test_ensure_run_id_uses_slurm_job_id(self):
        cfg = NemoLensConfig()

        assert ensure_run_id(cfg, {"SLURM_JOB_ID": "12345"}) == "12345"
        assert cfg.run_id == "12345"

    def test_ensure_run_id_generates_local_value(self):
        cfg = NemoLensConfig()

        run_id = ensure_run_id(cfg, {})

        assert len(run_id) == 12
        assert cfg.run_id == run_id

    def test_enabled_is_exporting(self):
        cfg = NemoLensConfig(enabled=True, exporter="console")
        handle = setup_telemetry(cfg)
        assert handle.is_exporting is True

    def test_every_process_exports(self):
        """Lens no longer elects an exporting rank -- enabled means exporting.

        Restricting export to a subset of processes is the caller's decision now:
        it leaves ``enabled`` false on the ones that should stay quiet.
        """
        cfg = NemoLensConfig(enabled=True, exporter="console")
        for _ in range(4):
            handle = setup_telemetry(cfg, _allow_reinit=True)
            assert handle.is_exporting is True

    def test_rank_identity_travels_as_a_resource_attribute(self):
        """The replacement for the two removed positional parameters.

        Checking the built Resource catches a dropped parameter even when
        the handle still reports ``is_exporting``.
        """
        from opentelemetry import trace

        from nemo.lens.semconv import NV_DL_RANK, NV_DL_WORLD_SIZE

        cfg = NemoLensConfig(enabled=True, exporter="console", run_id="run1")
        handle = setup_telemetry(
            cfg,
            resource_attributes={NV_DL_RANK: 3, NV_DL_WORLD_SIZE: 8},
        )

        attrs = dict(trace.get_tracer_provider().resource.attributes)
        assert attrs[NV_DL_RANK] == 3
        assert attrs[NV_DL_WORLD_SIZE] == 8
        assert attrs["service.instance.id"] == "run1-rank3"
        assert handle.is_exporting is True

    def test_setup_telemetry_rejects_the_removed_positional_arguments(self):
        """A stale ``setup_telemetry(cfg, rank, world_size)`` must fail loudly.

        Before the parameters were made keyword-only these rebound onto
        ``resource_attributes`` and ``span_exporter``, producing a handle that
        claimed to be exporting, dropped every span, and exited zero.
        """
        cfg = NemoLensConfig(enabled=True, exporter="console")
        with pytest.raises(TypeError):
            setup_telemetry(cfg, 0, 8)


class TestSetupTelemetrySpanGroups:
    def test_disabled_clears_all_groups(self, demo_groups):
        cfg = NemoLensConfig(enabled=False, span_groups="all")
        setup_telemetry(cfg)
        for group in SpanRegistry.groups():
            assert not is_span_group_enabled(group)

    def test_enabled_registers_default_groups(self, demo_groups):
        cfg = NemoLensConfig(enabled=True, span_groups="default", exporter="console")
        setup_telemetry(cfg)
        assert is_span_group_enabled("job") is True
        assert is_span_group_enabled("checkpoint") is True
        assert is_span_group_enabled("step") is False

    def test_enabled_registers_per_step_groups(self, demo_groups):
        cfg = NemoLensConfig(enabled=True, span_groups="per_step", exporter="console")
        setup_telemetry(cfg)
        assert is_span_group_enabled("step") is True
        assert is_span_group_enabled("forward_backward") is True

    def test_a_library_registering_after_setup_warns_but_still_works(self, demo_groups, caplog):
        """Registering late is a consumer import-order bug, not a lens feature.

        It is loud rather than fatal: refusing it would drop spans silently, and
        raising would let a telemetry misconfiguration kill a training job.
        """
        cfg = NemoLensConfig(enabled=True, span_groups="per_step", exporter="console")
        setup_telemetry(cfg)
        assert is_span_group_enabled("extra") is False

        with caplog.at_level("WARNING"):
            SpanRegistry.register("late", {"extra"}, {"per_step": {"extra"}})

        assert is_span_group_enabled("extra") is True
        assert "registered after setup_telemetry()" in caplog.text

    def test_a_typo_in_the_spec_warns_but_still_starts(self, demo_groups, caplog):
        cfg = NemoLensConfig(enabled=True, span_groups="per_stpe", exporter="console")
        with caplog.at_level("WARNING"):
            handle = setup_telemetry(cfg)
        assert handle.is_exporting is True
        assert "no library registered in this process provides" in caplog.text

    def test_a_process_missing_the_job_wide_vocabulary_still_gets_telemetry(self, caplog):
        """A launcher agent or spawned worker inherits one NEMO_LENS_SPAN_GROUPS
        from the trainer but imports a different set of libraries. The spec names
        the trainer's groups, which are absent here -- that must not cost this
        process its own telemetry, nor leave it exporting with no handle.
        """
        from opentelemetry import trace

        SpanRegistry.register("sidecar", {"sidecar.ft"}, {"default": {"sidecar.ft"}})
        cfg = NemoLensConfig(enabled=True, span_groups="per_step", exporter="console")
        with caplog.at_level("WARNING"):
            handle = setup_telemetry(cfg)

        assert handle.is_exporting is True
        assert hasattr(trace.get_tracer_provider(), "force_flush"), (
            "the caller must be able to bound its own flush"
        )
        assert "per_step" in caplog.text
        handle.shutdown(timeout_ms=100)

    def test_no_registered_library_does_not_crash_startup(self):
        """The default spec must survive a process with nothing instrumented."""
        cfg = NemoLensConfig(enabled=True, span_groups="default", exporter="console")
        handle = setup_telemetry(cfg)
        assert handle.is_exporting is True

    def test_a_disabled_process_stays_disabled_after_a_late_registration(self):
        cfg = NemoLensConfig(enabled=False, span_groups="all")
        setup_telemetry(cfg)
        SpanRegistry.register("late", {"step"})
        assert is_span_group_enabled("step") is False


class TestHostProviders:
    def test_reuse_host_and_leave_it_running(self, demo_groups, caplog):
        from opentelemetry import metrics, propagate, trace
        from opentelemetry.sdk.metrics import MeterProvider
        from opentelemetry.sdk.metrics.export import InMemoryMetricReader
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

        from nemo.lens import span_attributes

        spans = InMemorySpanExporter()
        tracer_provider = TracerProvider()
        tracer_provider.add_span_processor(SimpleSpanProcessor(spans))
        trace.set_tracer_provider(tracer_provider)
        reader = InMemoryMetricReader()
        meter_provider = MeterProvider(metric_readers=[reader])
        metrics.set_meter_provider(meter_provider)
        propagator = propagate.get_global_textmap()
        cfg = NemoLensConfig(enabled=True, exporter="console", run_id="lens")
        handle = setup_telemetry(cfg, resource_attributes={"custom.attribute": "lens"})
        assert "Overriding" not in caplog.text
        assert propagate.get_global_textmap() is propagator
        assert handle.is_exporting
        assert is_span_group_enabled("job")
        with pytest.raises(RuntimeError, match="already been initialised"):
            setup_telemetry(cfg)

        with span_attributes({"test.key": "scoped"}), handle.tracer.start_as_current_span("lens"):
            pass
        (span,) = spans.get_finished_spans()
        assert span.attributes["test.key"] == "scoped"
        assert "nemo.run.id" not in span.resource.attributes
        handle.meter.create_counter("from_lens").add(1)
        (data,) = reader.get_metrics_data().resource_metrics
        assert "custom.attribute" not in data.resource.attributes
        assert data.scope_metrics[0].metrics[0].name == "from_lens"

        # Host instrumentation and live spans must outlast Lens.
        live = tracer_provider.get_tracer("host").start_span("host")
        handle.shutdown()
        assert live.is_recording()
        live.end()
        assert [s.name for s in spans.get_finished_spans()] == ["lens", "host"]
        meter_provider.get_meter("host").create_counter("after_shutdown").add(1)
        assert reader.get_metrics_data() is not None
        tracer_provider.shutdown()
        meter_provider.shutdown()

    def test_only_missing_signal_is_built(self, monkeypatch):
        from opentelemetry import metrics, trace
        from opentelemetry.sdk.metrics import MeterProvider

        host = MeterProvider()
        metrics.set_meter_provider(host)
        monkeypatch.setattr(host, "shutdown", lambda: pytest.fail("shut down host"))
        handle = setup_telemetry(NemoLensConfig(enabled=True, exporter="console"))
        assert metrics.get_meter_provider() is host
        assert handle.is_exporting
        calls = []
        monkeypatch.setattr(trace.get_tracer_provider(), "shutdown", lambda: calls.append("trace"))
        handle.shutdown()
        assert calls == ["trace"]

    def test_host_reader_without_traces(self):
        from opentelemetry import metrics, trace
        from opentelemetry.sdk.metrics import MeterProvider
        from opentelemetry.sdk.metrics.export import InMemoryMetricReader
        from opentelemetry.sdk.trace import TracerProvider

        trace.set_tracer_provider(TracerProvider())
        metrics.set_meter_provider(MeterProvider(metric_readers=[InMemoryMetricReader()]))
        cfg = NemoLensConfig(enabled=True, traces_enabled=False, attach="require")
        handle = setup_telemetry(cfg)
        assert handle.is_exporting
        assert not handle.tracer.start_span("disabled").is_recording()

    def test_host_tracer_with_only_lens_metrics(self, demo_groups, monkeypatch):
        from opentelemetry import propagate, trace
        from opentelemetry.sdk.metrics.export import InMemoryMetricReader
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
        from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

        from nemo.lens import managed_span

        exporter = InMemorySpanExporter()
        host = TracerProvider()
        host.add_span_processor(SimpleSpanProcessor(exporter))
        trace.set_tracer_provider(host)
        propagator = TraceContextTextMapPropagator()
        monkeypatch.setattr(propagate, "_HTTP_TEXT_FORMAT", propagator)
        cfg = NemoLensConfig(enabled=True, traces_enabled=False)
        handle = setup_telemetry(cfg, metric_reader=InMemoryMetricReader())
        assert propagate.get_global_textmap() is propagator
        SpanRegistry.register("late", {"late"}, {"default": {"late"}})
        for group in ("job", "late"):
            with managed_span(group, "disabled") as span:
                assert span is None
        assert not exporter.get_finished_spans()
        handle.shutdown()
        host.shutdown()

    def test_explicit_noops_are_not_sdk_providers(self, caplog):
        from opentelemetry import metrics, trace

        trace.set_tracer_provider(trace.NoOpTracerProvider())
        metrics.set_meter_provider(metrics.NoOpMeterProvider())
        with pytest.raises(RuntimeError, match="require"):
            setup_telemetry(NemoLensConfig(enabled=True, attach="require"))
        handle = setup_telemetry(NemoLensConfig(enabled=True))
        assert not handle.is_exporting
        assert "Overriding" not in caplog.text

    def test_empty_host_providers_do_not_export(self):
        from opentelemetry import metrics, trace
        from opentelemetry.sdk.metrics import MeterProvider
        from opentelemetry.sdk.trace import TracerProvider

        trace.set_tracer_provider(TracerProvider())
        metrics.set_meter_provider(MeterProvider())
        handle = setup_telemetry(NemoLensConfig(enabled=True, attach="require"))
        assert not handle.is_exporting

    def test_disabled_does_not_use_or_stop_host(self, caplog):
        from opentelemetry import metrics, trace
        from opentelemetry.sdk.metrics import MeterProvider
        from opentelemetry.sdk.metrics.export import InMemoryMetricReader
        from opentelemetry.sdk.trace import TracerProvider

        trace.set_tracer_provider(TracerProvider())
        reader = InMemoryMetricReader()
        metrics.set_meter_provider(MeterProvider(metric_readers=[reader]))
        handle = setup_telemetry(NemoLensConfig(enabled=False))
        assert "Overriding" not in caplog.text
        assert not handle.tracer.start_span("disabled").is_recording()
        handle.meter.create_counter("disabled").add(1)
        assert reader.get_metrics_data() is None
        handle.shutdown()
        metrics.get_meter("host").create_counter("active").add(1)
        assert reader.get_metrics_data() is not None

    @pytest.mark.parametrize("host", [False, True])
    def test_log_provider_ownership(self, host, caplog, monkeypatch):
        from opentelemetry import _logs
        from opentelemetry.sdk._logs import LoggerProvider
        from opentelemetry.sdk._logs.export import SimpleLogRecordProcessor

        from nemo.lens.providers import _build_log_exporter

        cfg = NemoLensConfig(
            enabled=True,
            traces_enabled=False,
            metrics_enabled=False,
            logs_enabled=True,
            exporter="console",
        )
        if host:
            provider = LoggerProvider()
            provider.add_log_record_processor(SimpleLogRecordProcessor(_build_log_exporter(cfg)))
            _logs.set_logger_provider(provider)
        handle = setup_telemetry(cfg)
        assert "Overriding" not in caplog.text
        assert handle.is_exporting
        calls = []
        monkeypatch.setattr(_logs.get_logger_provider(), "shutdown", lambda: calls.append("logs"))
        handle.shutdown()
        assert calls == ([] if host else ["logs"])

    def test_require_checks_before_installing_anything(self):
        from opentelemetry import trace

        cfg = NemoLensConfig(enabled=True, attach="require")
        original = trace.get_tracer_provider()
        with pytest.raises(RuntimeError, match="require"):
            setup_telemetry(cfg)
        assert trace.get_tracer_provider() is original

    def test_never_checks_all_signals_before_installing_anything(self):
        from opentelemetry import metrics, trace
        from opentelemetry.sdk.metrics import MeterProvider

        metrics.set_meter_provider(MeterProvider())
        original = trace.get_tracer_provider()
        with pytest.raises(RuntimeError, match="never"):
            setup_telemetry(NemoLensConfig(enabled=True, attach="never"))
        assert trace.get_tracer_provider() is original

    def test_invalid_attach(self):
        with pytest.raises(ValueError, match="attach"):
            setup_telemetry(NemoLensConfig(enabled=True, attach="typo"))


class TestDoubleInitGuard:
    def test_double_init_raises(self):
        cfg = NemoLensConfig(enabled=True, exporter="console")
        setup_telemetry(cfg)
        with pytest.raises(RuntimeError, match="already been initialised"):
            setup_telemetry(cfg)

    def test_double_init_disabled_is_allowed(self):
        cfg = NemoLensConfig(enabled=False)
        setup_telemetry(cfg)
        handle = setup_telemetry(cfg)
        assert handle.is_exporting is False

    def test_allow_reinit_flag(self):
        cfg = NemoLensConfig(enabled=True, exporter="console")
        setup_telemetry(cfg)
        handle = setup_telemetry(cfg, _allow_reinit=True)
        assert handle is not None


class TestTelemetryHandleShutdown:
    def test_shutdown_idempotent(self):
        cfg = NemoLensConfig(enabled=False)
        handle = setup_telemetry(cfg)
        handle.shutdown(timeout_ms=100)
        handle.shutdown(timeout_ms=100)

    def test_second_shutdown_does_not_touch_the_providers_again(self, monkeypatch):
        """Idempotence has to be observable, not just "does not raise".

        A second pass would force-flush and shut down providers that are already
        down -- and, with the open-span closer registered, would give a second
        sweep a chance to end spans started after the first shutdown.
        """
        from opentelemetry import metrics, trace

        calls = []

        def record(provider, label):
            for method in ("force_flush", "shutdown"):
                original = getattr(provider, method)

                def wrapped(*args, fn=original, name=method, **kwargs):
                    calls.append(f"{label}.{name}")
                    return fn(*args, **kwargs)

                monkeypatch.setattr(provider, method, wrapped)

        handle = setup_telemetry(NemoLensConfig(enabled=True, exporter="console"))
        record(trace.get_tracer_provider(), "tracer")
        record(metrics.get_meter_provider(), "meter")
        # Looking up globals again here could shut down someone else's provider.
        monkeypatch.setattr(trace, "get_tracer_provider", lambda: pytest.fail("global lookup"))
        monkeypatch.setattr(metrics, "get_meter_provider", lambda: pytest.fail("global lookup"))

        handle.shutdown(timeout_ms=100)
        assert calls == [
            "tracer.force_flush",
            "tracer.shutdown",
            "meter.force_flush",
            "meter.shutdown",
        ]

        calls.clear()
        handle.shutdown(timeout_ms=100)
        assert calls == []
