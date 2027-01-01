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

"""Internal: build TracerProvider + MeterProvider + LoggerProvider.

Only imported on exporting ranks when telemetry is enabled. All heavy SDK
imports live here; ``opentelemetry-api`` (no-op) is the only dependency for
code paths that never reach this module.
"""

from __future__ import annotations

import hashlib
import logging
import os
import random
import threading
from typing import TYPE_CHECKING

from nemo.lens.helpers import _SPAN_ATTRIBUTES, safe_set_span_attributes
from nemo.lens.semconv import NEMO_SPAN_TRUNCATED, NV_DL_RANK, NV_DL_WORLD_SIZE

if TYPE_CHECKING:
    from nemo.lens.config import NemoLensConfig


class _ScopedSpanAttributes:
    """Apply the current attribute scope when a span starts."""

    def on_start(self, span, parent_context=None) -> None:
        attributes = _SPAN_ATTRIBUTES.get()
        if attributes:
            safe_set_span_attributes(
                span,
                {key: value for key, value in attributes.items() if key not in span.attributes},
            )

    def _on_ending(self, span) -> None:
        pass

    def on_end(self, span) -> None:
        pass

    def shutdown(self) -> None:
        pass

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return True


class _OpenSpanCloser:
    """Span processor that ends still-open spans on provider shutdown.

    ``BatchSpanProcessor`` only emits a span on ``on_end``, so a span still open
    when the process exits is never exported -- which silently drops exactly the
    long-lived spans that wrap a whole run. This tracks in-flight spans and ends
    the leftovers on shutdown.

    Must be registered BEFORE the ``BatchSpanProcessor``: ``TracerProvider``'s
    default ``SynchronousMultiSpanProcessor`` shuts its children down in
    registration order, so ending a straggler here still reaches a live batch
    processor via ``on_end``, and its own shutdown then flushes the queue. This
    ordering is the whole design, and it does NOT hold for
    ``ConcurrentMultiSpanProcessor``, whose ``shutdown`` runs in parallel -- do
    not swap the provider's ``active_span_processor`` for that one.

    A force-closed span carries ``nemo.span.truncated`` and a matching event: its
    end time is the shutdown time, not the true end, and a consumer must be able
    to tell the difference.

    ``force_flush`` is deliberately a no-op -- it runs mid-run to push already
    ended spans and must not terminate live ones.

    Duck-typed rather than subclassing ``opentelemetry.sdk.trace.SpanProcessor``
    (same as :class:`SeedIndependentIdGenerator`) so this module stays importable
    without the SDK installed -- every SDK import here is function-local.
    """

    def __init__(self) -> None:
        # Keyed by span_id, not the span object: on_start receives the live _Span
        # but on_end a ReadableSpan snapshot, so an object-keyed set would never
        # discard.
        #
        # The reference is deliberately strong. A span nothing else refers to is
        # precisely the one the application can no longer end itself, so it is
        # what this exists to close. Holding it keeps it out of the collector
        # until shutdown (~3 KB each), which only accumulates if a caller leaks
        # spans -- and then the leak becomes visible in the trace rather than
        # silently disappearing.
        self._open: dict = {}
        self._lock = threading.Lock()
        self._closed = False
        # A forked child inherits BOTH halves of this state and both are wrong there:
        #   * `_open` holds the PARENT's in-flight spans, with span IDs assigned before
        #     the fork. The SDK's BatchProcessor reinstalls itself at fork, so the
        #     child's exporter is live and would re-export every one of them under the
        #     parent's IDs with a fabricated end time -- once per child.
        #   * `_lock` is inherited in whatever state it had at fork time. A lock held by
        #     another thread when fork() ran is inherited HELD and never released,
        #     because that thread does not exist in the child; the next on_start would
        #     block forever.
        # The SDK models the fix in BatchProcessor._at_fork_reinit: drop inherited
        # state, recreate the lock.
        os.register_at_fork(after_in_child=self._reset_after_fork)

    def _reset_after_fork(self) -> None:
        # Runs single-threaded in the child, immediately after fork. Never acquire
        # the inherited lock -- it may be held by a thread that no longer exists.
        self._lock = threading.Lock()
        self._open = {}
        self._closed = False

    @staticmethod
    def _span_id(span) -> int | None:
        ctx = span.context
        return ctx.span_id if ctx is not None else None

    def on_start(self, span, parent_context=None) -> None:
        sid = self._span_id(span)
        if sid is None:
            return
        with self._lock:
            # After shutdown nothing will ever sweep `_open` again, so tracking a span
            # started past that point only leaks it. Matters for the documented
            # `finally: handle.shutdown()` pattern, where work can outlive the handle.
            if self._closed:
                return
            self._open[sid] = span

    def on_end(self, span) -> None:
        sid = self._span_id(span)
        if sid is None:
            return
        with self._lock:
            self._open.pop(sid, None)

    def _on_ending(self, span) -> None:
        # Required under duck-typing: SynchronousMultiSpanProcessor._on_ending
        # fans out to every processor without a hasattr guard.
        return

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return True

    def shutdown(self) -> None:
        with self._lock:
            # `_closed` makes shutdown idempotent by keeping on_start from repopulating
            # `_open`; a second call then finds it empty and sweeps nothing. An early
            # return here on top of that would be an unreachable branch.
            self._closed = True
            leftovers = list(self._open.values())
            self._open.clear()
        # Innermost first, so a child never outlives the parent it is nested in.
        for sp in reversed(leftovers):
            try:
                # Mark before ending: the end time is the shutdown time, not when the
                # work finished. For a span abandoned early in a long run the duration
                # is wrong by hours, and a consumer has no other way to know that.
                # Deliberately NOT StatusCode.ERROR: the motivating case is a healthy
                # run-scoped span the application never ends, and flagging every such
                # run as failed would be its own kind of wrong number.
                sp.set_attribute(NEMO_SPAN_TRUNCATED, True)
                sp.add_event(
                    "nemo.span.truncated",
                    {"nemo.span.truncated.reason": "still open at telemetry shutdown"},
                )
            except Exception:  # telemetry must never break the exit path
                logging.getLogger(__name__).debug("Failed to mark span truncated", exc_info=True)
            try:
                sp.end()
            except Exception:  # telemetry must never break the exit path
                logging.getLogger(__name__).debug("Failed to end span on shutdown", exc_info=True)


class _ExportResultTrackingSpanExporter:
    """Delegate span export while retaining failures discarded by the batch processor."""

    def __init__(self, exporter, success_result) -> None:
        self._exporter = exporter
        self._success_result = success_result
        self._failed = threading.Event()

    @property
    def failed(self) -> bool:
        return self._failed.is_set()

    def export(self, spans):
        try:
            result = self._exporter.export(spans)
        except Exception:
            self._failed.set()
            raise
        if result != self._success_result:
            self._failed.set()
        return result

    def shutdown(self) -> None:
        self._exporter.shutdown()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return self._exporter.force_flush(timeout_millis)


class SeedIndependentIdGenerator:
    """OTel-compatible IdGenerator whose IDs survive a global ``random.seed()``.

    OTel's default ``RandomIdGenerator`` draws from the process-global ``random``
    module, which training frameworks (Megatron) seed IDENTICALLY across
    data-parallel ranks -> every rank would emit the SAME span/trace IDs, so a
    backend sees many spans sharing one span ID and parent links resolve to the
    wrong span. A private ``random.Random`` instance is seeded from the OS at
    construction and is unaffected by ``random.seed()`` on the global module.

    Duck-typed rather than subclassing ``opentelemetry.sdk.trace.id_generator.
    IdGenerator`` (same as :class:`_OpenSpanCloser`) so this module stays
    importable without the SDK installed.
    """

    def __init__(self) -> None:
        self._rng = random.Random()  # seeded from os.urandom, not from random.seed()
        # CPython reseeds only the GLOBAL random module at fork; a private Random()
        # gets no such hook, so forked children (dataloader workers under the default
        # "fork" start method, multiprocessing.Pool) would inherit our state and emit
        # identical IDs -- the same collision this class exists to prevent.
        os.register_at_fork(after_in_child=self._rng.seed)

    def generate_span_id(self) -> int:
        return self._rng.getrandbits(64) or 1

    def generate_trace_id(self) -> int:
        return self._rng.getrandbits(128) or 1

    def is_trace_id_random(self) -> bool:
        """Declares the W3C ``random-trace-id`` trace flag (Trace Context Level 2)."""
        return True


class DeterministicTraceIdGenerator(SeedIndependentIdGenerator):
    """IdGenerator that derives a fixed trace ID from a job-identity seed.

    Every process that computes the SAME seed (SLURM cluster + job id) mints the
    SAME 128-bit trace ID with no coordination, so all spans of a distributed job
    land in one trace even when ranks start as separate processes on different
    nodes -- the "one trace ID per job without a comm channel" pattern. The trace
    ID is a SHA-256 of the seed truncated to 128 bits (non-zero per W3C).

    Only the TRACE ID is overridden. Span IDs are inherited unchanged from
    :class:`SeedIndependentIdGenerator` -- they must stay per-process random (and
    fork-safe), because a span ID is what parent/child links resolve to; if span
    IDs also collapsed to a shared value the trace tree would be corrupt.

    Gated behind ``ENABLE_SINGLE_TRACEID`` (``config.single_trace_id``); off by
    default. See :func:`_deterministic_trace_id_seed` for how the seed is built.

    Note on restarts: the seed (cluster + job id) carries NO restart/attempt
    count, so a job that crashes and restarts under the same SLURM job id reuses
    the same trace ID -- the whole job (incl. restarts) is one trace. To separate
    attempts instead, fold ``SLURM_RESTART_COUNT`` / ``TORCHELASTIC_RESTART_COUNT``
    into the seed in :func:`_deterministic_trace_id_seed`.
    """

    def __init__(self, seed: str) -> None:
        super().__init__()  # sets up the fork-safe private RNG used for span IDs
        digest = hashlib.sha256(seed.encode("utf-8")).digest()[:16]  # 128 bits
        self._trace_id = int.from_bytes(digest, "big") or 1  # must be non-zero

    def generate_trace_id(self) -> int:
        return self._trace_id

    def is_trace_id_random(self) -> bool:
        # Deterministic by construction -> NOT the W3C random-trace-id flag.
        # Irrelevant to the default ParentBased(AlwaysOn) sampler used here; only a
        # TraceIdRatioBased sampler would be skewed by a non-random trace id.
        return False


def _deterministic_trace_id_seed(config: NemoLensConfig) -> str | None:
    """Return a stable seed for :class:`DeterministicTraceIdGenerator`, or None.

    The seed is ``"<cluster>_<job_id>"``, where the job id is the **array job id**
    when it is set (all tasks/ranks of an array share it) and the plain
    ``SLURM_JOB_ID`` otherwise. Every rank on every node derives the same value,
    so they all mint the same trace ID with no coordination.

    Off SLURM, falls back to an explicit ``run_id``. Returns None when neither is
    available -- the caller then keeps random trace IDs rather than collapsing
    every unidentified job onto one shared ID.
    """
    env = os.environ
    array_job_id = env.get("SLURM_ARRAY_JOB_ID", "").strip()
    job_id = array_job_id or env.get("SLURM_JOB_ID", "").strip()
    if job_id:
        cluster = env.get("SLURM_CLUSTER_NAME", "").strip() or "nocluster"
        return f"{cluster}_{job_id}"
    if config.run_id:
        return config.run_id
    return None


def _select_id_generator(config: NemoLensConfig):
    """Choose the trace/span IdGenerator for the TracerProvider.

    Returns :class:`DeterministicTraceIdGenerator` when single-trace-id is enabled
    AND a stable job seed exists; otherwise :class:`SeedIndependentIdGenerator`.
    """
    if config.single_trace_id:
        seed = _deterministic_trace_id_seed(config)
        if seed:
            return DeterministicTraceIdGenerator(seed)
        logging.getLogger(__name__).warning(
            "ENABLE_SINGLE_TRACEID is set but no SLURM job identity "
            "(SLURM_JOB_ID/SLURM_ARRAY_JOB_ID) or run_id is available to seed a "
            "deterministic trace ID; falling back to random per-process trace IDs."
        )
    return SeedIndependentIdGenerator()


def _build_resource(config: NemoLensConfig, resource_attributes: dict | None):
    from opentelemetry.sdk.resources import OTELResourceDetector, Resource

    from nemo.lens.package_info import __version__
    from nemo.lens.semconv.resources import normalize_resource_attributes

    attrs = {
        "service.name": config.service_name,
        "service.version": __version__,
    }
    # Run identification — shared across all ranks in a job.
    if config.run_id:
        attrs["nemo.run.id"] = config.run_id
    if config.user:
        attrs["nemo.user.id"] = config.user
    # W&B Weave resource attributes (required when exporting to Weave).
    if config.wandb_entity:
        attrs["wandb.entity"] = config.wandb_entity
    if config.wandb_project:
        attrs["wandb.project"] = config.wandb_project
    env_name = os.environ.get("DEPLOYMENT_ENV", os.environ.get("ENVIRONMENT", ""))
    if env_name:
        attrs["deployment.environment"] = env_name
    if resource_attributes:
        attrs.update(resource_attributes)

    # Detect deployment environment
    from nemo.lens.resources import detect_resource

    detected = detect_resource()
    attrs.update(detected)

    # OTEL_RESOURCE_ATTRIBUTES is the only identity channel that survives a spawn
    # or an exec, so nv.dl.rank legitimately arrives there rather than through
    # `resource_attributes` -- a spawned checkpoint worker or a relaunched rank has
    # no call site to reach. Deriving from `attrs` alone meant such a process got a
    # service.instance.id pinned to the bare run id (identical on every rank) plus a
    # warning telling it to supply what it had just supplied, while the Resource it
    # emitted carried nv.dl.rank the whole time.
    #
    # Resolve the two explicit sources the way Resource.create will -- caller over
    # env -- and decide from that.
    env_attrs = normalize_resource_attributes(dict(OTELResourceDetector().detect().attributes))
    attrs = {**env_attrs, **attrs}
    resolved = dict(attrs)

    rank = resolved.get(NV_DL_RANK)
    # Captured before deriving: distinguishes "the caller named this process" from
    # "nobody named it, so leave it to the SDK".
    #
    # Tested against `resolved`, NOT against the built Resource: opentelemetry-sdk
    # >= 1.43.0 auto-populates service.instance.id with a per-process UUID, so
    # asking the merged Resource whether one is set would always be true there and
    # the derivation would never run. Only a caller- or env-supplied value should
    # suppress it.
    explicit_identity = "service.instance.id" in resolved
    # Derived only when a rank is present. Without one there is nothing to add: the
    # run id is already published as nemo.run.id above, so pinning
    # service.instance.id to it would duplicate that attribute while destroying the
    # SDK's per-process UUID -- manufacturing the job-wide collision that
    # _warn_no_rank would then report. Below 1.43.0 the SDK leaves it unset and
    # nothing is lost either way, because nemo.run.id still carries the run id.
    if rank is not None and config.run_id and not explicit_identity:
        attrs["service.instance.id"] = f"{config.run_id}-rank{rank}"
        resolved["service.instance.id"] = attrs["service.instance.id"]

    if rank is None:
        _warn_no_rank(resolved, explicit_identity=explicit_identity)

    return Resource.create(attrs)


def _host_exports(tracer, meter, logger) -> bool:
    """Best-effort snapshot of standard SDK exporters and readers at setup.

    The SDK exposes no public enumeration API. Keep all inspection here and
    treat unrecognized layouts and custom processors conservatively. A Lens
    attribute processor by itself must never count as a span exporter.
    """
    if tracer is not None:
        from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor

        active = getattr(tracer, "_active_span_processor", None)
        processors = getattr(active, "_span_processors", ())
        if any(isinstance(p, (BatchSpanProcessor, SimpleSpanProcessor)) for p in processors):
            return True
    # Newer SDKs keep readers on the provider, older ones on its config.
    if getattr(meter, "_metric_readers", ()) or getattr(
        getattr(meter, "_sdk_config", None), "metric_readers", ()
    ):
        return True
    if logger is not None:
        from opentelemetry.sdk._logs.export import BatchLogRecordProcessor, SimpleLogRecordProcessor

        active = getattr(logger, "_multi_log_record_processor", None)
        processors = getattr(active, "_log_record_processors", ())
        return any(
            isinstance(p, (BatchLogRecordProcessor, SimpleLogRecordProcessor)) for p in processors
        )
    return False


def _host_provider(provider, sdk_type, noop_type, attach):
    """Check the requested policy before creating or modifying any providers."""
    if isinstance(provider, sdk_type):
        if attach == "never":
            raise RuntimeError(
                f"attach='never' but an SDK {sdk_type.__name__} is already installed"
            )
        return provider
    if attach == "require":
        raise RuntimeError(f"attach='require' needs an installed SDK {sdk_type.__name__}")
    # An explicitly registered no-op consumes OTel's one installation slot.
    # Respect it without counting it as an SDK provider or creating a replacement.
    return provider if isinstance(provider, noop_type) else None


def build_providers(
    config: NemoLensConfig,
    resource_attributes: dict | None = None,
    span_exporter=None,
    metric_reader=None,
) -> tuple[tuple, bool]:
    """Set up enabled signals and return (providers owned by Lens, is_exporting).

    Imports the OTel SDK. Raises ImportError if not installed.

    Args:
        config: Telemetry configuration.
        resource_attributes: Extra resource attributes to merge. A distributed
            caller supplies its own identity here (``nv.dl.rank``,
            ``nv.dl.world_size``); lens does not derive them.
        span_exporter: Optional exporter for a new tracer provider.
        metric_reader: Optional reader for a new meter provider.
    """
    if config.attach not in ("auto", "never", "require"):
        raise ValueError(
            f"Unknown attach mode: {config.attach!r}. Expected auto, never or require."
        )
    try:
        from opentelemetry import metrics, trace
        from opentelemetry.sdk.metrics import MeterProvider
        from opentelemetry.sdk.trace import TracerProvider
    except ImportError as exc:
        raise ImportError(
            "OpenTelemetry SDK is required for telemetry export but is not installed. "
            "Install with: pip install 'nemo-lens[sdk]'"
        ) from exc

    installed_tracer = trace.get_tracer_provider()
    installed_meter = metrics.get_meter_provider()
    host_tracer = host_meter = host_logger = None
    if config.traces_enabled:
        host_tracer = _host_provider(
            installed_tracer, TracerProvider, trace.NoOpTracerProvider, config.attach
        )
    if config.metrics_enabled:
        host_meter = _host_provider(
            installed_meter, MeterProvider, metrics.NoOpMeterProvider, config.attach
        )
    if config.logs_enabled:
        from opentelemetry._logs import NoOpLoggerProvider, get_logger_provider
        from opentelemetry.sdk._logs import LoggerProvider

        host_logger = _host_provider(
            get_logger_provider(), LoggerProvider, NoOpLoggerProvider, config.attach
        )

    build_traces = config.traces_enabled and host_tracer is None
    build_metrics = config.metrics_enabled and host_meter is None
    build_logs = config.logs_enabled and host_logger is None
    if build_traces or build_metrics or build_logs:
        resource = _build_resource(config, resource_attributes)

    owned = []
    # ------------------------------------------------------------------
    # Traces
    # ------------------------------------------------------------------
    if build_traces:
        from opentelemetry.sdk.trace.export import BatchSpanProcessor

        _span_exporter = span_exporter or _build_span_exporter(config)

        # Apply seed-independent IDs to every tracer provider Lens builds. A host
        # provider keeps its own ID generator and sampling configuration.
        # When ENABLE_SINGLE_TRACEID is set, this instead derives one deterministic trace ID from the
        # job identity so all ranks/processes share a single trace (span IDs still per-process random).
        tracer_provider = TracerProvider(
            resource=resource, id_generator=_select_id_generator(config)
        )
        # Apply scoped attributes before tracking the span, since shutdown can end
        # tracked spans. The closer must shut down before the batch processor so
        # those spans are queued before the exporter flushes and stops.
        tracer_provider.add_span_processor(_ScopedSpanAttributes())
        tracer_provider.add_span_processor(_OpenSpanCloser())
        tracer_provider.add_span_processor(BatchSpanProcessor(_span_exporter))
        trace.set_tracer_provider(tracer_provider)
        owned.append(tracer_provider)

    # ------------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------------
    if build_metrics:
        if metric_reader is not None:
            _reader = metric_reader
        else:
            from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader

            metric_exporter = _build_metric_exporter(config)
            _export_interval = int(os.environ.get("OTEL_METRIC_EXPORT_INTERVAL", "10000"))
            _reader = PeriodicExportingMetricReader(
                metric_exporter, export_interval_millis=_export_interval
            )
        meter_provider = MeterProvider(resource=resource, metric_readers=[_reader])
        metrics.set_meter_provider(meter_provider)
        owned.append(meter_provider)

    # ------------------------------------------------------------------
    # Logs (optional)
    # ------------------------------------------------------------------
    if build_logs:
        logger_provider = _setup_log_provider(config, resource)
        if logger_provider is not None:
            owned.append(logger_provider)

    if isinstance(host_tracer, TracerProvider):
        # A closer must precede all exporters. Attaching one here would also
        # track and force-close unrelated application spans.
        host_tracer.add_span_processor(_ScopedSpanAttributes())

    # A host can use its own propagator even if Lens only records metrics.
    if not (
        isinstance(installed_tracer, TracerProvider)
        or isinstance(installed_meter, MeterProvider)
        or host_logger is not None
    ):
        _set_propagator()

    return tuple(owned), bool(owned) or _host_exports(host_tracer, host_meter, host_logger)


def _warn_no_rank(attrs, *, explicit_identity: bool) -> None:
    """Report that no ``nv.dl.rank`` reached the resolved resource.

    Takes the **merged** resource attributes, so a rank arriving through
    ``OTEL_RESOURCE_ATTRIBUTES`` counts and this stays quiet.

    Lens cannot derive a rank, so an absent one is either a single-process run or
    a distributed caller that forgot -- and guessing which is not available to us.
    The distinction that matters is *which* env var:

    * ``RANK`` / ``WORLD_SIZE`` are launcher conventions. Reading them would put
      back exactly the rank-awareness this module shed, and would be wrong for any
      caller whose rank is not the process's global rank.
    * ``OTEL_RESOURCE_ATTRIBUTES`` is the standard OTel resource channel, which
      here happens to carry ``nv.dl.rank`` -- a name lens defines in its own
      ``semconv``. Honouring it is not knowing about ranks; it is reading back an
      attribute lens named and the SDK resolved.

    Severity depends on whether identity survived. A process that named itself has
    no problem to report; one relying on the SDK's per-process default does.

    The consequence is rank-based *filtering*, not identifiability: ``detect_local``
    always attaches ``host.name`` and ``process.pid``, so processes remain
    distinguishable from one another regardless. Claiming otherwise overstates the
    harm in a message that fires once per process per job, which is how a logger
    gets filtered out wholesale.
    """
    log = logging.getLogger(__name__)

    if explicit_identity:
        # The caller, or OTEL_RESOURCE_ATTRIBUTES, named this process. A launcher
        # agent or a sidecar that identifies itself and has no training rank to
        # claim is a *correct* configuration, and warning once per node per job for
        # it is noise that teaches people to filter this logger out. Rank-based
        # filtering is still unavailable, which is worth a debug line and nothing
        # louder.
        log.debug(
            "No %s resource attribute was supplied, so telemetry from this process "
            "cannot be filtered by rank. service.instance.id was supplied explicitly "
            "(%r), so the process is still identifiable.",
            NV_DL_RANK,
            attrs.get("service.instance.id"),
        )
        return

    log.warning(
        "No %s resource attribute was supplied, so telemetry from this process "
        "cannot be filtered by rank in the collector, and service.instance.id is "
        "not rank-derived. Pass "
        "resource_attributes={%s: rank, %s: world_size} to setup_telemetry(), or set "
        "OTEL_RESOURCE_ATTRIBUTES=%s=<rank> in the process environment when you "
        "cannot reach the call site (a spawned worker, an exec'd relaunch). A "
        "genuinely single-process caller can pass rank 0, or supply its own "
        "service.instance.id, to silence this.",
        NV_DL_RANK,
        NV_DL_RANK,
        NV_DL_WORLD_SIZE,
        NV_DL_RANK,
    )


def build_noop_providers() -> None:
    """Register no-op providers for non-exporting ranks or disabled telemetry."""
    from opentelemetry import metrics, trace
    from opentelemetry.metrics import NoOpMeterProvider
    from opentelemetry.metrics._internal import _ProxyMeterProvider
    from opentelemetry.trace import NoOpTracerProvider, ProxyTracerProvider

    if isinstance(trace.get_tracer_provider(), ProxyTracerProvider):
        trace.set_tracer_provider(NoOpTracerProvider())
    if isinstance(metrics.get_meter_provider(), _ProxyMeterProvider):
        metrics.set_meter_provider(NoOpMeterProvider())


def _build_span_emitter_provider(service_name: str, span_exporter=None):
    """Build the trace provider used by ``nemo-lens emit-spans``."""
    try:
        from opentelemetry import trace
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanExportResult
    except ImportError as exc:
        raise ImportError(
            "nemo-lens emit-spans requires OpenTelemetry SDK dependencies. "
            "Install with: pip install 'nemo-lens[sdk]'"
        ) from exc

    if span_exporter is None:
        from nemo.lens.config import NemoLensConfig

        span_exporter = _build_span_exporter(NemoLensConfig.from_env())

    tracked_exporter = _ExportResultTrackingSpanExporter(
        span_exporter,
        SpanExportResult.SUCCESS,
    )

    from nemo.lens.resources import detect_resource

    resource_attributes = detect_resource()
    resource_attributes["service.name"] = service_name

    provider = TracerProvider(
        resource=Resource.create(resource_attributes),
        id_generator=SeedIndependentIdGenerator(),
    )
    provider.add_span_processor(BatchSpanProcessor(tracked_exporter))
    trace.set_tracer_provider(provider)
    return provider, tracked_exporter


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

_VALID_EXPORTERS = ("otlp", "console")


def _resolve_otlp_protocol(signal: str) -> str:
    """Resolve the OTLP wire protocol for the given signal ('traces' / 'metrics' / 'logs').

    Honours the OTel SDK convention: ``OTEL_EXPORTER_OTLP_<SIGNAL>_PROTOCOL``
    takes precedence over ``OTEL_EXPORTER_OTLP_PROTOCOL``. Defaults to ``"grpc"``
    when neither is set, matching the OTel SDK's default.

    Recognised values: ``grpc``, ``http/protobuf``, ``http/json``.
    """
    signal_specific = os.environ.get(f"OTEL_EXPORTER_OTLP_{signal.upper()}_PROTOCOL")
    general = os.environ.get("OTEL_EXPORTER_OTLP_PROTOCOL")
    return (signal_specific or general or "grpc").strip().lower()


def _compact_jsonl_formatter(record) -> str:
    """Format one OTel record (span, metrics batch, or log record) as a JSON line.

    The SDK's console exporters default to ``to_json(indent=4)``, which emits a
    multi-line block per record instead of one JSON object per line. Passing
    ``indent=None`` keeps each record on a single line, so a redirected console
    export is real JSONL that downstream tooling (e.g. perfetto conversion) can
    read directly.
    """
    return record.to_json(indent=None) + "\n"


def _build_span_exporter(config: NemoLensConfig):
    if config.exporter not in _VALID_EXPORTERS:
        raise ValueError(
            f"Unknown exporter type: {config.exporter!r}. Expected one of: {_VALID_EXPORTERS}"
        )

    if config.exporter == "console":
        from opentelemetry.sdk.trace.export import ConsoleSpanExporter

        return ConsoleSpanExporter(formatter=_compact_jsonl_formatter)

    protocol = _resolve_otlp_protocol("traces")
    prefer_http = protocol in ("http/protobuf", "http/json")

    if prefer_http:
        try:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

            return OTLPSpanExporter()
        except ImportError:
            pass  # fall through to gRPC

    try:
        from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter

        return OTLPSpanExporter()
    except ImportError:
        pass
    try:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        return OTLPSpanExporter()
    except ImportError:
        pass
    raise ImportError("No OTLP span exporter found. Install with: pip install 'nemo-lens[sdk]'")


def _build_metric_exporter(config: NemoLensConfig):
    if config.exporter not in _VALID_EXPORTERS:
        raise ValueError(
            f"Unknown exporter type: {config.exporter!r}. Expected one of: {_VALID_EXPORTERS}"
        )

    if config.exporter == "console":
        from opentelemetry.sdk.metrics.export import ConsoleMetricExporter

        return ConsoleMetricExporter(formatter=_compact_jsonl_formatter)

    protocol = _resolve_otlp_protocol("metrics")
    prefer_http = protocol in ("http/protobuf", "http/json")

    if prefer_http:
        try:
            from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter

            return OTLPMetricExporter()
        except ImportError:
            pass  # fall through to gRPC

    try:
        from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import OTLPMetricExporter

        return OTLPMetricExporter()
    except ImportError:
        pass
    try:
        from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter

        return OTLPMetricExporter()
    except ImportError:
        pass
    raise ImportError("No OTLP metric exporter found. Install with: pip install 'nemo-lens[sdk]'")


def _build_log_exporter(config: NemoLensConfig):
    """Build the log record exporter selected by ``config.exporter``.

    The console exporter is ``ConsoleLogRecordExporter`` since opentelemetry-sdk
    1.39.0; 1.46.0 removed the ``ConsoleLogExporter`` alias that older SDKs
    still need, so the new name is tried first.

    Args:
        config: Lens configuration; ``exporter`` picks console or OTLP.

    Returns:
        A console or OTLP log record exporter.

    Raises:
        ImportError: If no OTLP log exporter package is installed.
    """
    if config.exporter == "console":
        try:
            from opentelemetry.sdk._logs.export import ConsoleLogRecordExporter
        except ImportError:
            from opentelemetry.sdk._logs.export import (
                ConsoleLogExporter as ConsoleLogRecordExporter,
            )

        return ConsoleLogRecordExporter(formatter=_compact_jsonl_formatter)

    protocol = _resolve_otlp_protocol("logs")
    prefer_http = protocol in ("http/protobuf", "http/json")

    if prefer_http:
        try:
            from opentelemetry.exporter.otlp.proto.http._log_exporter import OTLPLogExporter

            return OTLPLogExporter()
        except ImportError:
            pass  # fall through to gRPC

    try:
        from opentelemetry.exporter.otlp.proto.grpc._log_exporter import OTLPLogExporter

        return OTLPLogExporter()
    except ImportError:
        pass
    try:
        from opentelemetry.exporter.otlp.proto.http._log_exporter import OTLPLogExporter

        return OTLPLogExporter()
    except ImportError:
        pass
    raise ImportError("No OTLP log exporter found. Install with: pip install 'nemo-lens[sdk]'")


def _set_propagator() -> None:
    """Set W3C TraceContext + Baggage as the global text map propagator."""
    from opentelemetry import propagate
    from opentelemetry.baggage.propagation import W3CBaggagePropagator
    from opentelemetry.propagators.composite import CompositePropagator
    from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

    propagate.set_global_textmap(
        CompositePropagator([TraceContextTextMapPropagator(), W3CBaggagePropagator()])
    )


def _setup_log_provider(config: NemoLensConfig, resource):
    """Set up the OTel LoggerProvider for log bridging."""
    try:
        from opentelemetry._logs import set_logger_provider
        from opentelemetry.sdk._logs import LoggerProvider
        from opentelemetry.sdk._logs.export import BatchLogRecordProcessor

        exporter = _build_log_exporter(config)

        logger_provider = LoggerProvider(resource=resource)
        logger_provider.add_log_record_processor(BatchLogRecordProcessor(exporter))
        set_logger_provider(logger_provider)
        return logger_provider
    except ImportError:
        return None
