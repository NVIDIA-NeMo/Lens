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

"""NemoLensConfig: unified OTel configuration for the NeMo ecosystem."""

import math
import os
from dataclasses import dataclass


@dataclass
class NemoLensConfig:
    """Configuration for OpenTelemetry instrumentation across NeMo libraries.

    Library-specific settings use a prefix/fallback model: each library reads
    its own ``<PREFIX>_OTEL_*`` env vars first, falling back to ``NEMO_LENS_*``.
    Standard OTel SDK vars (``OTEL_EXPORTER_OTLP_ENDPOINT``, etc.) are handled
    automatically by the SDK.
    """

    #: Must be explicitly True to activate telemetry.
    enabled: bool = False

    #: Human-readable service name for the OTLP backend.
    service_name: str = "nemo"

    #: Enable trace spans.
    traces_enabled: bool = True

    #: Enable metrics instruments.
    metrics_enabled: bool = True

    #: Enable OTel log bridge.
    logs_enabled: bool = False

    #: Comma-separated span-group spec (preset or individual group names).
    span_groups: str = "default"

    #: Exporter backend: ``"otlp"`` or ``"console"``.
    exporter: str = "otlp"

    #: Unique run identifier. Shared across all ranks in a distributed job.
    #: Auto-generated from SLURM_JOB_ID or UUID if not set explicitly.
    run_id: str = ""

    #: Optional user/team label for filtering runs by owner.
    user: str = ""

    #: W&B entity (team/user) name. Required when exporting traces to W&B Weave.
    wandb_entity: str = ""

    #: W&B project name. Required when exporting traces to W&B Weave.
    wandb_project: str = ""

    #: Derive a single deterministic trace ID per job from the scheduler job
    #: identity (SLURM cluster + job id), so every rank/process of a distributed
    #: job shares one trace ID with no cross-process coordination. Off by
    #: default; toggled by the standalone ``ENABLE_SINGLE_TRACEID`` env var.
    single_trace_id: bool = False

    #: Observe cyclic GC without changing its policy. Requires enabled metrics.
    gc_diagnostics_enabled: bool = False
    gc_slow_collection_seconds: float = 0.1
    #: Stack capture is separately opt-in: stacks can reveal application paths.
    gc_stack_depth: int = 0
    gc_buffer_size: int = 256
    gc_poll_interval_seconds: float = 1.0

    def __post_init__(self) -> None:
        if (
            not math.isfinite(self.gc_slow_collection_seconds)
            or self.gc_slow_collection_seconds < 0
        ):
            raise ValueError("gc_slow_collection_seconds must be finite and nonnegative")
        if not math.isfinite(self.gc_poll_interval_seconds) or self.gc_poll_interval_seconds <= 0:
            raise ValueError("gc_poll_interval_seconds must be finite and positive")
        if not 0 <= self.gc_stack_depth <= 64:
            raise ValueError("gc_stack_depth must be between 0 and 64")
        if self.gc_buffer_size <= 0:
            raise ValueError("gc_buffer_size must be positive")

    @property
    def resolved_span_groups(self) -> frozenset:
        """Resolve :attr:`span_groups` against the current registry contents.

        A snapshot; the live value is
        :func:`nemo.lens.state.enabled_span_groups`. Entries that name nothing
        registered are dropped, not raised — see
        :func:`nemo.lens.state.pending_span_groups`.
        """
        from nemo.lens.groups import SpanRegistry

        return SpanRegistry.resolve(self.span_groups)[0]

    @classmethod
    def from_env(
        cls,
        prefix: str = "NEMO_LENS",
        fallback_prefix: str | None = None,
    ) -> "NemoLensConfig":
        """Build config from environment variables.

        Span groups resolve against :class:`~nemo.lens.groups.SpanRegistry`,
        so there is nothing to pass here — a consuming library registers what
        it emits instead.

        Args:
            prefix: Primary env var prefix (e.g. ``"MEGATRON_OTEL"``).
            fallback_prefix: Fallback prefix (e.g. ``"NEMO_LENS"``).
        """

        def _env(key: str, default: str = "") -> str:
            val = os.environ.get(f"{prefix}_{key}", "").strip()
            if not val and fallback_prefix:
                val = os.environ.get(f"{fallback_prefix}_{key}", "").strip()
            return val if val else default

        def _bool(key: str, default: bool) -> bool:
            val = _env(key).lower()
            if not val:
                return default
            if val in ("1", "true", "yes", "on"):
                return True
            if val in ("0", "false", "no", "off"):
                return False
            raise ValueError(
                f"Invalid boolean for {prefix}_{key}: {val!r}. "
                "Expected '1'/'0', 'true'/'false', 'yes'/'no', 'on'/'off'."
            )

        def _standalone_bool(name: str, default: bool) -> bool:
            """Parse a non-prefixed env var (e.g. ``ENABLE_SINGLE_TRACEID``).

            Some toggles are deliberately global rather than per-library, so they
            are read by their bare name instead of via ``<PREFIX>_``.
            """
            val = os.environ.get(name, "").strip().lower()
            if not val:
                return default
            if val in ("1", "true", "yes", "on"):
                return True
            if val in ("0", "false", "no", "off"):
                return False
            raise ValueError(
                f"Invalid boolean for {name}: {val!r}. "
                "Expected '1'/'0', 'true'/'false', 'yes'/'no', 'on'/'off'."
            )

        service_name = os.environ.get("OTEL_SERVICE_NAME", "").strip() or "nemo"

        return cls(
            enabled=_bool("ENABLED", False),
            service_name=service_name,
            traces_enabled=_bool("TRACES_ENABLED", True),
            metrics_enabled=_bool("METRICS_ENABLED", True),
            logs_enabled=_bool("LOGS_ENABLED", False),
            span_groups=_env("SPAN_GROUPS", "default"),
            exporter=_env("EXPORTER", "otlp"),
            run_id=_env("RUN_ID", ""),
            user=_env("USER_ID", ""),
            wandb_entity=os.environ.get("WANDB_ENTITY", ""),
            wandb_project=os.environ.get("WANDB_PROJECT", ""),
            single_trace_id=_standalone_bool("ENABLE_SINGLE_TRACEID", False),
            gc_diagnostics_enabled=_bool("GC_DIAGNOSTICS_ENABLED", False),
            gc_slow_collection_seconds=float(_env("GC_SLOW_COLLECTION_SECONDS", "0.1")),
            gc_stack_depth=int(_env("GC_STACK_DEPTH", "0")),
            gc_buffer_size=int(_env("GC_BUFFER_SIZE", "256")),
            gc_poll_interval_seconds=float(_env("GC_POLL_INTERVAL_SECONDS", "1.0")),
        )
