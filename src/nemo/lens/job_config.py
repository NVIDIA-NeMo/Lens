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

"""One-shot capture of a job's resolved configuration as ``nv.dl.job.config`` span events."""

from __future__ import annotations

import logging
import threading
from collections.abc import Mapping, Sequence
from typing import Any

from opentelemetry import trace

from nemo.lens._tracers import get_tracer
from nemo.lens.semconv import (
    NV_DL_JOB_CONFIG_CAPTURED_COUNT,
    NV_DL_JOB_CONFIG_DROPPED_COUNT,
    NV_DL_JOB_CONFIG_TRUNCATED,
)

_LOGGER = logging.getLogger(__name__)

JOB_CONFIG_EVENT_NAME = "nv.dl.job.config"
# OTel's default 128-attribute-per-event limit minus the 3 envelope attributes.
DEFAULT_MAX_ATTRIBUTES_PER_EVENT = 125
DEFAULT_MAX_ATTRIBUTES = DEFAULT_MAX_ATTRIBUTES_PER_EVENT
DEFAULT_MAX_VALUE_LENGTH = 512

# Compound substrings matched against the last key segment (avoids redacting
# structural config keys like num_prompts_per_step or max_new_tokens).
JOB_CONFIG_REDACT_KEYS: frozenset = frozenset(
    {
        "password",
        "passwd",
        "secret",
        "credential",
        "apikey",
        "api_key",
        "access_key",
        "private_key",
        "auth_token",
        "access_token",
        "api_token",
        "hf_token",
        "session_token",
        "authorization",
        "bearer",
    }
)
_BARE_SECRET_NAMES: frozenset = frozenset(
    {"token", "key", "secret", "password", "credentials", "auth"}
)

_EMITTED = False
_LOCK = threading.Lock()


def emit_job_config_event(
    config: Mapping[str, Any],
    *,
    span: trace.Span | None = None,
    tracer: trace.Tracer | None = None,
    max_attributes: int | None = None,
    max_attributes_per_event: int = DEFAULT_MAX_ATTRIBUTES_PER_EVENT,
    max_value_length: int = DEFAULT_MAX_VALUE_LENGTH,
    redact_keys: frozenset | None = None,
) -> bool:
    """Record *config* once per process as chunked ``nv.dl.job.config`` span events.

    Flattens nested mappings/sequences under ``nv.dl.job.config.``, redacts
    secret-like keys, and splits entries across events of at most
    *max_attributes_per_event* entries plus the 3 envelope attributes.
    Returns ``True`` if recorded, ``False`` if already emitted or not recording.
    """
    global _EMITTED

    if max_attributes_per_event < 1:
        raise ValueError("max_attributes_per_event must be >= 1")

    with _LOCK:
        if _EMITTED:
            return False

        target = span if span is not None and span.is_recording() else None
        if target is None:
            current = trace.get_current_span()
            target = current if current.is_recording() else None

        own_span = None
        if target is None:
            own_span = (tracer or get_tracer(__name__)).start_span(JOB_CONFIG_EVENT_NAME)
            if own_span.is_recording():
                target = own_span
            else:
                own_span.end()
                return False

        try:
            items, dropped, shortened = _flatten_config(
                config,
                max_attributes=max_attributes,
                max_value_length=max_value_length,
                redact_keys=JOB_CONFIG_REDACT_KEYS if redact_keys is None else redact_keys,
            )
            captured = len(items)
            truncated = bool(dropped or shortened)
            chunks = (
                [
                    items[i : i + max_attributes_per_event]
                    for i in range(0, captured, max_attributes_per_event)
                ]
                if items
                else [[]]
            )
            for chunk in chunks:
                attrs: dict[str, Any] = dict(chunk)
                attrs[NV_DL_JOB_CONFIG_CAPTURED_COUNT] = captured
                attrs[NV_DL_JOB_CONFIG_DROPPED_COUNT] = dropped
                attrs[NV_DL_JOB_CONFIG_TRUNCATED] = truncated
                target.add_event(JOB_CONFIG_EVENT_NAME, attributes=attrs)
        finally:
            if own_span is not None:
                own_span.end()

        _EMITTED = True

    if dropped:
        _LOGGER.warning(
            "Job config capture exceeded %d attributes: %d entries were dropped and "
            "%s is set. Narrow what the caller passes to emit_job_config_event(), or "
            "raise max_attributes.",
            max_attributes,
            dropped,
            NV_DL_JOB_CONFIG_TRUNCATED,
        )
    return True


def _flatten_config(
    config: Mapping[str, Any],
    *,
    max_attributes: int | None,
    max_value_length: int,
    redact_keys: frozenset,
) -> tuple[list[tuple[str, Any]], int, bool]:
    """Flatten, redact, sort, and optionally cap *config* into ``(items, dropped, shortened)``."""
    out: dict[str, Any] = {}
    shortened = False
    scalars = (bool, int, float, str)

    def shorten(val: Any) -> Any:
        nonlocal shortened
        if isinstance(val, str) and len(val) > max_value_length:
            shortened = True
            return val[:max_value_length]
        return val

    def walk(value: Any, prefix: str, depth: int) -> None:
        key = prefix.rstrip(".")
        leaf = key.rsplit(".", 1)[-1].lower()
        if leaf in _BARE_SECRET_NAMES or any(w in leaf for w in redact_keys):
            out[key] = "[REDACTED]"
            return
        if isinstance(value, Mapping) and depth < 12:
            for k, v in value.items():
                walk(v, f"{prefix}{k}.", depth + 1)
            return
        if value is None:
            return
        if isinstance(value, scalars):
            out[key] = shorten(value)
            return
        if isinstance(value, Sequence) and not isinstance(value, str | bytes):
            if not value:
                return
            if len({type(x) for x in value}) == 1 and isinstance(value[0], scalars):
                out[key] = [shorten(x) for x in value]
            elif depth >= 12:
                out[key] = shorten(str(value))
            else:
                for i, x in enumerate(value):
                    walk(x, f"{prefix}{i}.", depth + 1)
            return
        out[key] = shorten(str(value))

    walk(config, f"{JOB_CONFIG_EVENT_NAME}.", 0)
    keys = sorted(out)
    if max_attributes is None or len(keys) <= max_attributes:
        return [(k, out[k]) for k in keys], 0, shortened
    return [(k, out[k]) for k in keys[:max_attributes]], len(keys) - max_attributes, shortened
