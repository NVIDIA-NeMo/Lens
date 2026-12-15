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

"""One-shot capture of a job's resolved configuration as a span event.

A run's configuration is what a reader compares two runs on, and it is fixed
for the life of the job -- so it is recorded once, at the start, rather than
sampled. :func:`emit_job_config_event` takes the mapping a caller has already
built, flattens it to dotted attribute keys, and attaches it to a span as a
single ``nv.dl.job.config`` event.

An event rather than resource attributes, deliberately. A Resource is capped by
what a backend will carry on *every* span of the run, which is why
``nv.dl.training.config.*`` holds only the handful of knobs worth that cost. The
full config is the opposite shape: hundreds of entries, read once, worth
carrying exactly once.

**Lens flattens; the caller selects.** This module knows nothing about any
training framework. It takes a plain mapping and never reaches into a
``MasterConfig`` or an args namespace, because the key names in those drift
(NeMo-RL renamed ``dtensor_cfg`` to ``automodel_cfg``; a config carries both an
enabled and a disabled backend block, and reading the wrong one reports settings
the run is not using). Only the consumer can resolve that, and only the
consumer's CI can catch it when it changes. So each of them owns a small
extractor that produces the mapping, and the parts that are the same everywhere
-- redaction, coercion to OTel-legal values, the caps, and the once-per-process
guard -- live here so the two frameworks emit the same shape.

Example, from a consumer's telemetry setup::

    from nemo.lens.job_config import emit_job_config_event

    emit_job_config_event({"policy": {"model_name": "llama-3", "precision": "bf16"}})

which records ``nv.dl.job.config.policy.model_name`` and
``nv.dl.job.config.policy.precision`` on the event.
"""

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

#: Name of the event, and of the span opened to carry it when the caller has
#: none. Also the prefix every captured entry is keyed under, so one backend
#: query reaches the whole capture.
JOB_CONFIG_EVENT_NAME = "nv.dl.job.config"

#: Default per-event attribute cap: OTel's own default event-attribute limit of
#: 128, less the three envelope attributes below (captured_count, dropped_count,
#: truncated). Configs with more entries are split across multiple
#: ``nv.dl.job.config`` events on the same span so callers do not need to raise
#: ``OTEL_EVENT_ATTRIBUTE_COUNT_LIMIT``.
DEFAULT_MAX_ATTRIBUTES_PER_EVENT = 125

#: Backwards-compatible alias for :data:`DEFAULT_MAX_ATTRIBUTES_PER_EVENT`.
DEFAULT_MAX_ATTRIBUTES = DEFAULT_MAX_ATTRIBUTES_PER_EVENT

#: Default per-value character cap. Long enough for a model name, a dataset
#: path, or a blend spec; short enough that one pathological value cannot
#: dominate the event.
DEFAULT_MAX_VALUE_LENGTH = 512

#: Nesting depth past which a subtree is recorded as one stringified value
#: rather than walked. Guards against a self-referential config, which would
#: otherwise recurse until Python gave up. Deep values are stringified rather
#: than dropped, so nothing vanishes without a trace.
_MAX_DEPTH = 12

_REDACTED = "[REDACTED]"

#: Default redaction set for a config capture, matched as substrings of a key's
#: last path segment.
#:
#: Deliberately NOT ``DEFAULT_REDACT_KEYS``. That set is built for span
#: attributes named exactly ``prompt`` or ``token``, and over a whole config its
#: words are structural rather than secret: measured against NeMo-RL's example
#: configs it redacts ``num_prompts_per_step``, ``max_new_tokens``,
#: ``stop_token_ids``, ``train_mb_tokens`` and ``add_generation_prompt`` --
#: counts and booleans, every one of them, and a capture full of ``[REDACTED]``
#: integers is worse than useless because it also hides that nothing was hidden.
#:
#: These entries are compound instead, which is what makes a substring match
#: safe: ``api_key`` catches ``wandb_api_key`` without ``chat_key`` matching
#: anything, and ``secret`` catches ``aws_secret_access_key``.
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

#: Names that are a secret when they stand alone and structural when they do
#: not: ``token: hf_...`` is a credential, ``stop_token_ids`` is a list of
#: integers. Matched whole, so the compounds are unaffected.
_BARE_SECRET_NAMES: frozenset = frozenset(
    {"token", "key", "secret", "password", "credentials", "auth"}
)

_SCALAR_TYPES = (bool, int, float, str)

# Process-global, because "once at the start of the job" is a per-process claim:
# a Ray actor and the driver that launched it are different processes and each
# emits its own. Guarded by a lock so two threads racing into a job entry point
# cannot both pass the check.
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
    """Record *config* as one or more ``nv.dl.job.config`` span events.

    Call once, from the job's entry point, with the configuration the run
    actually resolved. Nested mappings and sequences are flattened to dotted
    keys under ``nv.dl.job.config.``; values that are not OTel-legal are
    stringified; keys that look like secrets are redacted.

    To stay under OpenTelemetry's default 128-attribute-per-event limit without
    requiring ``OTEL_EVENT_ATTRIBUTE_COUNT_LIMIT`` overrides, entries are split
    deterministically across multiple ``nv.dl.job.config`` events on the same
    span, each carrying at most *max_attributes_per_event* config entries plus
    three envelope attributes (``captured_count``, ``dropped_count``,
    ``truncated``).

    The event(s) land on *span* when one is given and recording, otherwise on
    the current span, otherwise on a zero-duration span this function opens and
    ends itself -- so a caller whose natural call site runs before the job span
    exists (a telemetry setup function, say) still gets the capture, in its own
    trace rather than not at all.

    The first call wins. Later calls in the same process return ``False`` without
    touching the config, which is what makes this safe to call from an entry
    point that can run more than once.

    Args:
        config: The job's configuration. Flattened as given; see the module
            docstring for why no framework-specific extraction happens here.
        span: Span to record the event(s) on. Defaults to the current span.
        tracer: Tracer used only when a span has to be opened. Defaults to the
            global tracer.
        max_attributes: Optional total cap on config entries recorded across all
            chunk events. ``None`` (the default) captures all entries.
        max_attributes_per_event: Cap on config entries per chunk event.
            Defaults to :data:`DEFAULT_MAX_ATTRIBUTES_PER_EVENT` (125), leaving
            room for the 3 envelope attributes under OTel's 128-attribute limit.
        max_value_length: Cap on the characters of any one value.
        redact_keys: Key fragments whose values are replaced with ``[REDACTED]``.
            Matched as substrings of a key's last path segment. Defaults to
            :data:`JOB_CONFIG_REDACT_KEYS`.

    Returns:
        Whether the event(s) were recorded. ``False`` means this process already
        captured its config, or nothing was recording -- neither is an error.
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

        # Opened before the config is touched, and abandoned immediately when it
        # turns out not to be recording. With telemetry off the providers are
        # no-ops, so this is the branch every disabled process takes -- and it
        # has to cost a span that was never real, not a flattened config.
        own_span = None
        if target is None:
            own_span = (tracer or get_tracer(__name__)).start_span(JOB_CONFIG_EVENT_NAME)
            if own_span.is_recording():
                target = own_span
            else:
                own_span.end()
                return False

        try:
            items, dropped, shortened = _capture(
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
                attributes: dict[str, Any] = dict(chunk)
                # Last, so the envelope wins a collision with a config whose own
                # top-level key happens to be one of these three names. The
                # envelope describes the capture and has to be trustworthy; one
                # shadowed config entry is the cheaper loss.
                attributes[NV_DL_JOB_CONFIG_CAPTURED_COUNT] = captured
                attributes[NV_DL_JOB_CONFIG_DROPPED_COUNT] = dropped
                attributes[NV_DL_JOB_CONFIG_TRUNCATED] = truncated
                target.add_event(JOB_CONFIG_EVENT_NAME, attributes=attributes)
        finally:
            if own_span is not None:
                own_span.end()

        _EMITTED = True

    if dropped:
        # Outside the lock: a logging handler is arbitrary user code, and the
        # same rule the span registry follows applies here. Loud because a
        # consumer handing over more than the cap is reporting half a config to
        # every dashboard downstream, and the event alone says so only to
        # someone already looking at it.
        _LOGGER.warning(
            "Job config capture exceeded %d attributes: %d entries were dropped and "
            "%s is set. Narrow what the caller passes to emit_job_config_event(), or "
            "raise max_attributes.",
            max_attributes,
            dropped,
            NV_DL_JOB_CONFIG_TRUNCATED,
        )
    return True


def _capture(
    config: Mapping[str, Any],
    *,
    max_attributes: int | None,
    max_value_length: int,
    redact_keys: frozenset,
) -> tuple[list[tuple[str, Any]], int, bool]:
    """Flatten, sort, optionally cap, and return ``(items, dropped, any_value_shortened)``."""
    flattened: dict[str, Any] = {}
    shortened = _Flag()
    _flatten(
        config,
        prefix=f"{JOB_CONFIG_EVENT_NAME}.",
        depth=0,
        out=flattened,
        shortened=shortened,
        max_value_length=max_value_length,
        redact_keys=redact_keys,
    )

    # Sorted, so chunk boundaries and any cap cut are identical on every rank
    # and every restart of the same job.
    sorted_keys = sorted(flattened)
    if max_attributes is None or len(sorted_keys) <= max_attributes:
        return [(key, flattened[key]) for key in sorted_keys], 0, shortened.set

    dropped = len(sorted_keys) - max_attributes
    kept = sorted_keys[:max_attributes]
    return [(key, flattened[key]) for key in kept], dropped, shortened.set


class _Flag:
    """One mutable boolean threaded through the recursion."""

    __slots__ = ("set",)

    def __init__(self) -> None:
        self.set = False


def _flatten(
    value: Any,
    *,
    prefix: str,
    depth: int,
    out: dict[str, Any],
    shortened: _Flag,
    max_value_length: int,
    redact_keys: frozenset,
) -> None:
    """Walk *value*, writing OTel-legal leaves into *out* under dotted keys."""
    key = prefix.rstrip(".")

    # Before descending, not after: a secret is worth hiding whatever shape it
    # arrives in. Checking it on leaves alone would publish every field of a
    # `credentials:` block, which is the one place a config keeps several at
    # once.
    if _is_secret(key, redact_keys):
        out[key] = _REDACTED
        return

    if isinstance(value, Mapping) and depth < _MAX_DEPTH:
        for child_key, child in value.items():
            _flatten(
                child,
                prefix=f"{prefix}{child_key}.",
                depth=depth + 1,
                out=out,
                shortened=shortened,
                max_value_length=max_value_length,
                redact_keys=redact_keys,
            )
        return

    # None means "unset", which a missing attribute already says, and configs
    # carry hundreds of them -- Megatron's args namespace most of all.
    if value is None:
        return

    if isinstance(value, _SCALAR_TYPES):
        out[key] = _shorten(value, max_value_length, shortened)
        return

    if isinstance(value, Sequence) and not isinstance(value, str | bytes):
        _flatten_sequence(
            value,
            prefix=prefix,
            depth=depth,
            out=out,
            shortened=shortened,
            max_value_length=max_value_length,
            redact_keys=redact_keys,
        )
        return

    # A dtype, an enum, a Path, a nested dataclass past the depth guard. Worth
    # its repr: "which tokenizer class" is a question a reader does ask, and the
    # alternative is the entry disappearing with nothing to say it was there.
    out[key] = _shorten(str(value), max_value_length, shortened)


def _flatten_sequence(
    value: Sequence[Any],
    *,
    prefix: str,
    depth: int,
    out: dict[str, Any],
    shortened: _Flag,
    max_value_length: int,
    redact_keys: frozenset,
) -> None:
    """Record a sequence as one attribute when OTel allows, else per element."""
    key = prefix.rstrip(".")
    if not value:
        return

    # OTel sequence attributes must be homogeneous, and bool is not int here.
    # Anything else -- a mixed list, a list of blocks -- is indexed one entry
    # per element below, which keeps each value typed and selectable instead of
    # collapsing the list into a repr nothing can query.
    types = {type(item) for item in value}
    if len(types) == 1 and isinstance(value[0], _SCALAR_TYPES):
        out[key] = [_shorten(item, max_value_length, shortened) for item in value]
        return

    if depth >= _MAX_DEPTH:
        out[key] = _shorten(str(value), max_value_length, shortened)
        return

    for index, item in enumerate(value):
        _flatten(
            item,
            prefix=f"{prefix}{index}.",
            depth=depth + 1,
            out=out,
            shortened=shortened,
            max_value_length=max_value_length,
            redact_keys=redact_keys,
        )


def _is_secret(key: str, redact_keys: frozenset) -> bool:
    """Whether *key*'s last path segment reads as a secret.

    Two rules: the segment is one of the bare names, or it contains one of
    *redact_keys*. A plural is covered either way -- ``secrets`` contains
    ``secret``, and ``tokens`` is as structural as ``token_ids``.
    """
    leaf = key.rsplit(".", 1)[-1].lower()
    if leaf in _BARE_SECRET_NAMES:
        return True
    return any(word in leaf for word in redact_keys)


def _shorten(value: Any, max_value_length: int, shortened: _Flag) -> Any:
    """Cap a string value's length, recording that the capture lost something."""
    if not isinstance(value, str) or len(value) <= max_value_length:
        return value
    shortened.set = True
    return value[:max_value_length]
