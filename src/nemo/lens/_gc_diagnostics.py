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

"""Bounded cyclic-GC observations; never export from a collector callback."""

from __future__ import annotations

import gc
import logging
import os
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING

from opentelemetry.metrics import Meter

from nemo.lens.semconv import NEMO_GC_GENERATION

if TYPE_CHECKING:
    from nemo.lens.config import NemoLensConfig

_logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _Collection:
    generation: int
    wall_seconds: float
    cpu_seconds: float
    stack: tuple[tuple[str, int, str], ...]


class _GCDiagnostics:
    """Owned by one TelemetryHandle, with no strong references to user frames.

    Fixed-size generation totals retain every completed collection. A bounded
    queue retains duration samples and optional slow-collection stacks. Queue
    overflow drops oldest samples, not totals, and is reported explicitly.
    """

    def __init__(self, meter: Meter, config: NemoLensConfig) -> None:
        self._pid = os.getpid()
        self._slow = config.gc_slow_collection_seconds
        self._depth = config.gc_stack_depth
        self._capacity = config.gc_buffer_size
        self._interval = config.gc_poll_interval_seconds
        # A collection can start while the reporting thread allocates under
        # this lock; a non-reentrant lock would deadlock that same thread.
        self._lock = threading.RLock()
        self._starts: dict[tuple[int, int], tuple[int, int]] = {}
        self._totals = [[0.0] * 5 for _ in range(3)]
        self._reported = [[0.0] * 5 for _ in range(3)]
        self._pending: deque[_Collection] = deque(maxlen=self._capacity)
        self._dropped = 0
        self._closed = False
        self._stop = threading.Event()
        self._counters = [
            meter.create_counter(name, unit=unit, description=description)
            for name, unit, description in (
                (
                    "runtime.python.gc.collections",
                    "{collection}",
                    "Completed cyclic GC collections.",
                ),
                ("runtime.python.gc.wall_time", "s", "Wall time in cyclic GC callbacks."),
                ("runtime.python.gc.cpu_time", "s", "Collecting-thread CPU time in cyclic GC."),
                ("runtime.python.gc.collected", "{object}", "Objects collected by cyclic GC."),
                (
                    "runtime.python.gc.uncollectable",
                    "{object}",
                    "Uncollectable objects reported by GC.",
                ),
            )
        ]
        self._duration = meter.create_histogram(
            "runtime.python.gc.duration",
            unit="s",
            description="Collection wall durations; bounded samples, see dropped_samples.",
        )
        self._dropped_counter = meter.create_counter(
            "runtime.python.gc.dropped_samples",
            unit="{collection}",
            description="Duration/stack samples dropped; generation totals remain complete.",
        )
        self._thread = threading.Thread(target=self._run, name="nemo-lens-gc", daemon=True)

    def start(self) -> None:
        gc.callbacks.append(self._callback)
        try:
            self._thread.start()
        except RuntimeError:
            gc.callbacks.remove(self._callback)
            raise

    def _stack(self) -> tuple[tuple[str, int, str], ...]:
        if not self._depth:
            return ()
        frame = sys._getframe(2)
        try:
            result = []
            for _ in range(self._depth):
                if frame is None:
                    break
                result.append((frame.f_code.co_filename, frame.f_lineno, frame.f_code.co_name))
                frame = frame.f_back
            return tuple(result)
        finally:
            del frame

    def _callback(self, phase: str, info: dict[str, int]) -> None:
        # Forked children inherit callbacks but not the reporter thread.
        if os.getpid() != self._pid:
            return
        generation = info["generation"]
        if generation not in (0, 1, 2):
            return
        key = (threading.get_ident(), generation)
        wall, cpu = time.perf_counter_ns(), time.thread_time_ns()
        with self._lock:
            if self._closed:
                return
            if phase == "start":
                self._starts[key] = (wall, cpu)
                return
            if phase != "stop":
                return
            started = self._starts.pop(key, None)
            if started is None:
                return
            elapsed = (wall - started[0]) / 1e9
            cpu_seconds = (cpu - started[1]) / 1e9
            totals = self._totals[generation]
            totals[0] += 1
            totals[1] += elapsed
            totals[2] += cpu_seconds
            totals[3] += info["collected"]
            totals[4] += info["uncollectable"]
            if len(self._pending) == self._capacity:
                self._dropped += 1
            self._pending.append(
                _Collection(
                    generation,
                    elapsed,
                    cpu_seconds,
                    self._stack() if elapsed >= self._slow else (),
                )
            )

    def _flush(self) -> None:
        replacement: deque[_Collection] = deque(maxlen=self._capacity)
        with self._lock:
            pending, self._pending = self._pending, replacement
            totals = [values.copy() for values in self._totals]
            dropped, self._dropped = self._dropped, 0
        # No metric, logging, formatting or exporter work runs in the callback
        # or while holding its lock.
        for generation, values in enumerate(totals):
            attributes = {NEMO_GC_GENERATION: generation}
            for index, (instrument, value) in enumerate(zip(self._counters, values, strict=True)):
                delta = value - self._reported[generation][index]
                if delta:
                    instrument.add(delta, attributes=attributes)
                    # If a later instrument fails, do not re-emit successful
                    # counter deltas on the next reporting pass.
                    self._reported[generation][index] = value
        if dropped:
            self._dropped_counter.add(dropped)
        for collection in pending:
            self._duration.record(
                collection.wall_seconds,
                attributes={NEMO_GC_GENERATION: collection.generation},
            )
            if collection.wall_seconds >= self._slow:
                _logger.warning(
                    "Slow cyclic GC: generation=%d wall_s=%.6f thread_cpu_s=%.6f trigger=%s",
                    collection.generation,
                    collection.wall_seconds,
                    collection.cpu_seconds,
                    collection.stack,
                )

    def _run(self) -> None:
        while not self._stop.wait(self._interval):
            try:
                self._flush()
            except Exception:
                # Diagnostics must not take down a process or lose its reporter
                # permanently because an instrumentation backend failed.
                _logger.exception("Failed to report cyclic GC diagnostics")

    def close(self, timeout_ms: int = 5000) -> None:
        if os.getpid() != self._pid:
            return
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._starts.clear()
        if self._callback in gc.callbacks:
            gc.callbacks.remove(self._callback)
        self._stop.set()
        if self._thread.ident is not None:
            self._thread.join(timeout=timeout_ms / 1000)
        if self._thread.is_alive():
            _logger.warning("GC diagnostics reporter did not stop within the shutdown budget")
            return
        self._flush()
