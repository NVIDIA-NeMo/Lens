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

"""Telemetry shim for eval_service: the only module that imports nemo.lens."""

from contextlib import contextmanager

try:
    from nemo.lens import SpanRegistry, managed_span
    from nemo.lens.semconv import attributes as _attr
    from nemo.lens.semconv import spans as _span

    _AVAILABLE = True
except ModuleNotFoundError:
    _AVAILABLE = False

EVAL = "eval_service.eval"

if _AVAILABLE:
    SpanRegistry.register("eval_service", groups={EVAL}, presets={"default": {EVAL}})


@contextmanager
def evaluate_span(step):
    """Span around one evaluation pass."""
    if not _AVAILABLE:
        yield None
        return
    with managed_span(EVAL, _span.NV_DL_TRAINING_EVALUATE) as span:
        if span:
            span.set_attribute(_attr.NV_DL_TRAINING_STEP, step)
        yield span
