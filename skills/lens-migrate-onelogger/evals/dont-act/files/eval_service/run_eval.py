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

"""Scores a checkpoint on a held-out set. Timing goes through the telemetry shim."""

import logging

import telemetry

logger = logging.getLogger(__name__)


def score(batches, step):
    """Return the mean score over ``batches`` for the checkpoint taken at ``step``."""
    total = 0.0
    count = 0
    with telemetry.evaluate_span(step):
        for batch in batches:
            total += sum(batch) / len(batch)
            count += 1
    mean = total / max(count, 1)
    logger.info("step %d: mean score %.4f over %d batches", step, mean, count)
    return mean
