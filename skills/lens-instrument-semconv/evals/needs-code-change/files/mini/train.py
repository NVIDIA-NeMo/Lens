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

"""A minimal pre-training loop whose model does a whole update in one call.

``Model.fit_batch`` runs the forward pass, the backward pass and the optimizer step and
returns the loss. The loop is instrumented down to the iteration; the two phases inside
it are not, because one call holds both.

    python mini/train.py --steps 20
"""

from __future__ import annotations

import argparse
import random

import telemetry


class Model:
    """Least squares on one weight: ``y = w * x``."""

    def __init__(self) -> None:
        self.weight = 0.0

    def fit_batch(self, batch: list[tuple[float, float]], learning_rate: float) -> float:
        # forward
        errors = [self.weight * x - y for x, y in batch]
        loss = sum(error * error for error in errors) / len(batch)
        # backward
        gradient = sum(2 * error * x for error, (x, _) in zip(errors, batch, strict=True))
        gradient /= len(batch)
        # optimizer step
        self.weight -= learning_rate * gradient
        return loss


def make_batch(rng: random.Random, size: int) -> list[tuple[float, float]]:
    xs = [rng.uniform(-1.0, 1.0) for _ in range(size)]
    return [(x, 3.0 * x) for x in xs]


def train(args: argparse.Namespace) -> Model:
    rng = random.Random(args.seed)
    with telemetry.startup_span(), telemetry.model_init_span():
        model = Model()
    for step in range(1, args.steps + 1):
        with telemetry.loop_pass_span(step), telemetry.iteration_span(step, is_first=step == 1):
            batch = make_batch(rng, args.batch_size)
            loss = model.fit_batch(batch, args.learning_rate)
        if step % 10 == 0:
            print(f"step {step}: loss {loss:.6f}")
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    telemetry.setup(service_name="mini")
    try:
        train(parser.parse_args())
    finally:
        telemetry.shutdown()


if __name__ == "__main__":
    main()
