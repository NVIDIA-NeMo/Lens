#!/usr/bin/env python3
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

"""A small PyTorch training loop that emits the ``nv.dl.*`` training spans and events.

Every span name, event name and attribute key comes from ``nemo.lens.semconv``, so the
trace has the shape a semconv-conformant trainer emits: startup, a checkpoint load on
resume, and one ``nv.dl.training.iter_block`` root per pass of the training loop. Each
pass holds the ``nv.dl.training.iteration`` for its step, with forward/backward and
optimizer children, the pass's checkpoint finalize, and any checkpoint save or evaluation
the pass runs.

Checkpoints use PyTorch Distributed Checkpoint. By default they are asynchronous
(``torch.distributed.checkpoint.async_save``): the save spans cover only the part the
loop waits for, the write continues in the background, and a later pass's
``nv.dl.training.checkpoint.save.finalize`` reports the step once the write has
committed, as ``nv.dl.training.checkpoint.last_iteration_step``. A checkpoint is
recorded in ``<ckpt-dir>/latest`` only then, so a resume never loads a partial write.
``--sync-save`` writes inline instead.

Run it twice with the same ``--ckpt-dir``; the second run resumes from the last durable
checkpoint and trains on to its own ``--iterations``:

    python examples/pytorch-training/train.py --ckpt-dir /tmp/lens-ckpt --iterations 10
    python examples/pytorch-training/train.py --ckpt-dir /tmp/lens-ckpt --iterations 20

Spans are gated by span groups, laid out like Megatron's: ``example.job`` (startup and
the iter_block roots), ``example.train`` (iteration, forward/backward, optimizer step, and
the objective and numerics events on iteration), ``example.ckpt`` and ``example.eval``.
``NEMO_LENS_SPAN_GROUPS`` picks them with a preset, a group, or a comma-separated mix:
``default`` leaves out ``example.train``; ``per_step``, this example's default, emits
everything, as does ``all``.

Requires ``torch`` 2.3 or newer, which is not a Lens dependency.
"""

from __future__ import annotations

import argparse
import os
import warnings
from concurrent.futures import Future
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.distributed.checkpoint as dcp
from torch import nn
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict
from torch.utils.data import DataLoader, TensorDataset

from nemo.lens import NemoLensConfig, SpanRegistry, managed_span, setup_telemetry
from nemo.lens.resources import detect_gpu
from nemo.lens.semconv.attributes import (
    NV_DL_MEASUREMENT_DOMAIN,
    NV_DL_RANK,
    NV_DL_TRAINING_CHECKPOINT_LAST_ITERATION_STEP,
    NV_DL_TRAINING_CHECKPOINT_SOURCE_ITERATION,
    NV_DL_TRAINING_CHECKPOINT_SOURCE_PATH,
    NV_DL_TRAINING_CONSUMED_SAMPLES,
    NV_DL_TRAINING_EVALUATE_ITERATION,
    NV_DL_TRAINING_EVALUATE_ITERATION_COUNT,
    NV_DL_TRAINING_GLOBAL_BATCH_SIZE,
    NV_DL_TRAINING_ITERATION_IS_FIRST,
    NV_DL_TRAINING_ITERATION_SKIPPED,
    NV_DL_TRAINING_LEARNING_RATE,
    NV_DL_TRAINING_OBJECTIVE_NAME,
    NV_DL_TRAINING_OBJECTIVE_VALUE,
    NV_DL_TRAINING_OPTIMIZER_UPDATE_SUCCESSFUL,
    NV_DL_TRAINING_RESUME_ITERATION,
    NV_DL_TRAINING_STEP,
    NV_DL_WORLD_SIZE,
)
from nemo.lens.semconv.events import NV_DL_TRAINING_NUMERICS, NV_DL_TRAINING_OBJECTIVE
from nemo.lens.semconv.spans import (
    NV_DL_TRAINING_CHECKPOINT_EXPOSED_SAVE,
    NV_DL_TRAINING_CHECKPOINT_LOAD,
    NV_DL_TRAINING_CHECKPOINT_LOAD_IO_READ,
    NV_DL_TRAINING_CHECKPOINT_SAVE,
    NV_DL_TRAINING_CHECKPOINT_SAVE_FINALIZE,
    NV_DL_TRAINING_CHECKPOINT_SAVE_IO_WRITE,
    NV_DL_TRAINING_CHECKPOINT_SAVE_STATE_DICT,
    NV_DL_TRAINING_EVALUATE,
    NV_DL_TRAINING_EVALUATE_STEP,
    NV_DL_TRAINING_ITER_BLOCK,
    NV_DL_TRAINING_ITERATION,
    NV_DL_TRAINING_ITERATION_FORWARD_BACKWARD,
    NV_DL_TRAINING_ITERATION_OPTIMIZER_STEP,
    NV_DL_TRAINING_STARTUP,
    NV_DL_TRAINING_STARTUP_DATALOADER,
    NV_DL_TRAINING_STARTUP_MODEL_INIT,
)

# A single process with no process group, so DCP warns on every save and load that
# it is assuming one; and DCP's filesystem writer still calls the deprecated
# TypedStorage API. Neither is actionable from this example.
warnings.filterwarnings("ignore", message="torch.distributed is disabled", category=UserWarning)
warnings.filterwarnings("ignore", message="TypedStorage is deprecated", category=UserWarning)

SERVICE = "nv.dl.training"
LATEST_FILE = "latest"
OBJECTIVE = "lm loss"

# Span groups and presets, as Megatron's (megatron/core/telemetry/telemetry.py). A group
# only switches spans on or off; it is never exported, and the span names stay nv.dl.*.
JOB = "example.job"  # startup and the per-pass iter_block root
TRAIN = "example.train"  # iteration and its children; the events ride on iteration
CKPT = "example.ckpt"  # checkpoint load, save and finalize
EVAL = "example.eval"  # evaluation
GROUPS = frozenset([JOB, TRAIN, CKPT, EVAL])
# default leaves out the per-step spans, as Megatron's does; lens-monitor needs them to
# score goodput. There is no detail group, so no profiling preset: use "all".
PRESETS = {
    "default": frozenset([JOB, CKPT, EVAL]),
    "per_step": GROUPS,
}


class SimpleModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = nn.Sequential(nn.Linear(10, 20), nn.ReLU(), nn.Linear(20, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


@dataclass
class PendingSave:
    """A checkpoint whose write was handed off but is not known to have committed."""

    step: int
    future: Future


def _batches(loader: DataLoader):
    while True:
        yield from loader


def _checkpoint_dir(ckpt_dir: Path, step: int) -> Path:
    return ckpt_dir / f"iter_{step:07d}"


def latest_durable_step(ckpt_dir: Path) -> int | None:
    """The step recorded in ``<ckpt_dir>/latest``, or ``None`` before the first commit."""
    latest = Path(ckpt_dir) / LATEST_FILE
    return int(latest.read_text()) if latest.exists() else None


def _record_durable(ckpt_dir: Path, step: int) -> None:
    tmp = ckpt_dir / f"{LATEST_FILE}.tmp"
    tmp.write_text(str(step))
    os.replace(tmp, ckpt_dir / LATEST_FILE)


def _load_checkpoint(tracer, ckpt_dir: Path, step: int, model: nn.Module, optimizer) -> None:
    """Restore model and optimizer from the checkpoint written at ``step``."""
    path = _checkpoint_dir(ckpt_dir, step)
    with managed_span(
        CKPT,
        NV_DL_TRAINING_CHECKPOINT_LOAD,
        tracer=tracer,
        **{
            NV_DL_TRAINING_CHECKPOINT_SOURCE_ITERATION: step,
            NV_DL_TRAINING_CHECKPOINT_SOURCE_PATH: str(path),
            NV_DL_TRAINING_RESUME_ITERATION: step,
        },
    ):
        model_sd, optim_sd = get_state_dict(model, optimizer)
        state = {"model": model_sd, "optim": optim_sd}
        with managed_span(CKPT, NV_DL_TRAINING_CHECKPOINT_LOAD_IO_READ, tracer=tracer):
            dcp.load(state, checkpoint_id=path)
        set_state_dict(
            model, optimizer, model_state_dict=state["model"], optim_state_dict=state["optim"]
        )


def _save_checkpoint(
    tracer, ckpt_dir: Path, step: int, model: nn.Module, optimizer, *, sync: bool
) -> PendingSave:
    """Write, or hand off the write of, the checkpoint at ``step``.

    The spans cover only what the loop waits for. An asynchronous write is still running
    when this returns; ``_finalize`` reports it once it has committed.
    """
    with (
        managed_span(
            CKPT,
            NV_DL_TRAINING_CHECKPOINT_EXPOSED_SAVE,
            tracer=tracer,
            **{NV_DL_TRAINING_STEP: step},
        ),
        managed_span(
            CKPT, NV_DL_TRAINING_CHECKPOINT_SAVE, tracer=tracer, **{NV_DL_TRAINING_STEP: step}
        ),
    ):
        with managed_span(CKPT, NV_DL_TRAINING_CHECKPOINT_SAVE_STATE_DICT, tracer=tracer):
            model_sd, optim_sd = get_state_dict(model, optimizer)
            state = {"model": model_sd, "optim": optim_sd}
        path = _checkpoint_dir(ckpt_dir, step)
        with managed_span(CKPT, NV_DL_TRAINING_CHECKPOINT_SAVE_IO_WRITE, tracer=tracer):
            if sync:
                dcp.save(state, checkpoint_id=path)
                future = Future()
                future.set_result(None)
            else:
                # Returns once the state is staged; the write continues on a thread.
                future = dcp.async_save(state, checkpoint_id=path)
    return PendingSave(step, future)


def _finalize(
    tracer, ckpt_dir: Path, pending: PendingSave | None, step: int, *, block: bool
) -> PendingSave | None:
    """One pass's finalize: commit ``pending`` if its write is done, or wait when ``block``.

    Emitted on every pass, committed or not. Returns what is still pending.
    """
    with managed_span(
        CKPT, NV_DL_TRAINING_CHECKPOINT_SAVE_FINALIZE, tracer=tracer, **{NV_DL_TRAINING_STEP: step}
    ) as span:
        if pending is None or not (block or pending.future.done()):
            return pending
        pending.future.result()
        _record_durable(ckpt_dir, pending.step)
        if span is not None:
            span.set_attribute(NV_DL_TRAINING_CHECKPOINT_LAST_ITERATION_STEP, pending.step)
        return None


def _evaluate(tracer, model: nn.Module, batches, step: int, eval_iters: int) -> None:
    model.eval()
    with (
        managed_span(
            EVAL,
            NV_DL_TRAINING_EVALUATE,
            tracer=tracer,
            **{NV_DL_TRAINING_STEP: step, NV_DL_TRAINING_EVALUATE_ITERATION_COUNT: eval_iters},
        ),
        torch.no_grad(),
    ):
        for i in range(eval_iters):
            with managed_span(
                EVAL,
                NV_DL_TRAINING_EVALUATE_STEP,
                tracer=tracer,
                **{NV_DL_TRAINING_EVALUATE_ITERATION: i},
            ):
                x, y = next(batches)
                nn.functional.mse_loss(model(x), y)
    model.train()


def _train_iteration(
    tracer,
    model: nn.Module,
    optimizer,
    batches,
    step: int,
    first: bool,
    log_interval: int,
    micro_batch_size: int,
) -> None:
    """One training iteration, with its objective and periodic numerics events."""
    with managed_span(
        TRAIN,
        NV_DL_TRAINING_ITERATION,
        tracer=tracer,
        **{
            NV_DL_TRAINING_STEP: step,
            NV_DL_TRAINING_ITERATION_IS_FIRST: first,
            NV_DL_TRAINING_ITERATION_SKIPPED: False,
        },
    ) as iteration:
        with managed_span(TRAIN, NV_DL_TRAINING_ITERATION_FORWARD_BACKWARD, tracer=tracer):
            x, y = next(batches)
            loss = nn.functional.mse_loss(model(x), y)
            optimizer.zero_grad()
            loss.backward()
        with managed_span(
            TRAIN, NV_DL_TRAINING_ITERATION_OPTIMIZER_STEP, tracer=tracer
        ) as opt_span:
            optimizer.step()
            if opt_span is not None:
                opt_span.set_attribute(NV_DL_TRAINING_OPTIMIZER_UPDATE_SUCCESSFUL, True)

        # The events ride on the iteration span, so without example.train there are none.
        if iteration is None:
            return
        iteration.add_event(
            NV_DL_TRAINING_OBJECTIVE,
            {
                NV_DL_TRAINING_STEP: step,
                NV_DL_TRAINING_OBJECTIVE_NAME: OBJECTIVE,
                NV_DL_TRAINING_OBJECTIVE_VALUE: loss.detach().item(),
                NV_DL_MEASUREMENT_DOMAIN: "local",
            },
        )
        if step % log_interval == 0:
            iteration.add_event(
                NV_DL_TRAINING_NUMERICS,
                {
                    NV_DL_TRAINING_STEP: step,
                    NV_DL_TRAINING_LEARNING_RATE: optimizer.param_groups[0]["lr"],
                    NV_DL_TRAINING_GLOBAL_BATCH_SIZE: micro_batch_size,
                    NV_DL_TRAINING_CONSUMED_SAMPLES: step * micro_batch_size,
                    NV_DL_MEASUREMENT_DOMAIN: "local",
                },
            )


def run_training(
    tracer,
    *,
    ckpt_dir: Path,
    iterations: int = 20,
    save_interval: int = 5,
    eval_interval: int = 10,
    eval_iters: int = 2,
    log_interval: int = 5,
    micro_batch_size: int = 4,
    lr: float = 1e-3,
    sync_save: bool = False,
    drain_at_exit: bool = True,
) -> int:
    """Train until step ``iterations``, emitting semconv spans on ``tracer``.

    Resumes from the last durable checkpoint in ``ckpt_dir``. With ``drain_at_exit=False``
    the run returns without waiting for its last write, as a job killed mid-write would:
    that checkpoint is never reported durable and a resume does not load it.
    Returns the final step.
    """
    torch.manual_seed(0)
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    with managed_span(JOB, NV_DL_TRAINING_STARTUP, tracer=tracer):
        with managed_span(JOB, NV_DL_TRAINING_STARTUP_MODEL_INIT, tracer=tracer):
            model = SimpleModel()
            optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        with managed_span(JOB, NV_DL_TRAINING_STARTUP_DATALOADER, tracer=tracer):
            dataset = TensorDataset(torch.randn(1000, 10), torch.randn(1000, 1))
            batches = _batches(DataLoader(dataset, batch_size=micro_batch_size, shuffle=True))

    step = latest_durable_step(ckpt_dir) or 0
    if step:
        _load_checkpoint(tracer, ckpt_dir, step, model, optimizer)
    pending = None
    first = True
    model.train()

    while step < iterations:
        step += 1
        with managed_span(
            JOB, NV_DL_TRAINING_ITER_BLOCK, tracer=tracer, **{NV_DL_TRAINING_STEP: step}
        ):
            _train_iteration(
                tracer, model, optimizer, batches, step, first, log_interval, micro_batch_size
            )
            first = False

            save_due = step % save_interval == 0 or step == iterations
            # A new save waits for the previous write, so one is in flight at a time.
            pending = _finalize(tracer, ckpt_dir, pending, step, block=save_due)
            if save_due:
                pending = _save_checkpoint(tracer, ckpt_dir, step, model, optimizer, sync=sync_save)

            if eval_interval and step % eval_interval == 0:
                _evaluate(tracer, model, batches, step, eval_iters)

    # After the last pass, so this finalize is a root of its own.
    if pending is not None and drain_at_exit:
        _finalize(tracer, ckpt_dir, pending, step, block=True)
    return step


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ckpt-dir", type=Path, default=Path("lens-example-ckpt"))
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--save-interval", type=int, default=5)
    parser.add_argument("--eval-interval", type=int, default=10)
    parser.add_argument("--sync-save", action="store_true", help="write checkpoints inline")
    args = parser.parse_args()

    config = NemoLensConfig(
        enabled=True,
        service_name=SERVICE,
        traces_enabled=True,
        metrics_enabled=False,
        logs_enabled=False,
        exporter="otlp" if os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT") else "console",
        # Resolved against GROUPS and PRESETS. per_step by default, so a plain run emits
        # the iteration spans lens-monitor scores goodput from.
        span_groups=os.environ.get("NEMO_LENS_SPAN_GROUPS", "per_step"),
    )
    # Registered before setup_telemetry, which resolves span_groups against the registry.
    SpanRegistry.register("example", GROUPS, PRESETS)
    # One process, so it is rank 0 of 1.
    handle = setup_telemetry(
        config,
        resource_attributes={NV_DL_RANK: 0, NV_DL_WORLD_SIZE: 1, **detect_gpu(local_rank=0)},
    )
    try:
        run_training(
            handle.tracer,
            ckpt_dir=args.ckpt_dir,
            iterations=args.iterations,
            save_interval=args.save_interval,
            eval_interval=args.eval_interval,
            sync_save=args.sync_save,
        )
    finally:
        handle.shutdown()


if __name__ == "__main__":
    main()
