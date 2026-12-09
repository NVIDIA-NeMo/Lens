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

"""A small PyTorch training loop instrumented with OneLogger callbacks.

This is the "before" of the OneLogger-to-Lens migration example: the dummy workload
from one-logger-utils (``examples/example_code_pytorch.py``), which calls every
``OneLoggerUtils`` lifecycle callback around a toy model. ``../after/train.py`` is the
same file after the ``lens-migrate-onelogger`` skill added Lens spans next to the calls.

Adapted from the original so that it runs anywhere and exercises every timer:

- epochs, dataset size, save interval and checkpoint directory are command-line
  arguments, so a run takes seconds;
- a validation pass runs at the end of each epoch, as in one-logger-utils'
  ``pytorch_example.md``;
- the config names ``app_tag`` and ``app_tag_run_name``, which ``OneLoggerUtils`` requires;
- when ``one_logger_utils`` is not installed, a stand-in records each callback instead
  of sending it, so the example needs no OneLogger package;
- the training code is in ``train()``, which returns the model and the callbacks object
  so a test can compare runs.

    python examples/onelogger-migration/before/train.py --ckpt-dir /tmp/onelogger-example

Requires ``torch``, which is not a Lens dependency.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

try:
    from one_logger_utils.core import OneLoggerUtils
except ImportError:

    class OneLoggerUtils:
        """Stand-in for ``one_logger_utils`` that records each callback it is sent."""

        def __init__(self, config):
            self.config = config
            self.calls = []

        def __getattr__(self, name):
            if not name.startswith("on_"):
                raise AttributeError(name)

            def callback(**kwargs):
                self.calls.append((name, kwargs))

            return callback


class SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(nn.Linear(10, 20), nn.ReLU(), nn.Linear(20, 1))

    def forward(self, x):
        return self.model(x)


def train(args):
    torch.manual_seed(0)
    args.ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Training Configuration
    micro_batch_size = 4
    num_devices = 8
    global_batch_size = num_devices * micro_batch_size
    train_iterations_target = 1000
    train_samples_target = 32000
    log_every_n_train_iterations = 10

    # 1. Create OneLoggerUtils configuration
    one_logger_callback_config = {
        # Basic Configuration
        "enable_for_current_rank": os.environ.get("RANK", "0") == "0",  # Log on rank 0 only
        "one_logger_async": False,  # Set to True if you are already using wandb to log metrics
        "one_logger_project": "example_project",  # Project name
        # Logging Configuration
        "log_every_n_train_iterations": log_every_n_train_iterations,
        "app_tag": "onelogger-migration-example",
        "app_tag_run_name": "onelogger-migration-example",
        "app_tag_run_version": "1.0.0",  # Version of the model/application
        "summary_data_schema_version": "1.0.0",  # Data schema version
        "app_run_type": "training",  # Type of job
        # Training Configuration
        "world_size": int(os.environ.get("WORLD_SIZE", 1)),  # Number of processes
        "global_batch_size": global_batch_size,  # Total batch size across all devices
        "batch_size": global_batch_size,  # Batch size per iteration
        "micro_batch_size": micro_batch_size,  # Batch size per device
        # Training Targets
        "train_iterations_target": train_iterations_target,
        "train_samples_target": train_samples_target,
        # Feature Flags
        "is_train_iterations_enabled": True,
        "is_baseline_run": False,
        "is_test_iterations_enabled": False,
        "is_validation_iterations_enabled": True,
        "is_save_checkpoint_enabled": True,
        "is_log_throughput_enabled": False,
        # Checkpoint Configuration
        "save_checkpoint_strategy": "sync",  # Synchronous checkpoint saving
    }

    # 2. Initialize OneLoggerUtils
    one_logger_callbacks = OneLoggerUtils(one_logger_callback_config)
    one_logger_callbacks.on_app_start(app_start_time=int(time.time() * 1000))

    # 3. Model initialization
    one_logger_callbacks.on_model_init_start()
    model = SimpleModel()
    one_logger_callbacks.on_model_init_end()

    # 4. Load checkpoint if needed
    pretrained = args.ckpt_dir / "pretrained.ckpt"
    if pretrained.exists():
        one_logger_callbacks.on_load_checkpoint_start()
        model.load_state_dict(torch.load(pretrained))
        one_logger_callbacks.on_load_checkpoint_end()

    # 5. Create dataset and dataloader
    one_logger_callbacks.on_dataloader_init_start()
    train_dataset = TensorDataset(torch.randn(args.samples, 10), torch.randn(args.samples, 1))
    train_loader = DataLoader(train_dataset, batch_size=micro_batch_size, shuffle=True)
    val_dataset = TensorDataset(torch.randn(16, 10), torch.randn(16, 1))
    val_loader = DataLoader(val_dataset, batch_size=micro_batch_size)
    one_logger_callbacks.on_dataloader_init_end()

    # 6. Initialize optimizer
    one_logger_callbacks.on_optimizer_init_start()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    one_logger_callbacks.on_optimizer_init_end()

    # 7. Start training
    one_logger_callbacks.on_train_start(train_iterations_start=0, train_samples_start=0)

    # Training loop
    model.train()
    global_step = 0
    for _epoch in range(args.epochs):
        train_iter = iter(train_loader)
        for _batch_idx in range(len(train_loader)):
            # Measure data loading time
            one_logger_callbacks.on_data_loading_start()
            x, y = next(train_iter)
            one_logger_callbacks.on_data_loading_end()

            one_logger_callbacks.on_train_batch_start()

            # Forward pass
            y_pred = model(x)
            loss = nn.functional.mse_loss(y_pred, y)

            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            one_logger_callbacks.on_train_batch_end()
            global_step += 1

            # Save checkpoint periodically
            if global_step % args.save_interval == 0:
                one_logger_callbacks.on_save_checkpoint_start(global_step=global_step)
                torch.save(
                    model.state_dict(), args.ckpt_dir / f"checkpoint_step_{global_step}.ckpt"
                )
                one_logger_callbacks.on_save_checkpoint_success(global_step=global_step)
                one_logger_callbacks.on_save_checkpoint_end(global_step=global_step)

        # Validation
        one_logger_callbacks.on_validation_start()
        model.eval()
        with torch.no_grad():
            for x, y in val_loader:
                one_logger_callbacks.on_validation_batch_start()
                nn.functional.mse_loss(model(x), y)
                one_logger_callbacks.on_validation_batch_end()
        model.train()
        one_logger_callbacks.on_validation_end()

    # 8. End training
    one_logger_callbacks.on_train_end()

    # 9. Clean up
    one_logger_callbacks.on_app_end()
    return model, one_logger_callbacks


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ckpt-dir", type=Path, default=Path("onelogger-example-ckpt"))
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--samples", type=int, default=80, help="training samples per epoch")
    parser.add_argument("--save-interval", type=int, default=10, help="steps between saves")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
