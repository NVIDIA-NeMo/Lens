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

"""Trainer entry point. Timing goes to OneLogger, including one timer of our own."""

from one_logger_utils import OneLoggerUtils


class TrainerOneLogger(OneLoggerUtils):
    """OneLoggerUtils plus the environment-setup timer our launcher needs."""

    def on_env_setup_start(self):
        self._on_start("env_setup")

    def on_env_setup_end(self):
        self._on_end("env_setup")


def prepare_environment(config):
    """Mount datasets and warm the container cache before any model code runs."""
    return dict(config)


def build_model(config):
    return {"layers": config.get("layers", 2)}


def main(config):
    callbacks = TrainerOneLogger({"enable_for_current_rank": True, "world_size": 1})
    callbacks.on_app_start()

    callbacks.on_env_setup_start()
    environment = prepare_environment(config)
    callbacks.on_env_setup_end()

    callbacks.on_model_init_start()
    model = build_model(environment)
    callbacks.on_model_init_end()

    callbacks.on_app_end()
    return model
