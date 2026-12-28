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

"""Unit tests for Python logging bridge setup."""

import logging
import sys
import types

import pytest

from nemo.lens.logging_bridge import setup_logging_bridge

INSTRUMENTATION_HANDLER_MODULE = "opentelemetry.instrumentation.logging.handler"


class _FakeLoggerProvider:
    """Stand-in for the SDK ``LoggerProvider`` the bridge checks against."""


class _FakeInstrumentationLoggingHandler(logging.Handler):
    """Mirrors the opentelemetry-instrumentation-logging ``LoggingHandler`` signature."""

    def __init__(self, logger_provider, log_code_attributes=False):
        super().__init__()
        self.logger_provider = logger_provider
        self.log_code_attributes = log_code_attributes


class _FakeSdkLoggingHandler(logging.Handler):
    """Mirrors the ``LoggingHandler`` signature of opentelemetry-sdk before 1.46."""

    def __init__(self, logger_provider):
        super().__init__()
        self.logger_provider = logger_provider


def _install_fake_logs(monkeypatch, provider, sdk_handler=None, instrumentation_handler=None):
    """Install fake OTel logs modules so the bridge resolves ``provider``.

    Args:
        monkeypatch: The pytest ``monkeypatch`` fixture.
        provider: Object the fake ``get_logger_provider`` returns.
        sdk_handler: ``LoggingHandler`` exported by ``opentelemetry.sdk._logs``,
            or ``None`` to mimic opentelemetry-sdk 1.46+, which has none.
        instrumentation_handler: ``LoggingHandler`` exported by
            opentelemetry-instrumentation-logging, or ``None`` to mimic the
            package being absent.
    """
    logs_module = types.ModuleType("opentelemetry._logs")
    logs_module.get_logger_provider = lambda: provider
    sdk_logs_module = types.ModuleType("opentelemetry.sdk._logs")
    sdk_logs_module.LoggerProvider = _FakeLoggerProvider
    if sdk_handler is not None:
        sdk_logs_module.LoggingHandler = sdk_handler
    handler_module = None
    if instrumentation_handler is not None:
        handler_module = types.ModuleType(INSTRUMENTATION_HANDLER_MODULE)
        handler_module.LoggingHandler = instrumentation_handler
    monkeypatch.setitem(sys.modules, logs_module.__name__, logs_module)
    monkeypatch.setitem(sys.modules, sdk_logs_module.__name__, sdk_logs_module)
    monkeypatch.setitem(sys.modules, INSTRUMENTATION_HANDLER_MODULE, handler_module)


@pytest.fixture
def bridged_logger():
    """Yield a handler-free logger and drop any handlers the test attached."""
    logger = logging.getLogger("nemo.lens.test.logging_bridge")
    logger.handlers.clear()
    yield logger
    logger.handlers.clear()


def test_setup_logging_bridge_prefers_instrumentation_logging_handler(monkeypatch, bridged_logger):
    """Verify the bridge uses the instrumentation package's handler with code attributes."""
    provider = _FakeLoggerProvider()
    _install_fake_logs(
        monkeypatch,
        provider,
        sdk_handler=_FakeSdkLoggingHandler,
        instrumentation_handler=_FakeInstrumentationLoggingHandler,
    )

    setup_logging_bridge(bridged_logger.name, level=logging.WARNING)

    (handler,) = bridged_logger.handlers
    assert isinstance(handler, _FakeInstrumentationLoggingHandler)
    assert handler.level == logging.WARNING
    assert handler.logger_provider is provider
    assert handler.log_code_attributes is True


def test_setup_logging_bridge_falls_back_to_sdk_logging_handler(monkeypatch, bridged_logger):
    """Verify SDKs before 1.46 use their own handler when the instrumentation package is absent."""
    provider = _FakeLoggerProvider()
    _install_fake_logs(monkeypatch, provider, sdk_handler=_FakeSdkLoggingHandler)

    setup_logging_bridge(bridged_logger.name, level=logging.WARNING)

    (handler,) = bridged_logger.handlers
    assert isinstance(handler, _FakeSdkLoggingHandler)
    assert handler.level == logging.WARNING
    assert handler.logger_provider is provider


def test_setup_logging_bridge_warns_without_logging_handler(monkeypatch, bridged_logger, caplog):
    """An active SDK without either handler should get one actionable warning."""
    _install_fake_logs(monkeypatch, _FakeLoggerProvider())

    with caplog.at_level(logging.WARNING, logger="nemo.lens.logging_bridge"):
        setup_logging_bridge(bridged_logger.name)

    assert bridged_logger.handlers == []
    (warning,) = caplog.records
    assert warning.levelno == logging.WARNING
    assert "opentelemetry-instrumentation-logging" in warning.getMessage()


def test_setup_logging_bridge_stays_quiet_without_sdk(monkeypatch, bridged_logger, caplog):
    """The SDK is optional when the application only installs the API."""
    _install_fake_logs(monkeypatch, _FakeLoggerProvider())
    monkeypatch.setitem(sys.modules, "opentelemetry.sdk._logs", None)

    with caplog.at_level(logging.WARNING, logger="nemo.lens.logging_bridge"):
        setup_logging_bridge(bridged_logger.name)

    assert bridged_logger.handlers == []
    assert not caplog.records


def test_setup_logging_bridge_skips_non_sdk_provider(monkeypatch, bridged_logger):
    """Verify non-SDK logger providers are ignored without adding handlers."""
    _install_fake_logs(
        monkeypatch,
        object(),
        sdk_handler=_FakeSdkLoggingHandler,
        instrumentation_handler=_FakeInstrumentationLoggingHandler,
    )

    setup_logging_bridge(bridged_logger.name)

    assert bridged_logger.handlers == []
