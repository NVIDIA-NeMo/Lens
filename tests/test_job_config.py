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

"""Unit tests for the one-shot job-config span event."""

import logging
from enum import Enum
from pathlib import Path

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor

from nemo.lens.job_config import (
    DEFAULT_MAX_ATTRIBUTES_PER_EVENT,
    JOB_CONFIG_EVENT_NAME,
    emit_job_config_event,
)
from nemo.lens.semconv import (
    NV_DL_JOB_CONFIG_CAPTURED_COUNT,
    NV_DL_JOB_CONFIG_DROPPED_COUNT,
    NV_DL_JOB_CONFIG_TRUNCATED,
)
from tests.conftest import InMemorySpanExporter

PREFIX = f"{JOB_CONFIG_EVENT_NAME}."


@pytest.fixture
def tracer_and_exporter():
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    trace.set_tracer_provider(provider)
    yield trace.get_tracer("test"), exporter
    provider.shutdown()


def only_event(exporter, span_name=None):
    """Return the single job-config event recorded, with its span."""
    spans = [s for s in exporter.get_finished_spans() if s.name == span_name or span_name is None]
    events = [(span, event) for span in spans for event in span.events]
    assert len(events) == 1, events
    span, event = events[0]
    assert event.name == JOB_CONFIG_EVENT_NAME
    return span, dict(event.attributes)


class TestTargetSpan:
    def test_records_on_the_current_span(self, tracer_and_exporter):
        tracer, exporter = tracer_and_exporter
        with tracer.start_as_current_span("rl.grpo.job"):
            assert emit_job_config_event({"algorithm": "grpo"}) is True

        span, attributes = only_event(exporter)
        assert span.name == "rl.grpo.job"
        assert attributes[f"{PREFIX}algorithm"] == "grpo"

    def test_explicit_span_wins_over_the_current_one(self, tracer_and_exporter):
        tracer, exporter = tracer_and_exporter
        target = tracer.start_span("job")
        with tracer.start_as_current_span("setup"):
            assert emit_job_config_event({"algorithm": "sft"}, span=target) is True
        target.end()

        span, _attributes = only_event(exporter)
        assert span.name == "job"

    def test_opens_its_own_span_when_nothing_is_recording(self, tracer_and_exporter):
        _tracer, exporter = tracer_and_exporter
        assert emit_job_config_event({"algorithm": "dpo"}) is True

        span, attributes = only_event(exporter)
        assert span.name == JOB_CONFIG_EVENT_NAME
        assert span.parent is None
        assert attributes[f"{PREFIX}algorithm"] == "dpo"

    def test_falls_back_when_the_supplied_span_is_not_recording(self, tracer_and_exporter):
        tracer, exporter = tracer_and_exporter
        ended = tracer.start_span("job")
        ended.end()

        assert emit_job_config_event({"algorithm": "rm"}, span=ended) is True

        span, _attributes = only_event(exporter, span_name=JOB_CONFIG_EVENT_NAME)
        assert span.name == JOB_CONFIG_EVENT_NAME


class TestOnlyOnce:
    def test_the_second_call_records_nothing(self, tracer_and_exporter):
        tracer, exporter = tracer_and_exporter
        with tracer.start_as_current_span("job"):
            assert emit_job_config_event({"first": True}) is True
            assert emit_job_config_event({"second": True}) is False

        _span, attributes = only_event(exporter)
        assert f"{PREFIX}first" in attributes
        assert f"{PREFIX}second" not in attributes


class TestFlattening:
    def test_nested_mappings_become_dotted_keys(self, tracer_and_exporter):
        tracer, exporter = tracer_and_exporter
        with tracer.start_as_current_span("job"):
            emit_job_config_event({"policy": {"megatron_cfg": {"tensor_model_parallel_size": 4}}})

        _span, attributes = only_event(exporter)
        assert attributes[f"{PREFIX}policy.megatron_cfg.tensor_model_parallel_size"] == 4

    def test_scalars_keep_their_type(self, tracer_and_exporter):
        tracer, exporter = tracer_and_exporter
        with tracer.start_as_current_span("job"):
            emit_job_config_event({"enabled": True, "steps": 100, "lr": 0.001, "model": "llama-3"})

        _span, attributes = only_event(exporter)
        assert attributes[f"{PREFIX}enabled"] is True
        assert attributes[f"{PREFIX}steps"] == 100
        assert attributes[f"{PREFIX}lr"] == pytest.approx(0.001)
        assert attributes[f"{PREFIX}model"] == "llama-3"

    def test_none_is_omitted_rather_than_recorded(self, tracer_and_exporter):
        tracer, exporter = tracer_and_exporter
        with tracer.start_as_current_span("job"):
            emit_job_config_event({"unset": None, "set": 1})

        _span, attributes = only_event(exporter)
        assert f"{PREFIX}unset" not in attributes
        assert attributes[NV_DL_JOB_CONFIG_CAPTURED_COUNT] == 1

    def test_homogeneous_scalar_sequences_stay_sequences(self, tracer_and_exporter):
        tracer, exporter = tracer_and_exporter
        with tracer.start_as_current_span("job"):
            emit_job_config_event({"datasets": ["math", "code"], "weights": [1, 2]})

        _span, attributes = only_event(exporter)
        assert attributes[f"{PREFIX}datasets"] == ("math", "code")
        assert attributes[f"{PREFIX}weights"] == (1, 2)

    def test_mixed_sequences_are_indexed_rather_than_stringified(self, tracer_and_exporter):
        """OTel rejects a heterogeneous sequence; indexing keeps each value typed."""
        tracer, exporter = tracer_and_exporter
        with tracer.start_as_current_span("job"):
            emit_job_config_event({"blend": [1, "math"]})

        _span, attributes = only_event(exporter)
        assert attributes[f"{PREFIX}blend.0"] == 1
        assert attributes[f"{PREFIX}blend.1"] == "math"

    def test_sequences_of_mappings_are_indexed(self, tracer_and_exporter):
        tracer, exporter = tracer_and_exporter
        with tracer.start_as_current_span("job"):
            emit_job_config_event({"envs": [{"name": "math"}, {"name": "code"}]})

        _span, attributes = only_event(exporter)
        assert attributes[f"{PREFIX}envs.0.name"] == "math"
        assert attributes[f"{PREFIX}envs.1.name"] == "code"

    def test_empty_containers_record_nothing(self, tracer_and_exporter):
        tracer, exporter = tracer_and_exporter
        with tracer.start_as_current_span("job"):
            emit_job_config_event({"envs": [], "logger": {}, "steps": 1})

        _span, attributes = only_event(exporter)
        assert attributes[NV_DL_JOB_CONFIG_CAPTURED_COUNT] == 1

    def test_unsupported_values_travel_as_their_repr(self, tracer_and_exporter):
        """A dtype or a Path answers a real question; dropping it answers none."""

        class Precision(Enum):
            BF16 = "bf16"

        tracer, exporter = tracer_and_exporter
        with tracer.start_as_current_span("job"):
            emit_job_config_event({"precision": Precision.BF16, "data": Path("/data/train")})

        _span, attributes = only_event(exporter)
        assert attributes[f"{PREFIX}precision"] == "Precision.BF16"
        assert attributes[f"{PREFIX}data"] == "/data/train"

    def test_a_self_referential_config_terminates(self, tracer_and_exporter):
        tracer, exporter = tracer_and_exporter
        config: dict = {"name": "loop"}
        config["self"] = config

        with tracer.start_as_current_span("job"):
            assert emit_job_config_event(config) is True

        _span, attributes = only_event(exporter)
        assert attributes[f"{PREFIX}name"] == "loop"

    def test_a_self_referential_sequence_terminates(self, tracer_and_exporter):
        """The depth guard has to hold for lists too, not just mappings."""
        tracer, exporter = tracer_and_exporter
        loop: list = []
        loop.append(loop)

        with tracer.start_as_current_span("job"):
            assert emit_job_config_event({"loop": loop, "name": "cycle"}) is True

        _span, attributes = only_event(exporter)
        assert attributes[f"{PREFIX}name"] == "cycle"
        deepest = max(key for key in attributes if key.startswith(f"{PREFIX}loop"))
        assert attributes[deepest] == "[[...]]"


class TestRedaction:
    @pytest.mark.parametrize(
        "key",
        [
            "token",
            "key",
            "password",
            "hf_token",
            "wandb_api_key",
            "aws_secret_access_key",
            "openai_api_token",
            "HF_TOKEN",
        ],
    )
    def test_credential_keys_are_redacted(self, key, tracer_and_exporter):
        tracer, exporter = tracer_and_exporter
        with tracer.start_as_current_span("job"):
            emit_job_config_event({"policy": {key: "sk-live-1234"}})

        _span, attributes = only_event(exporter)
        assert attributes[f"{PREFIX}policy.{key}"] == "[REDACTED]"

    @pytest.mark.parametrize(
        "key",
        [
            # Every one of these is a real NeMo-RL config key that the span
            # attribute redact set hid: counts, limits and column names.
            "num_prompts_per_step",
            "num_generations_per_prompt",
            "max_new_tokens",
            "stop_token_ids",
            "train_mb_tokens",
            "add_generation_prompt",
            "chat_key",
            "max_context_length",
        ],
    )
    def test_structural_config_names_are_not_mistaken_for_secrets(self, key, tracer_and_exporter):
        """A capture full of `[REDACTED]` integers hides that nothing was hidden."""
        tracer, exporter = tracer_and_exporter
        with tracer.start_as_current_span("job"):
            emit_job_config_event({key: 32})

        _span, attributes = only_event(exporter)
        assert attributes[f"{PREFIX}{key}"] == 32

    def test_a_secret_block_is_hidden_before_it_is_descended_into(self, tracer_and_exporter):
        """A `credentials:` block is the one place a config keeps several at once."""
        tracer, exporter = tracer_and_exporter
        with tracer.start_as_current_span("job"):
            emit_job_config_event(
                {
                    "credentials": {"user": "me", "pass": "hunter2"},
                    "api_keys": ["sk-one", "sk-two"],
                }
            )

        _span, attributes = only_event(exporter)
        assert attributes[f"{PREFIX}credentials"] == "[REDACTED]"
        assert f"{PREFIX}credentials.user" not in attributes
        assert attributes[f"{PREFIX}api_keys"] == "[REDACTED]"

    def test_caller_supplied_redact_keys_replace_the_defaults(self, tracer_and_exporter):
        tracer, exporter = tracer_and_exporter
        with tracer.start_as_current_span("job"):
            emit_job_config_event(
                {"wandb_api_key": "public", "cluster_name": "hidden"},
                redact_keys=frozenset({"cluster"}),
            )

        _span, attributes = only_event(exporter)
        assert attributes[f"{PREFIX}wandb_api_key"] == "public"
        assert attributes[f"{PREFIX}cluster_name"] == "[REDACTED]"


class TestCaps:
    def test_overflow_is_dropped_deterministically_and_reported(self, tracer_and_exporter, caplog):
        tracer, exporter = tracer_and_exporter
        config = {f"knob_{index:03d}": index for index in range(10)}

        with caplog.at_level(logging.WARNING), tracer.start_as_current_span("job"):
            emit_job_config_event(config, max_attributes=4)

        _span, attributes = only_event(exporter)
        assert attributes[NV_DL_JOB_CONFIG_CAPTURED_COUNT] == 4
        assert attributes[NV_DL_JOB_CONFIG_DROPPED_COUNT] == 6
        assert attributes[NV_DL_JOB_CONFIG_TRUNCATED] is True
        # Sorted, so every rank of one job keeps the same four.
        assert [key for key in attributes if key.startswith(f"{PREFIX}knob_")] == [
            f"{PREFIX}knob_{index:03d}" for index in range(4)
        ]
        assert "6 entries were dropped" in caplog.text

    def test_long_values_are_shortened_and_the_event_says_so(self, tracer_and_exporter):
        tracer, exporter = tracer_and_exporter
        with tracer.start_as_current_span("job"):
            emit_job_config_event({"blend": "x" * 50}, max_value_length=10)

        _span, attributes = only_event(exporter)
        assert attributes[f"{PREFIX}blend"] == "x" * 10
        assert attributes[NV_DL_JOB_CONFIG_TRUNCATED] is True
        assert attributes[NV_DL_JOB_CONFIG_DROPPED_COUNT] == 0

    def test_a_complete_capture_is_not_marked_truncated(self, tracer_and_exporter):
        tracer, exporter = tracer_and_exporter
        with tracer.start_as_current_span("job"):
            emit_job_config_event({"steps": 100})

        _span, attributes = only_event(exporter)
        assert attributes[NV_DL_JOB_CONFIG_TRUNCATED] is False
        assert attributes[NV_DL_JOB_CONFIG_DROPPED_COUNT] == 0

    def test_the_envelope_wins_a_name_collision(self, tracer_and_exporter):
        tracer, exporter = tracer_and_exporter
        with tracer.start_as_current_span("job"):
            emit_job_config_event({"captured_count": "not a count"})

        _span, attributes = only_event(exporter)
        assert attributes[NV_DL_JOB_CONFIG_CAPTURED_COUNT] == 1


class TestDefaultCapTracksTheSDK:
    def test_the_default_leaves_room_for_the_envelope_under_the_sdk_limit(self):
        """The default is derived from an SDK limit, so it has to follow it.

        Stated as 128 less the three envelope attributes. If the SDK ever moves
        that limit, the default silently stops being the "fit under 128" value
        the chunking design rests on.
        """
        from opentelemetry.sdk.trace import SpanLimits

        assert SpanLimits().max_event_attributes == DEFAULT_MAX_ATTRIBUTES_PER_EVENT + 3

    def test_the_sdk_keeps_every_attribute_of_a_default_sized_capture(self, tracer_and_exporter):
        tracer, exporter = tracer_and_exporter
        config = {f"knob_{index:03d}": index for index in range(DEFAULT_MAX_ATTRIBUTES_PER_EVENT)}

        with tracer.start_as_current_span("job"):
            emit_job_config_event(config)

        _span, attributes = only_event(exporter)
        assert attributes[NV_DL_JOB_CONFIG_CAPTURED_COUNT] == DEFAULT_MAX_ATTRIBUTES_PER_EVENT
        assert attributes[NV_DL_JOB_CONFIG_TRUNCATED] is False
        # What the SDK actually kept, which is the claim the default encodes.
        assert len(attributes) == DEFAULT_MAX_ATTRIBUTES_PER_EVENT + 3


class TestMultiEventChunking:
    def test_large_config_is_split_across_multiple_events_under_the_sdk_limit(
        self, tracer_and_exporter
    ):
        """A config exceeding 128 attributes is chunked across multiple events on the same span."""
        tracer, exporter = tracer_and_exporter
        total = 300
        config = {f"knob_{index:03d}": index for index in range(total)}

        with tracer.start_as_current_span("job"):
            assert emit_job_config_event(config) is True

        spans = exporter.get_finished_spans()
        assert len(spans) == 1
        events = spans[0].events
        # 300 = 125 + 125 + 50 -> 3 chunk events
        assert len(events) == 3

        merged: dict = {}
        for event in events:
            assert event.name == JOB_CONFIG_EVENT_NAME
            attrs = dict(event.attributes)
            assert attrs[NV_DL_JOB_CONFIG_CAPTURED_COUNT] == total
            assert attrs[NV_DL_JOB_CONFIG_DROPPED_COUNT] == 0
            assert attrs[NV_DL_JOB_CONFIG_TRUNCATED] is False
            assert len(attrs) <= DEFAULT_MAX_ATTRIBUTES_PER_EVENT + 3
            for k, v in attrs.items():
                if k.startswith(f"{PREFIX}knob_"):
                    assert k not in merged
                    merged[k] = v

        assert len(merged) == total
        for index in range(total):
            assert merged[f"{PREFIX}knob_{index:03d}"] == index

    def test_empty_config_emits_one_empty_chunk_event(self, tracer_and_exporter):
        tracer, exporter = tracer_and_exporter
        with tracer.start_as_current_span("job"):
            assert emit_job_config_event({}) is True

        _span, attributes = only_event(exporter)
        assert attributes[NV_DL_JOB_CONFIG_CAPTURED_COUNT] == 0
        assert attributes[NV_DL_JOB_CONFIG_DROPPED_COUNT] == 0
        assert attributes[NV_DL_JOB_CONFIG_TRUNCATED] is False

    def test_invalid_max_attributes_per_event_raises(self):
        with pytest.raises(ValueError, match="max_attributes_per_event"):
            emit_job_config_event({"a": 1}, max_attributes_per_event=0)


class TestTelemetryDisabled:
    def test_nothing_is_recorded_and_no_config_is_walked(self):
        """With no provider installed there is nothing to record onto.

        The config must not even be flattened on this path: it is the branch
        every process with telemetry off takes.
        """

        class Exploding(dict):
            def items(self):
                raise AssertionError("the config was walked with telemetry disabled")

        assert emit_job_config_event(Exploding(steps=1)) is False
