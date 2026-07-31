"""
Tests for GeminiClient.generate() (standard mode: one call per item) --
retries, thinking_config injection, and that every successful call gets
logged. Fully offline via the FakeGenaiClient fixture.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from tests.conftest import make_config, make_usage

from gemini_cost_client.config import GenerationMode


def test_generate_logs_one_entry_per_call(build_client, tmp_path, flat_pricing):
    config = make_config(tmp_path, flat_pricing, resumable=True, mode=GenerationMode.STANDARD)
    client = build_client(config)

    asyncio.run(client.generate("hello", label="greet", call_index=1))
    asyncio.run(client.generate("world", label="greet", call_index=2))

    logs = client.cost_logger.data["logs"]
    assert len(logs) == 2
    assert [entry["call_index"] for entry in logs] == [1, 2]
    assert client.cost_logger.data["priceResults"]["total_calls"] == 2


def test_generate_applies_thinking_budget_from_config(build_client, tmp_path, flat_pricing):
    config = make_config(tmp_path, flat_pricing, thinking_budget=256)
    client = build_client(config)

    asyncio.run(client.generate("hello"))

    call = client._client.models.calls[0]
    assert call["config"].thinking_config.thinking_budget == 256


def test_generate_omits_thinking_config_when_none(build_client, tmp_path, flat_pricing):
    config = make_config(tmp_path, flat_pricing, thinking_budget=None)
    client = build_client(config)

    asyncio.run(client.generate("hello"))

    call = client._client.models.calls[0]
    assert call["config"].thinking_config is None


def test_generate_retries_then_succeeds_and_logs_once(build_client, tmp_path, flat_pricing):
    config = make_config(tmp_path, flat_pricing, max_retries=3, retry_base_delay_s=0.0)

    def flaky_responder(call_number, **_kwargs):
        if call_number < 3:
            raise ConnectionError("simulated transient network failure")
        return SimpleNamespace(usage_metadata=make_usage())

    client = build_client(config, responder=flaky_responder)
    asyncio.run(client.generate("hello"))

    assert len(client._client.models.calls) == 3, "should have retried twice before succeeding"
    assert len(client.cost_logger.data["logs"]) == 1, "only the successful call is logged"


def test_logging_failure_never_resends_an_already_billed_call(build_client, tmp_path, flat_pricing):
    """Regression test: record() used to sit inside the retry try/except, so
    a logging error made the retry loop re-send a call Google had already
    returned (and billed) -- burning real money on every attempt and then
    reporting the call as failed."""
    config = make_config(tmp_path, flat_pricing, max_retries=4, retry_base_delay_s=0.0)
    client = build_client(config)

    with pytest.raises(TypeError):  # the set in log_extra isn't JSON-serialisable
        asyncio.run(client.generate("hello", log_extra={"src": {"a", "b"}}))

    assert len(client._client.models.calls) == 1, (
        "exactly one billed API call -- a logging failure must not trigger retries"
    )


def test_logging_failure_surfaces_real_error_not_generic_failure(build_client, tmp_path, flat_pricing):
    """The caller must see the actual logging error, not a misleading
    'Gemini call failed after N attempts' for a call that succeeded."""
    config = make_config(tmp_path, flat_pricing, max_retries=3, retry_base_delay_s=0.0)
    client = build_client(config)

    def boom():
        raise OSError("simulated disk full")

    client.cost_logger._write = boom
    with pytest.raises(OSError, match="simulated disk full"):
        asyncio.run(client.generate("hello"))
    assert len(client._client.models.calls) == 1


def test_generate_exhausts_retries_and_logs_nothing(build_client, tmp_path, flat_pricing):
    config = make_config(tmp_path, flat_pricing, max_retries=3, retry_base_delay_s=0.0)

    def always_fails(call_number, **_kwargs):
        raise ConnectionError("simulated permanent failure")

    client = build_client(config, responder=always_fails)

    with pytest.raises(RuntimeError):
        asyncio.run(client.generate("hello"))

    assert len(client._client.models.calls) == 3
    assert client.cost_logger.data["logs"] == [], "failed calls must never be logged/billed"
