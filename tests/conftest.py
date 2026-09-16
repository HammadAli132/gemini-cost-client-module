"""
Shared test fixtures.

Everything here is designed to keep the test suite 100% offline: no real
google.genai network client is ever constructed with a chance to make a
request. `FakeGenaiClient` stands in for `genai.Client` and is injected
into `GeminiClient` *before* any call is made, so `client.generate()` /
`client.run_batches()` exercise the exact same retry/logging/resumability
code paths as production, just against canned in-memory responses.
"""

from __future__ import annotations

from typing import Any, Callable

import pytest

from gemini_cost_client.client import GeminiClient
from gemini_cost_client.config import GeminiConfig, GenerationMode, TieredPricing

from .fake_backend import make_usage, offline_client  # noqa: F401 -- re-exported for test modules

__all__ = ["make_usage", "make_config", "build_client", "flat_pricing", "tiered_pricing"]


@pytest.fixture
def build_client():
    """Factory fixture: build_client(config, responder=None) -> GeminiClient
    wired to a fake offline backend, no network, no real API key needed."""

    def _build(
        config: GeminiConfig,
        responder: Callable[..., Any] | None = None,
        batch_responder: Callable[[str, dict], dict] | None = None,
    ) -> GeminiClient:
        return offline_client(config, responder, batch_responder)

    return _build


@pytest.fixture
def flat_pricing() -> TieredPricing:
    return TieredPricing(input_price_per_m=1.0, output_price_per_m=2.0)


@pytest.fixture
def tiered_pricing() -> TieredPricing:
    return TieredPricing(
        input_price_per_m=2.0,
        output_price_per_m=12.0,
        input_price_per_m_high=4.0,
        output_price_per_m_high=18.0,
        high_tier_token_threshold=200_000,
    )


def make_config(tmp_path, pricing: TieredPricing, **overrides) -> GeminiConfig:
    defaults: dict = dict(
        model="gemini-2.5-flash",
        pricing=pricing,
        log_dir=str(tmp_path / "cost_logs"),
        log_name="run",
        resumable=True,
        mode=GenerationMode.STANDARD,
        max_retries=2,
        retry_base_delay_s=0.0,
        batch_poll_interval_s=0.0,
    )
    defaults.update(overrides)
    return GeminiConfig(**defaults)
