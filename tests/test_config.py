"""Validation tests for GeminiConfig.__post_init__."""

from __future__ import annotations

import pytest

from gemini_cost_client.config import GeminiConfig, TieredPricing

P = TieredPricing(input_price_per_m=1.0, output_price_per_m=2.0)


@pytest.mark.parametrize(
    "kwargs, field",
    [
        ({"max_retries": 0}, "max_retries"),
        ({"max_retries": -1}, "max_retries"),
        ({"batch_size": 0}, "batch_size"),
        ({"max_concurrency": 0}, "max_concurrency"),
        ({"max_per_call": 0}, "max_per_call"),
    ],
)
def test_invalid_config_values_rejected(kwargs, field):
    """max_retries=0 in particular used to sail through and make generate()
    send no request at all, then raise 'failed after 0 attempts'."""
    with pytest.raises(ValueError, match=field):
        GeminiConfig(model="m", pricing=P, **kwargs)


def test_valid_config_accepted():
    cfg = GeminiConfig(model="m", pricing=P, max_retries=1, batch_size=1, max_concurrency=1)
    assert cfg.max_retries == 1
