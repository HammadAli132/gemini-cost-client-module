"""Unit tests for pricing.py: tiered rates + thinking-token billing."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from tests.conftest import make_usage

from gemini_cost_client.config import TieredPricing
from gemini_cost_client.pricing import price_call


def test_price_call_none_usage_is_zero_cost(flat_pricing):
    cc = price_call(None, flat_pricing)
    assert cc.input_tokens == 0
    assert cc.output_tokens == 0
    assert cc.cost_usd == 0.0
    assert cc.tier == "low"


def test_price_call_basic_flat_rate(flat_pricing):
    usage = make_usage(prompt_tokens=1000, candidate_tokens=500, thinking_tokens=0)
    cc = price_call(usage, flat_pricing)
    assert cc.input_tokens == 1000
    assert cc.candidate_tokens == 500
    assert cc.thinking_tokens == 0
    assert cc.output_tokens == 500
    assert cc.cost_input_usd == 1000 * 1.0 / 1_000_000
    assert cc.cost_output_usd == 500 * 2.0 / 1_000_000
    assert cc.cost_usd == cc.cost_input_usd + cc.cost_output_usd
    assert cc.tier == "low"


def test_price_call_thinking_tokens_are_billed_as_output(flat_pricing):
    """Regression guard for the exact bug this module exists to prevent:
    thoughts_token_count must be folded into billable output tokens, not
    silently dropped."""
    usage = make_usage(prompt_tokens=1000, candidate_tokens=500, thinking_tokens=2000)
    cc = price_call(usage, flat_pricing)
    assert cc.thinking_tokens == 2000
    assert cc.candidate_tokens == 500
    # output_tokens must include thinking, not just candidates
    assert cc.output_tokens == 2500
    assert cc.cost_output_usd == 2500 * 2.0 / 1_000_000


def test_price_call_cached_tokens_reported_not_double_billed(flat_pricing):
    """cached_content_token_count is a subset of prompt_token_count -- must
    not be added on top of input_tokens for billing purposes."""
    usage = make_usage(prompt_tokens=1000, cached_tokens=400, candidate_tokens=100)
    cc = price_call(usage, flat_pricing)
    assert cc.input_tokens == 1000
    assert cc.cached_tokens == 400
    # cost is based on input_tokens (1000), not input_tokens + cached_tokens
    assert cc.cost_input_usd == 1000 * 1.0 / 1_000_000


def test_price_call_low_tier_at_and_under_threshold(tiered_pricing):
    usage_at = make_usage(prompt_tokens=200_000, candidate_tokens=100)
    cc = price_call(usage_at, tiered_pricing)
    assert cc.tier == "low"
    assert cc.input_price_per_m == 2.0
    assert cc.output_price_per_m == 12.0


def test_price_call_high_tier_over_threshold(tiered_pricing):
    usage_over = make_usage(prompt_tokens=200_001, candidate_tokens=100)
    cc = price_call(usage_over, tiered_pricing)
    assert cc.tier == "high"
    assert cc.input_price_per_m == 4.0
    assert cc.output_price_per_m == 18.0


def test_price_call_tier_decided_per_call_not_cumulative(tiered_pricing):
    """The tier must be decided by THIS call's own prompt_token_count, never
    by tokens accumulated across previous calls in a run."""
    small = price_call(make_usage(prompt_tokens=1000, candidate_tokens=10), tiered_pricing)
    big = price_call(make_usage(prompt_tokens=500_000, candidate_tokens=10), tiered_pricing)
    small_again = price_call(make_usage(prompt_tokens=1000, candidate_tokens=10), tiered_pricing)
    assert small.tier == "low"
    assert big.tier == "high"
    assert small_again.tier == "low"  # unaffected by the earlier high-tier call


def test_rate_for_no_high_tier_configured_is_always_low(flat_pricing):
    input_p, output_p, tier = flat_pricing.rate_for(10_000_000)
    assert tier == "low"
    assert input_p == flat_pricing.input_price_per_m
    assert output_p == flat_pricing.output_price_per_m


# --------------------------------------------------------------------------
# Context-cache read pricing
# --------------------------------------------------------------------------

def test_cached_tokens_billed_at_full_input_rate_when_no_cache_price(flat_pricing):
    """Back-compat: with no cache_read_price_per_m set, cached tokens keep
    costing the full input rate (the pre-cache-pricing behavior)."""
    usage = make_usage(prompt_tokens=1000, cached_tokens=800, candidate_tokens=0)
    cc = price_call(usage, flat_pricing)
    assert cc.cost_input_usd == pytest.approx(1000 * 1.0 / 1_000_000)
    assert cc.cache_read_price_per_m == flat_pricing.input_price_per_m


def test_cached_tokens_billed_at_discounted_cache_rate():
    """gemini-2.5-flash shape: $0.30 input, $0.03 cache read."""
    pricing = TieredPricing(
        input_price_per_m=0.30, output_price_per_m=2.50, cache_read_price_per_m=0.03
    )
    usage = make_usage(prompt_tokens=100_000, cached_tokens=90_000, candidate_tokens=0)
    cc = price_call(usage, pricing)

    assert cc.uncached_input_tokens == 10_000
    assert cc.cached_tokens == 90_000
    assert cc.cost_uncached_input_usd == pytest.approx(10_000 * 0.30 / 1_000_000)
    assert cc.cost_cached_read_usd == pytest.approx(90_000 * 0.03 / 1_000_000)
    assert cc.cost_input_usd == pytest.approx(cc.cost_uncached_input_usd + cc.cost_cached_read_usd)

    # Must be far cheaper than billing everything at the input rate.
    naive = 100_000 * 0.30 / 1_000_000
    assert cc.cost_input_usd < naive / 2


def test_cache_read_rate_tiers_on_prompt_size():
    """gemini-3.1-pro-preview shape: cache reads $0.20 <=200k, $0.40 >200k."""
    pricing = TieredPricing(
        input_price_per_m=2.00, output_price_per_m=12.00,
        input_price_per_m_high=4.00, output_price_per_m_high=18.00,
        cache_read_price_per_m=0.20, cache_read_price_per_m_high=0.40,
        high_tier_token_threshold=200_000,
    )
    low = price_call(make_usage(prompt_tokens=200_000, cached_tokens=100_000), pricing)
    high = price_call(make_usage(prompt_tokens=200_001, cached_tokens=100_000), pricing)

    assert low.tier == "low" and low.cache_read_price_per_m == 0.20
    assert high.tier == "high" and high.cache_read_price_per_m == 0.40
    assert low.cost_cached_read_usd == pytest.approx(100_000 * 0.20 / 1_000_000)
    assert high.cost_cached_read_usd == pytest.approx(100_000 * 0.40 / 1_000_000)


def test_cached_tokens_never_exceed_prompt_tokens():
    """cached_content_token_count is a subset of prompt_token_count; a bogus
    larger value must not produce negative uncached tokens or a credit."""
    pricing = TieredPricing(input_price_per_m=1.0, output_price_per_m=2.0, cache_read_price_per_m=0.1)
    cc = price_call(make_usage(prompt_tokens=100, cached_tokens=500), pricing)
    assert cc.uncached_input_tokens == 0
    assert cc.cached_tokens == 100
    assert cc.cost_uncached_input_usd == 0.0
    assert cc.cost_input_usd > 0


def test_per_modality_cache_pricing_applied_from_breakdown():
    """gemini-2.5-flash prices cached audio ($0.10) above cached text ($0.03)."""
    pricing = TieredPricing(
        input_price_per_m=0.30, output_price_per_m=2.50,
        cache_read_price_per_m=0.03,
        cache_read_price_per_m_by_modality={"audio": 0.10},
    )
    usage = make_usage(prompt_tokens=100_000, cached_tokens=100_000, candidate_tokens=0)
    usage.cache_tokens_details = [
        SimpleNamespace(modality="TEXT", token_count=60_000),
        SimpleNamespace(modality="AUDIO", token_count=40_000),
    ]
    cc = price_call(usage, pricing)
    expected = (60_000 * 0.03 + 40_000 * 0.10) / 1_000_000
    assert cc.cost_cached_read_usd == pytest.approx(expected)


def test_modality_breakdown_ignored_when_not_configured():
    pricing = TieredPricing(
        input_price_per_m=0.30, output_price_per_m=2.50, cache_read_price_per_m=0.03
    )
    usage = make_usage(prompt_tokens=100_000, cached_tokens=100_000, candidate_tokens=0)
    usage.cache_tokens_details = [SimpleNamespace(modality="AUDIO", token_count=100_000)]
    cc = price_call(usage, pricing)
    assert cc.cost_cached_read_usd == pytest.approx(100_000 * 0.03 / 1_000_000)


def test_malformed_modality_breakdown_falls_back_to_scalar_rate():
    pricing = TieredPricing(
        input_price_per_m=0.30, output_price_per_m=2.50,
        cache_read_price_per_m=0.03, cache_read_price_per_m_by_modality={"audio": 0.10},
    )
    usage = make_usage(prompt_tokens=1000, cached_tokens=1000, candidate_tokens=0)
    usage.cache_tokens_details = None  # older SDK / field absent
    cc = price_call(usage, pricing)
    assert cc.cost_cached_read_usd == pytest.approx(1000 * 0.03 / 1_000_000)
