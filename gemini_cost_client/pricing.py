"""
pricing.py

Turns a Gemini `usage_metadata` object into a fully-priced cost record.
Centralizes the two corrections this whole module exists for:

  - Thinking tokens: `thoughts_token_count` is billed at the output-token
    rate but reported in a field separate from `candidates_token_count`.
    Drop it and every thinking-model call's cost is silently undercounted
    -- this was the single largest source of error in the tracker this
    module replaces (~5x undercounting on gemini-3.1-pro-preview calls made
    with thinking_budget=-1). `CallCost` keeps `thinking_tokens` broken out
    separately for visibility, while `output_tokens` (candidate + thinking)
    is what actually gets billed.

  - Tiered pricing: some models charge a higher rate once a call's own
    prompt token count crosses a threshold. The tier is decided per call by
    that call's `prompt_token_count` -- never by cumulative tokens spent
    across a run.

  - Cache reads: `cached_content_token_count` is a subset of
    `prompt_token_count` (not additional tokens -- see the SDK's own field
    description), and Gemini bills that subset at a steeply discounted
    rate. The prompt is therefore split and priced in two parts: cached
    tokens at `TieredPricing.cache_read_price_per_m`, the rest at
    `input_price_per_m`. Leave the cache rate unset (None) and cached
    tokens fall back to the full input rate, which is what this module did
    before cache pricing existed -- correct only if you never use caching.
    Per-modality cache rates (e.g. audio priced above text on
    gemini-2.5-flash) are applied from the response's `cache_tokens_details`
    breakdown when configured.

Note: the hourly storage rent for keeping a context cache alive is billed
separately from cache reads -- see CostLogger.record_cache_storage().
"""

from __future__ import annotations

from dataclasses import dataclass

from .config import TieredPricing


@dataclass
class CallCost:
    input_tokens: int
    cached_tokens: int
    uncached_input_tokens: int  # input_tokens - cached_tokens, billed at the full input rate
    candidate_tokens: int
    thinking_tokens: int
    output_tokens: int          # candidate_tokens + thinking_tokens -- the billable output total
    tier: str                   # "low" or "high"
    input_price_per_m: float
    output_price_per_m: float
    cache_read_price_per_m: float   # rate actually applied to cached_tokens
    cost_uncached_input_usd: float
    cost_cached_read_usd: float
    cost_input_usd: float        # cost_uncached_input_usd + cost_cached_read_usd
    cost_output_usd: float
    cost_usd: float              # cost_input_usd + cost_output_usd


def _cached_modality_counts(usage) -> list[tuple[str | None, int]]:
    """Best-effort read of the per-modality cached-token breakdown that
    newer google-genai responses expose as `cache_tokens_details`. Returns
    [] when the field is absent or shaped unexpectedly -- callers then price
    all cached tokens at the scalar cache-read rate."""
    details = getattr(usage, "cache_tokens_details", None) or []
    counts: list[tuple[str | None, int]] = []
    try:
        for item in details:
            tokens = getattr(item, "token_count", 0) or 0
            if not tokens:
                continue
            modality = getattr(item, "modality", None)
            # modality may be a plain str or an enum like MediaModality.AUDIO
            modality = getattr(modality, "value", modality)
            counts.append((str(modality) if modality is not None else None, int(tokens)))
    except TypeError:  # not iterable -- ignore rather than fail a priced call
        return []
    return counts


def _price_cached_tokens(usage, cached_tokens: int, input_tokens: int, pricing: TieredPricing,
                         fallback_rate: float) -> tuple[float, float]:
    """Return (cost_usd, effective_rate_per_m) for the cached portion of a
    prompt, honouring per-modality cache pricing when the model/response
    provides a breakdown."""
    if cached_tokens <= 0:
        return 0.0, fallback_rate

    per_modality = _cached_modality_counts(usage) if pricing.cache_read_price_per_m_by_modality else []
    if not per_modality:
        return cached_tokens * fallback_rate / 1_000_000, fallback_rate

    cost = 0.0
    counted = 0
    for modality, tokens in per_modality:
        tokens = min(tokens, cached_tokens - counted)
        if tokens <= 0:
            continue
        rate = pricing.cache_read_rate_for_modality(input_tokens, modality)
        rate = fallback_rate if rate is None else rate
        cost += tokens * rate / 1_000_000
        counted += tokens
    # Any cached tokens the breakdown didn't account for stay on the scalar rate.
    remainder = max(cached_tokens - counted, 0)
    cost += remainder * fallback_rate / 1_000_000
    effective = cost / cached_tokens * 1_000_000 if cached_tokens else fallback_rate
    return cost, effective


def price_call(usage, pricing: TieredPricing) -> CallCost:
    """Price one Gemini call from its usage_metadata. `usage` may be None
    (e.g. a failed call) -- treated as zero tokens, zero cost."""
    if usage is None:
        input_price, output_price, tier = pricing.rate_for(0)
        cache_price = pricing.cache_read_rate_for(0)
        return CallCost(
            0, 0, 0, 0, 0, 0, tier, input_price, output_price,
            input_price if cache_price is None else cache_price,
            0.0, 0.0, 0.0, 0.0, 0.0,
        )

    input_tokens: int = getattr(usage, "prompt_token_count", 0) or 0
    cached_tokens: int = getattr(usage, "cached_content_token_count", 0) or 0
    candidate_tokens: int = getattr(usage, "candidates_token_count", 0) or 0
    thinking_tokens: int = getattr(usage, "thoughts_token_count", 0) or 0
    output_tokens = candidate_tokens + thinking_tokens

    input_price, output_price, tier = pricing.rate_for(input_tokens)

    # cached_content_token_count is a SUBSET of prompt_token_count, so the
    # two portions are billed separately: the cached part at the discounted
    # cache-read rate, the rest at the full input rate. Clamped because a
    # malformed/absent count must never produce negative uncached tokens.
    cached_tokens = max(0, min(cached_tokens, input_tokens))
    uncached_input_tokens = input_tokens - cached_tokens

    cache_rate = pricing.cache_read_rate_for(input_tokens)
    # No cache price configured -> preserve the documented old behavior of
    # charging cached tokens at the full input rate.
    fallback_rate = input_price if cache_rate is None else cache_rate

    cost_cached, effective_cache_rate = _price_cached_tokens(
        usage, cached_tokens, input_tokens, pricing, fallback_rate
    )
    cost_uncached = uncached_input_tokens * input_price / 1_000_000
    cost_input = cost_uncached + cost_cached
    cost_output = output_tokens * output_price / 1_000_000

    return CallCost(
        input_tokens=input_tokens,
        cached_tokens=cached_tokens,
        uncached_input_tokens=uncached_input_tokens,
        candidate_tokens=candidate_tokens,
        thinking_tokens=thinking_tokens,
        output_tokens=output_tokens,
        tier=tier,
        input_price_per_m=input_price,
        output_price_per_m=output_price,
        cache_read_price_per_m=effective_cache_rate,
        cost_uncached_input_usd=cost_uncached,
        cost_cached_read_usd=cost_cached,
        cost_input_usd=cost_input,
        cost_output_usd=cost_output,
        cost_usd=cost_input + cost_output,
    )
