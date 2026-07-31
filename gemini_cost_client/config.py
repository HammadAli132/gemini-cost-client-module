"""
config.py

Single source of truth for a Gemini model's pricing, generation, and
concurrency settings. GeminiClient and CostLogger take a GeminiConfig and
derive everything they do from it -- there is no hardcoded pricing or
thinking-token handling anywhere else in this module, so fixing a price or
a thinking-budget mistake means editing one config, not hunting through
call sites.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class GenerationMode(str, Enum):
    """Informational only -- recorded in the log's metadata so a log file is
    self-describing. GeminiClient doesn't branch on this; you call
    `.generate()` directly for one-off calls or `.run_batches()` for the
    resumable/concurrent pattern, regardless of what this says."""

    STANDARD = "standard"   # one generate_content call per item
    BATCHED = "batched"     # multiple items packed into one prompt/call


@dataclass(frozen=True)
class TieredPricing:
    """Per-1M-token pricing, with an optional high tier.

    Gemini bills some models (e.g. gemini-3.1-pro-preview: 2/12 under 200k
    prompt tokens, 4/18 over) at a higher rate once a call's prompt
    (context) token count exceeds a threshold. The tier is decided per call
    by that call's own prompt token count -- NOT by cumulative tokens used
    across a session/run.

    Leave input_price_per_m_high / output_price_per_m_high as None to
    disable tiering entirely (flat rate) -- correct for models with no
    tier, e.g. gemini-2.5-flash.

    Cache reads
    -----------
    Tokens served from a context cache (`cached_content_token_count`) are
    billed at a steep discount to the normal input rate, so pricing them at
    the full input rate materially overstates spend on cache-heavy runs.
    Set `cache_read_price_per_m` to bill them correctly; leave it None to
    keep the old behavior of charging cached tokens at the full input rate.

    Cache reads tier on the same prompt-token threshold as input, so
    `cache_read_price_per_m_high` works exactly like `input_price_per_m_high`.

    Some models price cache reads differently per modality (e.g.
    gemini-2.5-flash: text/image/video vs audio). Set
    `cache_read_price_per_m_by_modality` (keys are case-insensitive, e.g.
    {"audio": 0.10}) to bill those separately -- it's applied per modality
    using the response's `cache_tokens_details` breakdown, and any modality
    not listed falls back to the scalar cache-read rate.

    Note: the hourly *storage* rent for keeping a cache alive is a separate
    charge -- see GeminiConfig.cache_storage_price_per_m_hour.
    """

    input_price_per_m: float
    output_price_per_m: float
    input_price_per_m_high: float | None = None
    output_price_per_m_high: float | None = None
    high_tier_token_threshold: int = 200_000
    cache_read_price_per_m: float | None = None
    cache_read_price_per_m_high: float | None = None
    cache_read_price_per_m_by_modality: dict[str, float] | None = None

    def rate_for(self, prompt_tokens: int) -> tuple[float, float, str]:
        """Return (input_price_per_m, output_price_per_m, tier_label) for a
        call whose prompt (context) token count is prompt_tokens."""
        if (
            self.input_price_per_m_high is not None
            and self.output_price_per_m_high is not None
            and prompt_tokens > self.high_tier_token_threshold
        ):
            return self.input_price_per_m_high, self.output_price_per_m_high, "high"
        return self.input_price_per_m, self.output_price_per_m, "low"

    def cache_read_rate_for(self, prompt_tokens: int) -> float | None:
        """Return the per-1M rate for cached prompt tokens on a call whose
        prompt token count is prompt_tokens, or None if no cache-read price
        is configured (callers then fall back to the full input rate).

        Tiering mirrors rate_for(): the high cache rate applies once the
        call's own prompt tokens cross high_tier_token_threshold.
        """
        if self.cache_read_price_per_m is None:
            return None
        if (
            self.cache_read_price_per_m_high is not None
            and prompt_tokens > self.high_tier_token_threshold
        ):
            return self.cache_read_price_per_m_high
        return self.cache_read_price_per_m

    def cache_read_rate_for_modality(self, prompt_tokens: int, modality: str | None) -> float | None:
        """Per-1M cache-read rate for one modality (e.g. "audio"), falling
        back to the scalar cache-read rate when that modality isn't priced
        separately."""
        base = self.cache_read_rate_for(prompt_tokens)
        if modality and self.cache_read_price_per_m_by_modality:
            for key, price in self.cache_read_price_per_m_by_modality.items():
                if key.lower() == modality.lower():
                    return price
        return base

    def as_dict(self) -> dict:
        return {
            "input_price_per_m": self.input_price_per_m,
            "output_price_per_m": self.output_price_per_m,
            "input_price_per_m_high": self.input_price_per_m_high,
            "output_price_per_m_high": self.output_price_per_m_high,
            "high_tier_token_threshold": self.high_tier_token_threshold,
            "cache_read_price_per_m": self.cache_read_price_per_m,
            "cache_read_price_per_m_high": self.cache_read_price_per_m_high,
            "cache_read_price_per_m_by_modality": (
                dict(self.cache_read_price_per_m_by_modality)
                if self.cache_read_price_per_m_by_modality
                else None
            ),
        }


@dataclass
class GeminiConfig:
    # --- Model & pricing ---
    model: str
    pricing: TieredPricing

    # --- Thinking ---
    # None   = don't send thinking_config at all (non-thinking model).
    # -1     = dynamic budget, model decides depth.
    # 0      = thinking disabled (only valid on models that allow disabling it).
    # >0     = fixed token budget (e.g. 128 -- the documented floor for
    #          Gemini 2.5 Pro-family models when thinking can't be fully
    #          disabled; verify the floor for whatever model you're using
    #          before assuming 128 is valid for it too).
    thinking_budget: int | None = None

    # --- Generation shape ---
    mode: GenerationMode = GenerationMode.STANDARD
    max_per_call: int = 1          # items/sentences generated (or processed) per Gemini call
    batch_size: int = 1            # work items grouped into one call, for run_batches()
    max_concurrency: int = 5

    # --- Retries ---
    max_retries: int = 5
    retry_base_delay_s: float = 5.0

    # --- Resumability & logging ---
    # resumable=True:  one stable {log_name}.cost.json is loaded on init (if
    #   it exists) and every call appends to it -- a restart never destroys
    #   prior runs' cost history.
    # resumable=False: a new {log_name}_{timestamp}.cost.json is created
    #   every run -- nothing is ever appended to or overwritten from a
    #   prior run.
    resumable: bool = True
    log_dir: str = "cost_logs"
    log_name: str = "run"

    # --- Optional: explicit context-cache storage pricing (billed hourly
    # per cached token, separate from input/output) ---
    cache_storage_price_per_m_hour: float | None = None

    def __post_init__(self) -> None:
        # Caught here rather than at call time: max_retries=0 would otherwise
        # make generate() skip its retry loop entirely, send no request at
        # all, and still raise "failed after 0 attempts" -- a config mistake
        # that looks like an API failure.
        if self.max_retries < 1:
            raise ValueError(
                f"max_retries must be >= 1 (got {self.max_retries}) -- "
                "0 would send no request at all."
            )
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1 (got {self.batch_size}).")
        if self.max_concurrency < 1:
            raise ValueError(f"max_concurrency must be >= 1 (got {self.max_concurrency}).")
        if self.max_per_call < 1:
            raise ValueError(f"max_per_call must be >= 1 (got {self.max_per_call}).")

    def to_metadata(self) -> dict:
        """Everything about this config, embedded verbatim in the JSON log's
        `metadata` object -- a log file is self-describing without needing
        the code (or config) that produced it."""
        return {
            "model": self.model,
            "pricing": self.pricing.as_dict(),
            "thinking_budget": self.thinking_budget,
            "mode": self.mode.value if isinstance(self.mode, GenerationMode) else self.mode,
            "max_per_call": self.max_per_call,
            "batch_size": self.batch_size,
            "max_concurrency": self.max_concurrency,
            "max_retries": self.max_retries,
            "retry_base_delay_s": self.retry_base_delay_s,
            "resumable": self.resumable,
            "cache_storage_price_per_m_hour": self.cache_storage_price_per_m_hour,
        }
