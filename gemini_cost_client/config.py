"""
config.py

Single source of truth for a Gemini model's pricing, generation, and
concurrency settings. GeminiClient and CostLogger take a GeminiConfig and
derive everything they do from it -- there is no hardcoded pricing or
thinking-token handling anywhere else in this module, so fixing a price or
a thinking-budget mistake means editing one config, not hunting through
call sites.

Two thinking parameters, split by model generation
--------------------------------------------------
Gemini changed how thinking depth is requested at the 3.0 boundary, and the
two spellings are mutually exclusive:

  - `thinking_budget` (int) -- the LEGACY parameter. Accepted only by
    Gemini 2.5-family models (e.g. gemini-2.5-flash). Models at 3.0 and
    above have dropped support for it: pass it there and it is silently
    ignored, which means a run you believed was capped is not.
  - `thinking_level` (str: "minimal" | "low" | "medium" | "high") -- the
    current parameter, for every model at 3.0 and above (gemini-3.1-pro-preview,
    gemini-3.5-flash, gemini-3.6-flash, ...). "medium" is what the API
    applies when the parameter is omitted.

Sending BOTH in one request makes the API reject it with a 400. Rather than
let either failure mode reach the wire, GeminiConfig validates the pairing
at construction time and raises ThinkingParameterError -- so a mismatch
fails immediately, loudly, and before a single billed call is made.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from enum import Enum


class ThinkingLevel(str, Enum):
    """The four values `thinking_level` accepts on Gemini 3.0+ models.

    MEDIUM is the API's own default: omit thinking_level entirely (leave it
    None) and the model behaves as if MEDIUM were passed. Setting it
    explicitly is still worth doing -- it gets recorded in the cost log, so
    the log says what depth the run actually asked for instead of leaving a
    reader to assume.
    """

    MINIMAL = "minimal"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class ThinkingParameterError(ValueError):
    """Raised when a config pairs a thinking parameter with a model
    generation that doesn't accept it (or sets both at once).

    Deliberately fatal rather than a warning: the two failure modes it
    guards against are a silently-ignored budget (real spend, no cap) and a
    400 from the API (no result, wasted round trip). Both are worse caught
    at the wire than at config construction.
    """


# Model ids come in several shapes -- "gemini-2.5-flash",
# "models/gemini-3.1-pro-preview", "publishers/google/models/gemini-3.5-flash"
# -- so the version is searched for anywhere in the string rather than
# anchored to the start.
_GEMINI_VERSION_RE = re.compile(r"gemini-(\d+)(?:[._](\d+))?", re.IGNORECASE)

# The generation at which thinking_budget was replaced by thinking_level.
THINKING_LEVEL_MIN_VERSION = (3, 0)


def gemini_version(model: str) -> tuple[int, int] | None:
    """Parse (major, minor) out of a Gemini model id, or None if the name
    doesn't carry a recognisable version (a custom alias, a tuned-model
    resource path, a test stub). None means "unknown" -- callers must treat
    it as "can't tell", never as "old"."""
    match = _GEMINI_VERSION_RE.search(model or "")
    if not match:
        return None
    return int(match.group(1)), int(match.group(2) or 0)


def thinking_parameter_for(model: str) -> str | None:
    """Which thinking parameter this model accepts: "thinking_level" for
    3.0 and above, "thinking_budget" for anything older (the 2.5 family), or
    None when the model id carries no parseable version.

    None is not an error -- for an unrecognised id this module can't know
    which generation it belongs to, so it accepts either parameter (but
    never both) and leaves the choice to the caller.
    """
    version = gemini_version(model)
    if version is None:
        return None
    return "thinking_level" if version >= THINKING_LEVEL_MIN_VERSION else "thinking_budget"


class GenerationMode(str, Enum):
    """Which Gemini API a config's calls go through. Enforced, not just
    recorded: the two APIs bill at different rates, so a log whose metadata
    says one mode must never contain calls made through the other.

    STANDARD -- the real-time `generate_content` API, billed at full price.
        Used by `GeminiClient.generate()` and `GeminiClient.run_batches()`
        (the latter dispatches many real-time calls concurrently; it is
        NOT the Batch API, despite the name).
    BATCHED  -- the asynchronous Gemini Batch API (`batches.create`), billed
        at `TieredPricing.batch_price_multiplier` of the real-time rate
        (50% by default). Used by `GeminiClient.run_batch_job()`. Requests
        are queued server-side and may take hours to finish.
    """

    STANDARD = "standard"
    BATCHED = "batched"


class BatchInput(str, Enum):
    """How run_batch_job() hands requests to the Batch API.

    INLINE -- requests embedded in the create call. Simplest, but the whole
        request body is capped at ~20MB by the API.
    FILE   -- requests written to a JSONL file, uploaded via the Files API,
        and referenced by name. For large jobs.
    AUTO   -- INLINE when the serialized requests fit under
        `GeminiConfig.batch_inline_max_bytes`, FILE otherwise.
    """

    AUTO = "auto"
    INLINE = "inline"
    FILE = "file"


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
    # Batch API discount, applied to every per-token rate above (input,
    # output, and cache reads, both tiers) for calls made through
    # GeminiClient.run_batch_job(). Gemini currently bills batch requests at
    # 50% of the real-time price; verify against current published pricing,
    # and set 1.0 to price batch calls at full rate.
    batch_price_multiplier: float = 0.5

    def __post_init__(self) -> None:
        if self.batch_price_multiplier <= 0:
            raise ValueError(
                f"batch_price_multiplier must be > 0 (got {self.batch_price_multiplier})."
            )

    def for_batch(self) -> "TieredPricing":
        """This pricing with batch_price_multiplier folded into every
        per-token rate. The returned copy has a multiplier of 1.0, so
        calling for_batch() on it again never discounts twice."""
        m = self.batch_price_multiplier

        def scale(price: float | None) -> float | None:
            return None if price is None else price * m

        return replace(
            self,
            input_price_per_m=self.input_price_per_m * m,
            output_price_per_m=self.output_price_per_m * m,
            input_price_per_m_high=scale(self.input_price_per_m_high),
            output_price_per_m_high=scale(self.output_price_per_m_high),
            cache_read_price_per_m=scale(self.cache_read_price_per_m),
            cache_read_price_per_m_high=scale(self.cache_read_price_per_m_high),
            cache_read_price_per_m_by_modality=(
                {k: v * m for k, v in self.cache_read_price_per_m_by_modality.items()}
                if self.cache_read_price_per_m_by_modality
                else self.cache_read_price_per_m_by_modality
            ),
            batch_price_multiplier=1.0,
        )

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
            "batch_price_multiplier": self.batch_price_multiplier,
        }


@dataclass
class GeminiConfig:
    # --- Model & pricing ---
    model: str
    pricing: TieredPricing

    # --- Thinking ---
    # Set AT MOST ONE of thinking_budget / thinking_level, and it must be
    # the one this model's generation accepts -- see the module docstring.
    # __post_init__ enforces both rules.

    # LEGACY, Gemini 2.5-family models ONLY (e.g. gemini-2.5-flash). Models
    # at 3.0+ ignore this parameter outright, so setting it there is
    # rejected rather than sent.
    # None   = don't send thinking_config at all (non-thinking model).
    # -1     = dynamic budget, model decides depth.
    # 0      = thinking disabled (only valid on models that allow disabling it).
    # >0     = fixed token budget (e.g. 128 -- the documented floor for
    #          Gemini 2.5 Pro-family models when thinking can't be fully
    #          disabled; verify the floor for whatever model you're using
    #          before assuming 128 is valid for it too).
    thinking_budget: int | None = None

    # CURRENT, Gemini 3.0+ models ONLY (gemini-3.1-pro-preview,
    # gemini-3.5-flash, gemini-3.6-flash, ...). Accepts a ThinkingLevel or
    # its plain string ("minimal" / "low" / "medium" / "high"); the string
    # is normalised to a ThinkingLevel here, so an invalid value fails at
    # config construction rather than as a 400 mid-run.
    # None = don't send thinking_config at all; the API then applies its own
    #        default, which is "medium".
    thinking_level: ThinkingLevel | str | None = None

    # --- Generation shape ---
    # STANDARD = real-time API (generate / run_batches); BATCHED = Gemini
    # Batch API (run_batch_job). Enforced -- see GenerationMode.
    mode: GenerationMode = GenerationMode.STANDARD
    max_per_call: int = 1          # items/sentences generated (or processed) per Gemini call
    batch_size: int = 1            # work items packed into one request, for run_batches() and run_batch_job()
    max_concurrency: int = 5       # concurrent real-time calls in run_batches()

    # --- Batch API (mode=BATCHED, run_batch_job() only) ---
    # Requests per submitted batch job. None = every pending request in one
    # job. Smaller jobs finish (and checkpoint) independently, so a failed
    # or expired job only costs that slice a resubmission.
    max_requests_per_job: int | None = None
    # How often to poll a submitted job's state. Jobs typically take minutes
    # to hours; polling faster than this gains nothing.
    batch_poll_interval_s: float = 30.0
    # Inline vs uploaded-file request delivery -- see BatchInput.
    batch_input: BatchInput | str = BatchInput.AUTO
    # AUTO switches to FILE above this serialized size. The API's inline cap
    # is ~20MB for the whole request; this leaves headroom for envelope
    # overhead.
    batch_inline_max_bytes: int = 15_000_000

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
        try:
            self.mode = GenerationMode(getattr(self.mode, "value", self.mode))
        except ValueError:
            allowed = ", ".join(m.value for m in GenerationMode)
            raise ValueError(f"mode must be one of: {allowed} (got {self.mode!r}).") from None
        try:
            self.batch_input = BatchInput(getattr(self.batch_input, "value", self.batch_input))
        except ValueError:
            allowed = ", ".join(b.value for b in BatchInput)
            raise ValueError(f"batch_input must be one of: {allowed} (got {self.batch_input!r}).") from None
        if self.max_requests_per_job is not None and self.max_requests_per_job < 1:
            raise ValueError(
                f"max_requests_per_job must be >= 1 or None (got {self.max_requests_per_job})."
            )
        if self.batch_poll_interval_s < 0:
            raise ValueError(f"batch_poll_interval_s must be >= 0 (got {self.batch_poll_interval_s}).")
        if self.batch_inline_max_bytes < 1:
            raise ValueError(f"batch_inline_max_bytes must be >= 1 (got {self.batch_inline_max_bytes}).")
        self._normalize_thinking_level()
        self._validate_thinking_parameters()

    def _normalize_thinking_level(self) -> None:
        """Coerce thinking_level to a ThinkingLevel, rejecting anything that
        isn't one of the four accepted values."""
        if self.thinking_level is None:
            return
        raw = getattr(self.thinking_level, "value", self.thinking_level)
        allowed = ", ".join(level.value for level in ThinkingLevel)
        if not isinstance(raw, str):
            raise ThinkingParameterError(
                f"thinking_level must be a string (one of: {allowed}), got "
                f"{type(self.thinking_level).__name__} {self.thinking_level!r}. "
                "Note that thinking_level is NOT a token count -- if you meant to "
                "cap tokens on a Gemini 2.5 model, use thinking_budget instead."
            )
        try:
            self.thinking_level = ThinkingLevel(raw.strip().lower())
        except ValueError:
            raise ThinkingParameterError(
                f"thinking_level must be one of: {allowed} (got {raw!r})."
            ) from None

    def _validate_thinking_parameters(self) -> None:
        """Reject any thinking parameter this model's generation won't honour.

        Both mistakes this catches are invisible at the call site and
        expensive at the wire: a thinking_budget sent to a 3.0+ model is
        silently ignored (the run is uncapped and you pay for it), and both
        parameters together are a hard 400.
        """
        expected = thinking_parameter_for(self.model)

        if self.thinking_budget is not None and self.thinking_level is not None:
            raise ThinkingParameterError(
                f"Both thinking_budget ({self.thinking_budget}) and thinking_level "
                f"({self.thinking_level_value!r}) are set for model {self.model!r}. "
                "The Gemini API rejects a request carrying both with a 400 -- set "
                "exactly one: thinking_level for models 3.0 and above, "
                "thinking_budget for the legacy Gemini 2.5 family."
            )

        if self.thinking_budget is not None and expected == "thinking_level":
            raise ThinkingParameterError(
                f"thinking_budget is not supported by {self.model!r}. It is a legacy "
                "parameter accepted only by the Gemini 2.5 family (e.g. "
                "gemini-2.5-flash); every model from 3.0 onward ignores it outright, "
                "so the run would silently execute with no thinking cap at all and "
                "bill you for it.\n"
                "Use thinking_level instead:\n"
                "    GeminiConfig(..., thinking_level=\"medium\")\n"
                f"Accepted values: {', '.join(level.value for level in ThinkingLevel)} "
                "(medium is the API default when omitted)."
            )

        if self.thinking_level is not None and expected == "thinking_budget":
            raise ThinkingParameterError(
                f"thinking_level is not supported by {self.model!r}. It was introduced "
                "with Gemini 3.0; models in the legacy 2.5 family still take a token "
                "budget.\n"
                "Use thinking_budget instead:\n"
                "    GeminiConfig(..., thinking_budget=-1)   # dynamic, or a fixed "
                "token count, or 0 to disable"
            )

    @property
    def thinking_level_value(self) -> str | None:
        """thinking_level as a plain JSON-safe string (or None) -- what gets
        written to logs and handed to the SDK."""
        return getattr(self.thinking_level, "value", self.thinking_level)

    def to_metadata(self) -> dict:
        """Everything about this config, embedded verbatim in the JSON log's
        `metadata` object -- a log file is self-describing without needing
        the code (or config) that produced it."""
        return {
            "model": self.model,
            "pricing": self.pricing.as_dict(),
            "thinking_budget": self.thinking_budget,
            "thinking_level": self.thinking_level_value,
            "mode": self.mode.value if isinstance(self.mode, GenerationMode) else self.mode,
            "max_per_call": self.max_per_call,
            "batch_size": self.batch_size,
            "max_concurrency": self.max_concurrency,
            "max_requests_per_job": self.max_requests_per_job,
            "batch_poll_interval_s": self.batch_poll_interval_s,
            "batch_input": getattr(self.batch_input, "value", self.batch_input),
            "batch_inline_max_bytes": self.batch_inline_max_bytes,
            "max_retries": self.max_retries,
            "retry_base_delay_s": self.retry_base_delay_s,
            "resumable": self.resumable,
            "cache_storage_price_per_m_hour": self.cache_storage_price_per_m_hour,
        }
