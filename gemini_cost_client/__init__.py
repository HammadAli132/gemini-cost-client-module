"""
gemini_cost_client

A standalone Gemini calling client with accurate, built-in cost tracking.

Exists to fix three gaps found in an earlier ad-hoc cost tracker:
  1. Thinking tokens (thoughts_token_count) are billed at the output rate
     but reported in a field separate from candidates_token_count -- drop
     them and every thinking-model call's logged cost silently undercounts
     real spend, sometimes by 5-10x.
  2. Tiered pricing (e.g. gemini-3.1-pro-preview: 2/12 under 200k prompt
     tokens, 4/18 over) was never implemented -- every call was billed at
     the low tier regardless of actual context size.
  3. A thinking-capable model called with no explicit thinking_config
     silently uses its default thinking depth -- centralizing the call
     behind GeminiClient means the thinking setting is always applied from
     config, never accidentally omitted at a call site.

Thinking depth is set by one of two mutually-exclusive parameters,
depending on the model's generation: `thinking_level` ("minimal" / "low" /
"medium" / "high") for Gemini 3.0 and above, and the legacy
`thinking_budget` token count for the Gemini 2.5 family. GeminiConfig
rejects a mismatched pairing at construction with ThinkingParameterError --
see config.py for why that's fatal rather than a warning.

Two ways to call Gemini, fixed per config by GenerationMode: STANDARD goes
through the real-time API (`generate`, `run_batches`), BATCHED through the
asynchronous, discounted Gemini Batch API (`run_batch_job`).

See README.md for usage.
"""

from .batch_jobs import BatchJobError, BatchRequest
from .client import GeminiClient, PartialBatchError
from .config import (
    BatchInput,
    GenerationMode,
    GeminiConfig,
    ThinkingLevel,
    ThinkingParameterError,
    TieredPricing,
    gemini_version,
    thinking_parameter_for,
)
from .logger import CostLogger
from .pricing import CallCost, price_call
from .utils import load_api_key, split_count

__all__ = [
    "GeminiClient",
    "PartialBatchError",
    "BatchRequest",
    "BatchJobError",
    "BatchInput",
    "GeminiConfig",
    "GenerationMode",
    "ThinkingLevel",
    "ThinkingParameterError",
    "TieredPricing",
    "gemini_version",
    "thinking_parameter_for",
    "load_api_key",
    "CostLogger",
    "CallCost",
    "price_call",
    "split_count",
]

__version__ = "0.1.0"
