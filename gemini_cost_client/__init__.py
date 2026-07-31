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
     silently uses its default (dynamic) thinking budget -- centralizing
     the call behind GeminiClient means thinking_budget is always applied
     from config, never accidentally omitted at a call site.

See README.md for usage.
"""

from .client import GeminiClient, PartialBatchError
from .config import GenerationMode, GeminiConfig, TieredPricing
from .logger import CostLogger
from .pricing import CallCost, price_call
from .utils import load_api_key, split_count

__all__ = [
    "GeminiClient",
    "PartialBatchError",
    "GeminiConfig",
    "GenerationMode",
    "TieredPricing",
    "load_api_key",
    "CostLogger",
    "CallCost",
    "price_call",
    "split_count",
]

__version__ = "0.1.0"
