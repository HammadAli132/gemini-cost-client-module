"""
Run a *single, human-specified* GeminiConfig against a fully offline fake
Gemini backend and inspect exactly what it produces -- no network, no other
configs mixed in (that's what mock_run_demo.py is for; this script is for
"does *my* config do what I expect").

How to use:
  1. Edit MY_CONFIG below to whatever you're planning to actually run with.
  2. Edit PROMPTS (and, if mode=BATCHED, ITEMS) to look like your real usage.
  3. Run:  uv run python tests/try_config.py
  4. Open the printed log path and eyeball metaData / priceResults / logs.
  5. Run it again (same config) to see resumable=True append vs
     resumable=False create a fresh timestamped file, exactly as it would
     in production.

Nothing here calls google.genai -- GeminiClient._client is swapped for an
in-memory fake that returns synthetic usage_metadata, so this is safe to
run as many times as you like with zero API cost and zero API key needed.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

from gemini_cost_client.client import GeminiClient
from gemini_cost_client.config import GeminiConfig, GenerationMode, TieredPricing

from fake_backend import offline_client

# --------------------------------------------------------------------------
# 1. YOUR CONFIG -- edit this to match what you actually plan to run.
# --------------------------------------------------------------------------
MY_CONFIG = GeminiConfig(
    model="gemini-3.1-pro-preview",
    pricing=TieredPricing(
        input_price_per_m=2.00, output_price_per_m=12.00,
        input_price_per_m_high=4.00, output_price_per_m_high=18.00,
        high_tier_token_threshold=200_000,
    ),
    # Thinking depth. Which parameter is valid depends on the model above:
    #   - 3.0 and up (as here):  thinking_level="minimal"|"low"|"medium"|"high"
    #   - legacy 2.5 family:     thinking_budget=-1 | 0 | a token count
    # Setting the wrong one for the model raises ThinkingParameterError at
    # construction, so this script won't even reach the fake backend.
    thinking_level="medium",
    mode=GenerationMode.STANDARD,   # or GenerationMode.BATCHED
    resumable=True,
    log_dir="cost_logs",
    log_name="try_config",          # writes to cost_logs/try_config.cost.json (resumable=True)
)

# --------------------------------------------------------------------------
# 2. What to feed it. Only PROMPTS is used in STANDARD mode; only ITEMS is
#    used in BATCHED mode.
# --------------------------------------------------------------------------
PROMPTS = [
    "Summarize the plot of Hamlet in one sentence.",
    "Write a haiku about databases.",
]

ITEMS = [{"id": f"item-{i}"} for i in range(6)]


# --------------------------------------------------------------------------
# Fake backend: synthetic but plausible usage_metadata per call. Tune this
# if you want to sanity-check pricing math against numbers you already know
# (e.g. from a real Gemini response you have lying around).
# --------------------------------------------------------------------------
def fake_responder(call_number: int, **_kwargs) -> SimpleNamespace:
    return SimpleNamespace(
        text=f"fake-response-{call_number}",
        usage_metadata=SimpleNamespace(
            prompt_token_count=500 + call_number * 37,
            cached_content_token_count=0,
            candidates_token_count=120,
            thoughts_token_count=(
                80
                if (MY_CONFIG.thinking_budget not in (None, 0) or MY_CONFIG.thinking_level is not None)
                else 0
            ),
        ),
    )


async def _process_fn(client: GeminiClient, batch: list[dict], call_index: int) -> list[dict]:
    response = await client.generate(
        contents=str([item["id"] for item in batch]),
        label="try_config_batch",
        call_index=call_index,
        n_items=len(batch),
    )
    return [
        {"id": item["id"], "output": f"result-for-{item['id']}"}
        for item in batch
    ]


async def run_standard(client: GeminiClient) -> None:
    for i, prompt in enumerate(PROMPTS, start=1):
        response = await client.generate(prompt, label="try_config_call", call_index=i)
        print(f"  call {i}: {response.text!r}")


async def run_batched(client: GeminiClient) -> None:
    output_path = f"{MY_CONFIG.log_dir}/{MY_CONFIG.log_name}_output.jsonl"
    await client.run_batches(
        ITEMS,
        id_fn=lambda it: it["id"],
        process_fn=_process_fn,
        output_path=output_path,
    )
    print(f"  batch output written to: {output_path}")


async def main() -> None:
    print(f"Config: model={MY_CONFIG.model!r} mode={MY_CONFIG.mode.value} "
          f"resumable={MY_CONFIG.resumable} thinking_budget={MY_CONFIG.thinking_budget} "
          f"thinking_level={MY_CONFIG.thinking_level_value!r}")

    client = offline_client(MY_CONFIG, responder=fake_responder)

    if MY_CONFIG.mode == GenerationMode.STANDARD:
        await run_standard(client)
    else:
        await run_batched(client)

    print(f"\n{client.cost_logger.summary()}")
    print(f"log file: {client.cost_logger.log_path}")
    print(f"total logged entries this file now has: {len(client.cost_logger.data['logs'])}")
    if MY_CONFIG.resumable:
        print("(resumable=True: run this script again -- entries should ADD to this count, not reset it)")
    else:
        print("(resumable=False: run this script again -- a NEW timestamped file should appear, this one untouched)")


if __name__ == "__main__":
    asyncio.run(main())
