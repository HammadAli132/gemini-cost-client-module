"""
Standalone, fully-offline demo script (not part of the pytest suite) that
exercises all four generation-logging combinations against a fake
google-genai backend and writes real files to ./cost_logs/, so you can open
them and see exactly what a run produces:

  1. standard mode,  resumable=True   (single run)      -> run appends
  2. standard mode,  resumable=True   (simulated restart) -> proves append,
     not overwrite, across a process restart
  3. standard mode,  resumable=False  (two separate runs) -> two separate
     timestamped files, neither touches the other
  4. batched mode,   resumable=True   (run_batches, then resumed)
  5. batched mode,   resumable=False  (run_batches, one-off)

No network access is made -- GeminiClient._client is swapped for a fake
that returns canned usage_metadata synchronously.

Run with:  uv run python tests/mock_run_demo.py
"""

from __future__ import annotations

import asyncio
import shutil
from pathlib import Path
from types import SimpleNamespace

from gemini_cost_client.client import GeminiClient
from gemini_cost_client.config import GeminiConfig, GenerationMode, TieredPricing

from fake_backend import offline_client as _offline_client

LOG_DIR = Path(__file__).resolve().parent.parent / "cost_logs" / "mock_demo"


def _growing_responder(call_number: int, **_kwargs) -> SimpleNamespace:
    """Usage grows a bit each call, alternating thinking tokens on -- matches
    this script's original fake so the printed numbers stay the same."""
    return SimpleNamespace(
        text=f"fake-response-{call_number}",
        usage_metadata=SimpleNamespace(
            prompt_token_count=1000 + call_number * 10,
            cached_content_token_count=0,
            candidates_token_count=200,
            thoughts_token_count=50 if call_number % 2 == 0 else 0,
        ),
    )


def offline_client(config: GeminiConfig) -> GeminiClient:
    return _offline_client(config, responder=_growing_responder)


PRICING = TieredPricing(
    input_price_per_m=2.0,
    output_price_per_m=12.0,
    input_price_per_m_high=4.0,
    output_price_per_m_high=18.0,
    high_tier_token_threshold=200_000,
)


async def demo_standard_resumable():
    print("\n== 1+2. STANDARD mode, resumable=True (run, then simulated restart) ==")
    cfg = GeminiConfig(
        model="gemini-2.5-flash",
        pricing=PRICING,
        thinking_budget=-1,
        mode=GenerationMode.STANDARD,
        resumable=True,
        log_dir=str(LOG_DIR),
        log_name="standard_resumable",
    )
    client = offline_client(cfg)
    for i in range(3):
        await client.generate(f"prompt {i}", label="standard_call", call_index=i + 1)
    print(f"  first process: {client.cost_logger.summary()}")

    # Simulate a restart: brand new GeminiClient, same log_dir/log_name.
    client2 = offline_client(cfg)
    for i in range(3, 5):
        await client2.generate(f"prompt {i}", label="standard_call", call_index=i + 1)
    print(f"  after restart: {client2.cost_logger.summary()}")
    print(f"  log file: {client2.cost_logger.log_path}")
    print(f"  total logged entries: {len(client2.cost_logger.data['logs'])} (expect 5, all preserved)")


async def demo_standard_non_resumable():
    print("\n== 3. STANDARD mode, resumable=False (two independent runs) ==")
    cfg = GeminiConfig(
        model="gemini-2.5-flash",
        pricing=PRICING,
        mode=GenerationMode.STANDARD,
        resumable=False,
        log_dir=str(LOG_DIR),
        log_name="standard_nonresumable",
    )
    client_a = offline_client(cfg)
    await client_a.generate("run A prompt", label="run_a")
    print(f"  run A file: {client_a.cost_logger.log_path.name}")

    client_b = offline_client(cfg)
    await client_b.generate("run B prompt", label="run_b")
    print(f"  run B file: {client_b.cost_logger.log_path.name}")
    print(f"  distinct files: {client_a.cost_logger.log_path != client_b.cost_logger.log_path}")


async def _process_fn(client: GeminiClient, batch: list[dict], call_index: int) -> list[dict]:
    response = await client.generate(
        contents=str([item["id"] for item in batch]),
        label="batched_call",
        call_index=call_index,
        n_items=len(batch),
    )
    return [
        {"id": item["id"], "output": f"result-for-{item['id']}", "prompt_tokens": response.usage_metadata.prompt_token_count}
        for item in batch
    ]


async def demo_batched_resumable():
    print("\n== 4. BATCHED mode, resumable=True (run_batches, then resumed) ==")
    cfg = GeminiConfig(
        model="gemini-2.5-flash",
        pricing=PRICING,
        mode=GenerationMode.BATCHED,
        batch_size=2,
        max_concurrency=3,
        resumable=True,
        log_dir=str(LOG_DIR),
        log_name="batched_resumable",
    )
    output_path = LOG_DIR / "batched_resumable_output.jsonl"
    items = [{"id": f"item-{i}"} for i in range(6)]

    client = offline_client(cfg)
    await client.run_batches(items, id_fn=lambda it: it["id"], process_fn=_process_fn, output_path=output_path)

    # Resume with 4 more items -- the first 6 must be skipped, not redone.
    client2 = offline_client(cfg)
    more_items = items + [{"id": f"item-{i}"} for i in range(6, 10)]
    await client2.run_batches(more_items, id_fn=lambda it: it["id"], process_fn=_process_fn, output_path=output_path)

    rows = output_path.read_text().splitlines()
    print(f"  output rows on disk: {len(rows)} (expect 10, 6 original + 4 new, none duplicated)")
    print(f"  cost log: {client2.cost_logger.log_path}")


async def demo_batched_non_resumable():
    print("\n== 5. BATCHED mode, resumable=False ==")
    cfg = GeminiConfig(
        model="gemini-2.5-flash",
        pricing=PRICING,
        mode=GenerationMode.BATCHED,
        batch_size=3,
        max_concurrency=2,
        resumable=False,
        log_dir=str(LOG_DIR),
        log_name="batched_nonresumable",
    )
    output_path = LOG_DIR / "batched_nonresumable_output.jsonl"
    items = [{"id": f"item-{i}"} for i in range(5)]

    client = offline_client(cfg)
    await client.run_batches(items, id_fn=lambda it: it["id"], process_fn=_process_fn, output_path=output_path)
    print(f"  cost log: {client.cost_logger.log_path}")
    print(f"  output rows: {len(output_path.read_text().splitlines())} (expect 5)")


async def main():
    if LOG_DIR.exists():
        shutil.rmtree(LOG_DIR)
    LOG_DIR.mkdir(parents=True)

    await demo_standard_resumable()
    await demo_standard_non_resumable()
    await demo_batched_resumable()
    await demo_batched_non_resumable()

    print(f"\nAll mock logs written under: {LOG_DIR}")
    print("Files created:")
    for p in sorted(LOG_DIR.iterdir()):
        print(f"  {p.name}")


if __name__ == "__main__":
    asyncio.run(main())
