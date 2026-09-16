"""
example_usage.py

Four runnable examples:
  1. A single STANDARD-mode call against gemini-2.5-flash (flat pricing +
     discounted cache reads).
  2. A resumable concurrent run of real-time calls (`run_batches`) against
     gemini-3.1-pro-preview (tiered pricing + thinking_level), one call per
     batch, generating short sentences for a handful of topics,
     checkpointed to output.jsonl.
  3. The same runner making SEVERAL real-time calls per batch, showing how
     to checkpoint partially-completed batches so a mid-batch failure
     doesn't re-bill the calls that already succeeded.
  4. The same sentence-generation work through the real Gemini Batch API
     (`run_batch_job`, mode=BATCHED): half price, asynchronous, and safe to
     Ctrl+C and rerun -- the rerun re-attaches to the running job.

Run from this directory (or anywhere, as long as GEMINI_API_KEY is set or
a .env file with it is findable from the cwd upward):

    python example_usage.py standard
    python example_usage.py batched
    python example_usage.py batched-multi
    python example_usage.py batch-api

NOTE: these make real, billed API calls. For an entirely offline dry run of
the same machinery, see tests/try_config.py and tests/mock_run_demo.py.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import List

from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gemini_cost_client import GeminiClient, GeminiConfig, GenerationMode, TieredPricing, split_count


async def run_standard() -> None:
    config = GeminiConfig(
        model="gemini-2.5-flash",
        pricing=TieredPricing(
            input_price_per_m=0.30, output_price_per_m=2.50,
            # Cached prompt tokens are a subset of the prompt and are billed
            # far cheaper than fresh input -- omit these and a cache-heavy
            # run's logged cost will overstate what you're actually charged.
            cache_read_price_per_m=0.03,                          # text / image / video
            cache_read_price_per_m_by_modality={"audio": 0.10},   # drop if you never send audio
        ),
        # Hourly rent for keeping an explicit cache alive (separate charge
        # from cache reads). Only needed if you call record_cache_storage().
        cache_storage_price_per_m_hour=1.00,
        # gemini-2.5-flash is the legacy generation, so thinking depth here is
        # a token budget, NOT thinking_level (which 2.5 models don't accept):
        #     thinking_budget=-1     # dynamic
        #     thinking_budget=0      # thinking off
        #     thinking_budget=512    # fixed cap
        # Left unset below, so no thinking_config is sent at all.
        mode=GenerationMode.STANDARD,
        resumable=False,          # one-off script run -- own timestamped log file
        log_dir="cost_logs",
        log_name="example_standard",
    )
    client = GeminiClient(config)

    response = await client.generate(
        "Say hello in Punjabi (Shahmukhi script), one short sentence.",
        label="hello_world",
    )
    print(response.text)
    print(client.cost_logger.summary())


async def run_batched() -> None:
    class Sentences(BaseModel):
        sentences: List[str]

    config = GeminiConfig(
        model="gemini-3.1-pro-preview",
        pricing=TieredPricing(
            input_price_per_m=2.00, output_price_per_m=12.00,
            input_price_per_m_high=4.00, output_price_per_m_high=18.00,
            # Cache reads tier on the same 200k prompt-token threshold.
            cache_read_price_per_m=0.20,
            cache_read_price_per_m_high=0.40,
            high_tier_token_threshold=200_000,
        ),
        cache_storage_price_per_m_hour=4.50,
        # gemini-3.1-pro-preview is a 3.0+ model, so thinking depth is set with
        # thinking_level, not the legacy thinking_budget (which 3.0+ models
        # ignore -- passing it here raises ThinkingParameterError rather than
        # letting an uncapped run bill you).
        # "minimal"/"low" to cut spend, "high" for harder reasoning; omit
        # entirely to get the API default, "medium".
        thinking_level="high",
        mode=GenerationMode.STANDARD,  # run_batches() makes real-time calls
        max_per_call=10,
        batch_size=1,              # each work item is already one full call
        max_concurrency=5,
        resumable=True,            # safe to re-run; already-done ids are skipped
        log_dir="cost_logs",
        log_name="example_batched",
    )
    client = GeminiClient(config)

    topics = ["weather", "food", "travel", "family", "work"]
    work_items = [{"id": t, "topic": t, "n": 10} for t in topics]

    # One generate() call per batch, so returning a plain list is already
    # all-or-nothing: there's no partially-completed, already-billed work a
    # failure could throw away. See run_batched_multi_call() below for the
    # shape that does need partial-batch handling.
    async def process_fn(client: GeminiClient, batch: list[dict], call_index: int) -> list[dict]:
        item = batch[0]  # batch_size=1
        response = await client.generate(
            f"Write {item['n']} short standalone sentences about {item['topic']}.",
            response_mime_type="application/json",
            response_schema=Sentences,
            label=item["topic"],
            call_index=call_index,
            n_items=item["n"],
        )
        parsed: Sentences = response.parsed
        return [
            {"id": item["id"], "topic": item["topic"], "text": s}
            for s in (parsed.sentences if parsed else [])
        ]

    await client.run_batches(
        work_items,
        id_fn=lambda it: it["id"],
        process_fn=process_fn,
        output_path="output.jsonl",
        error_log_path="output.errors.log",
    )
    print(client.cost_logger.summary())


async def run_batched_multi_call() -> None:
    """Several generate() calls per batch -- the shape where a mid-batch
    failure would otherwise re-bill the calls that already succeeded.

    Written as an async generator: each `yield` is checkpointed to
    output_path the moment it happens, so if call 3 of 5 dies, the two rows
    already paid for are kept and only the remaining items replay next run.
    (The alternative, for a plain coroutine, is to catch the error and
    `raise PartialBatchError(rows_done, cause=e)`.)
    """
    config = GeminiConfig(
        model="gemini-2.5-flash",
        pricing=TieredPricing(
            input_price_per_m=0.30, output_price_per_m=2.50,
            cache_read_price_per_m=0.03,
        ),
        mode=GenerationMode.STANDARD,  # run_batches() makes real-time calls
        batch_size=5,              # 5 items -> 5 separate calls inside one batch
        max_concurrency=3,
        resumable=True,
        log_dir="cost_logs",
        log_name="example_batched_multi",
    )
    client = GeminiClient(config)

    topics = ["weather", "food", "travel", "family", "work", "school", "market"]
    work_items = [{"id": t, "topic": t} for t in topics]

    async def process_fn(client: GeminiClient, batch: list[dict], call_index: int):
        for item in batch:
            response = await client.generate(
                f"Write one short standalone sentence about {item['topic']}.",
                label=item["topic"],
                call_index=call_index,
            )
            # Checkpointed immediately -- this row is safe even if a later
            # item in the same batch fails.
            yield [{"id": item["id"], "topic": item["topic"], "text": response.text}]

    await client.run_batches(
        work_items,
        id_fn=lambda it: it["id"],
        process_fn=process_fn,
        output_path="output_multi.jsonl",
        error_log_path="output_multi.errors.log",
    )
    print(client.cost_logger.summary())


async def run_batch_api() -> None:
    """The real Gemini Batch API. Same work as run_batched(), but submitted
    as one asynchronous job billed at the batch rate (50% by default).

    A job can take minutes to hours. The run blocks until it finishes; if
    you stop it, the job keeps running server-side, and rerunning this same
    function re-attaches to it (recorded in output_batch.jsonl.batch_jobs.json)
    rather than submitting -- and paying for -- the work again.
    """

    class Sentences(BaseModel):
        sentences: List[str]

    config = GeminiConfig(
        model="gemini-3.1-pro-preview",
        pricing=TieredPricing(
            input_price_per_m=2.00, output_price_per_m=12.00,
            input_price_per_m_high=4.00, output_price_per_m_high=18.00,
            cache_read_price_per_m=0.20,
            cache_read_price_per_m_high=0.40,
            high_tier_token_threshold=200_000,
            batch_price_multiplier=0.5,  # batch requests bill at half the real-time rate
        ),
        thinking_level="high",
        mode=GenerationMode.BATCHED,     # required for run_batch_job()
        batch_size=1,                    # items per request
        max_requests_per_job=None,       # everything in one job
        batch_poll_interval_s=60.0,
        resumable=True,
        log_dir="cost_logs",
        log_name="example_batch_api",    # its own log: batch and real-time never share one
    )
    client = GeminiClient(config)

    topics = ["weather", "food", "travel", "family", "work"]
    work_items = [{"id": t, "topic": t, "n": 10} for t in topics]

    await client.run_batch_job(
        work_items,
        id_fn=lambda it: it["id"],
        request_fn=lambda batch: f"Write {batch[0]['n']} short standalone sentences about {batch[0]['topic']}.",
        result_fn=lambda batch, response: [
            {"id": batch[0]["id"], "topic": batch[0]["topic"], "text": s}
            for s in (response.parsed.sentences if response.parsed else [])
        ],
        response_mime_type="application/json",
        response_schema=Sentences,
        output_path="output_batch.jsonl",
        error_log_path="output_batch.errors.log",
    )
    print(client.cost_logger.summary())


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "standard"
    if mode == "standard":
        asyncio.run(run_standard())
    elif mode == "batched":
        asyncio.run(run_batched())
    elif mode == "batched-multi":
        asyncio.run(run_batched_multi_call())
    elif mode == "batch-api":
        asyncio.run(run_batch_api())
    else:
        raise SystemExit("usage: python example_usage.py [standard|batched|batched-multi|batch-api]")
