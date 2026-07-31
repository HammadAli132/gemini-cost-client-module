"""
Tests for GeminiClient.run_batches() -- resumable, concurrently-dispatched
batch runner (batched generation mode). Fully offline: process_fn calls
client.generate() against the FakeGenaiClient, never real google.genai.
"""

from __future__ import annotations

import asyncio
import json

from tests.conftest import make_config

from gemini_cost_client.client import PartialBatchError
from gemini_cost_client.config import GenerationMode


async def _process_fn(client, batch, call_index):
    """Simulates packing several items into one Gemini call (batched mode):
    one client.generate() call per batch, returns one output row per item."""
    response = await client.generate(
        contents=json.dumps([item["id"] for item in batch]),
        label="batch",
        call_index=call_index,
        n_items=len(batch),
    )
    return [
        {"id": item["id"], "result": f"processed-{item['id']}", "usage": response.usage_metadata.prompt_token_count}
        for item in batch
    ]


def _items(n: int) -> list[dict]:
    return [{"id": f"item-{i}"} for i in range(n)]


def _read_jsonl(path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def test_run_batches_writes_all_rows_standard_run(build_client, tmp_path, flat_pricing):
    config = make_config(
        tmp_path, flat_pricing, mode=GenerationMode.BATCHED, batch_size=2, max_concurrency=2
    )
    client = build_client(config)
    output_path = tmp_path / "output.jsonl"

    asyncio.run(
        client.run_batches(
            _items(5),
            id_fn=lambda it: it["id"],
            process_fn=_process_fn,
            output_path=output_path,
        )
    )

    rows = _read_jsonl(output_path)
    assert len(rows) == 5
    assert {r["id"] for r in rows} == {f"item-{i}" for i in range(5)}
    # 5 items at batch_size=2 -> 3 batches -> 3 logged calls
    assert client.cost_logger.data["priceResults"]["total_calls"] == 3


def test_run_batches_resumable_skips_already_done_ids_on_restart(build_client, tmp_path, flat_pricing):
    config = make_config(
        tmp_path, flat_pricing, mode=GenerationMode.BATCHED, batch_size=1,
        max_concurrency=1, resumable=True,
    )
    output_path = tmp_path / "output.jsonl"

    client1 = build_client(config)
    asyncio.run(
        client1.run_batches(
            _items(3), id_fn=lambda it: it["id"], process_fn=_process_fn, output_path=output_path
        )
    )
    assert len(_read_jsonl(output_path)) == 3
    calls_written = list(client1._client.models.calls)

    # "Restart": new client/process, same output_path, more items (some old, some new).
    client2 = build_client(config)
    asyncio.run(
        client2.run_batches(
            _items(5), id_fn=lambda it: it["id"], process_fn=_process_fn, output_path=output_path
        )
    )

    rows = _read_jsonl(output_path)
    assert len(rows) == 5, "previously-done rows must remain, only new ones appended"
    assert {r["id"] for r in rows} == {f"item-{i}" for i in range(5)}
    # only the 2 new items (item-3, item-4) should have triggered new Gemini calls
    assert len(client2._client.models.calls) == 2
    assert len(calls_written) == 3  # sanity: first run made exactly 3 calls


def test_run_batches_non_resumable_ignores_existing_output_and_redoes_all(build_client, tmp_path, flat_pricing):
    """resumable=False must not skip ids already present in output_path --
    it has no notion of 'already done'."""
    config = make_config(
        tmp_path, flat_pricing, mode=GenerationMode.BATCHED, batch_size=1,
        max_concurrency=1, resumable=False,
    )
    output_path = tmp_path / "output.jsonl"
    # Pre-seed output_path as if a previous (unrelated) run wrote it.
    output_path.write_text(json.dumps({"id": "item-0", "result": "stale"}) + "\n")

    client = build_client(config)
    asyncio.run(
        client.run_batches(
            _items(3), id_fn=lambda it: it["id"], process_fn=_process_fn, output_path=output_path
        )
    )

    rows = _read_jsonl(output_path)
    # item-0 appended again (duplicate) since resumable=False never treats
    # existing output as "done" -- documents actual (not overwriting) behavior.
    assert len([r for r in rows if r["id"] == "item-0"]) == 2
    assert len(rows) == 4  # 1 stale + 3 fresh
    assert len(client._client.models.calls) == 3, "resumable=False re-processes every item"


def test_run_batches_all_done_makes_no_calls(build_client, tmp_path, flat_pricing, capsys):
    config = make_config(
        tmp_path, flat_pricing, mode=GenerationMode.BATCHED, batch_size=1, resumable=True
    )
    output_path = tmp_path / "output.jsonl"
    output_path.write_text(
        "\n".join(json.dumps({"id": f"item-{i}", "result": "x"}) for i in range(3)) + "\n"
    )

    client = build_client(config)
    asyncio.run(
        client.run_batches(
            _items(3), id_fn=lambda it: it["id"], process_fn=_process_fn, output_path=output_path
        )
    )
    assert len(client._client.models.calls) == 0
    assert client.cost_logger.data["priceResults"]["total_calls"] == 0


def test_call_index_continues_across_resumed_runs(build_client, tmp_path, flat_pricing):
    """Regression test: call_index used to restart at 0 on every run, so a
    resumable cost log ended up with duplicate call_index values ([0,1,0,1])
    and couldn't be ordered or deduped by it."""
    config = make_config(
        tmp_path, flat_pricing, mode=GenerationMode.BATCHED, batch_size=1,
        max_concurrency=1, resumable=True,
    )
    output_path = tmp_path / "output.jsonl"

    client1 = build_client(config)
    asyncio.run(
        client1.run_batches(
            _items(2), id_fn=lambda it: it["id"], process_fn=_process_fn, output_path=output_path
        )
    )
    client2 = build_client(config)
    asyncio.run(
        client2.run_batches(
            _items(4), id_fn=lambda it: it["id"], process_fn=_process_fn, output_path=output_path
        )
    )

    indices = [e["call_index"] for e in client2.cost_logger.data["logs"]]
    assert indices == [1, 2, 3, 4], f"expected a continuing sequence, got {indices}"
    assert len(indices) == len(set(indices)), "call_index values must be unique in one log"


def test_run_batches_failed_batch_is_not_written_and_retried_next_run(build_client, tmp_path, flat_pricing):
    config = make_config(
        tmp_path, flat_pricing, mode=GenerationMode.BATCHED, batch_size=1,
        max_concurrency=1, resumable=True, max_retries=1, retry_base_delay_s=0.0,
    )
    output_path = tmp_path / "output.jsonl"

    attempts_for_item1 = {"n": 0}

    async def flaky_process_fn(client, batch, call_index):
        if batch[0]["id"] == "item-1":
            attempts_for_item1["n"] += 1
            if attempts_for_item1["n"] <= 1:
                raise ConnectionError("simulated failure mid-batch")
        return await _process_fn(client, batch, call_index)

    client = build_client(config)
    asyncio.run(
        client.run_batches(
            _items(3), id_fn=lambda it: it["id"], process_fn=flaky_process_fn, output_path=output_path
        )
    )

    rows = _read_jsonl(output_path)
    ids_written = {r["id"] for r in rows}
    assert ids_written == {"item-0", "item-2"}, "the failed batch's item must not appear yet"

    # Resume: only item-1 should be reprocessed.
    client2 = build_client(config)
    asyncio.run(
        client2.run_batches(
            _items(3), id_fn=lambda it: it["id"], process_fn=_process_fn, output_path=output_path
        )
    )
    rows_after = _read_jsonl(output_path)
    assert {r["id"] for r in rows_after} == {"item-0", "item-1", "item-2"}
    assert len(client2._client.models.calls) == 1


# --------------------------------------------------------------------------
# Partial-batch checkpointing (avoids re-paying for calls that succeeded)
# --------------------------------------------------------------------------

async def _multi_call_process_fn(client, batch, call_index):
    """A process_fn that makes ONE generate() call PER ITEM -- the shape
    where a mid-batch failure would otherwise re-bill succeeded calls."""
    rows = []
    for item in batch:
        await client.generate(item["id"], label="multi", call_index=call_index)
        rows.append({"id": item["id"], "result": "ok"})
    return rows


def test_partial_batch_error_persists_completed_rows(build_client, tmp_path, flat_pricing):
    """Regression test for the re-billing gap: a batch that dies partway
    keeps the rows it already paid for, so they aren't re-sent next run."""
    config = make_config(
        tmp_path, flat_pricing, mode=GenerationMode.BATCHED, batch_size=4,
        max_concurrency=1, resumable=True,
    )
    output_path = tmp_path / "output.jsonl"

    async def flaky(client, batch, call_index):
        rows = []
        try:
            for item in batch:
                if item["id"] == "item-2":
                    raise ConnectionError("died mid-batch")
                await client.generate(item["id"], label="multi", call_index=call_index)
                rows.append({"id": item["id"], "result": "ok"})
        except ConnectionError as e:
            raise PartialBatchError(rows, cause=e) from e
        return rows

    client = build_client(config)
    asyncio.run(
        client.run_batches(
            _items(4), id_fn=lambda it: it["id"], process_fn=flaky, output_path=output_path
        )
    )

    rows = _read_jsonl(output_path)
    assert {r["id"] for r in rows} == {"item-0", "item-1"}, "paid-for rows must be kept"
    calls_first_run = len(client._client.models.calls)
    assert calls_first_run == 2

    # Resume: only the unfinished items are retried -- item-0/1 are NOT re-billed.
    client2 = build_client(config)
    asyncio.run(
        client2.run_batches(
            _items(4), id_fn=lambda it: it["id"], process_fn=_multi_call_process_fn,
            output_path=output_path,
        )
    )
    assert len(client2._client.models.calls) == 2, "must only pay for item-2 and item-3"
    assert {r["id"] for r in _read_jsonl(output_path)} == {f"item-{i}" for i in range(4)}


def test_without_partial_handling_succeeded_calls_are_rebilled(build_client, tmp_path, flat_pricing):
    """Documents the cost of NOT using PartialBatchError: the same failure
    with a bare exception discards paid-for work and re-bills it on resume."""
    config = make_config(
        tmp_path, flat_pricing, mode=GenerationMode.BATCHED, batch_size=4,
        max_concurrency=1, resumable=True,
    )
    output_path = tmp_path / "output.jsonl"

    async def flaky_bare(client, batch, call_index):
        rows = []
        for item in batch:
            if item["id"] == "item-2":
                raise ConnectionError("died mid-batch")
            await client.generate(item["id"], label="multi", call_index=call_index)
            rows.append({"id": item["id"], "result": "ok"})
        return rows

    client = build_client(config)
    asyncio.run(
        client.run_batches(
            _items(4), id_fn=lambda it: it["id"], process_fn=flaky_bare, output_path=output_path
        )
    )
    assert _read_jsonl(output_path) == [], "bare exception discards the batch entirely"
    assert len(client._client.models.calls) == 2, "but those 2 calls were still billed"

    client2 = build_client(config)
    asyncio.run(
        client2.run_batches(
            _items(4), id_fn=lambda it: it["id"], process_fn=_multi_call_process_fn,
            output_path=output_path,
        )
    )
    assert len(client2._client.models.calls) == 4, "all 4 re-sent -- item-0/1 paid for twice"


def test_async_generator_process_fn_checkpoints_incrementally(build_client, tmp_path, flat_pricing):
    """An async-generator process_fn flushes each yielded row-list to disk
    immediately, so a later failure in the same batch keeps earlier work."""
    config = make_config(
        tmp_path, flat_pricing, mode=GenerationMode.BATCHED, batch_size=4,
        max_concurrency=1, resumable=True,
    )
    output_path = tmp_path / "output.jsonl"

    async def streaming(client, batch, call_index):
        for item in batch:
            if item["id"] == "item-3":
                raise ConnectionError("died late in the batch")
            await client.generate(item["id"], label="stream", call_index=call_index)
            yield [{"id": item["id"], "result": "ok"}]

    client = build_client(config)
    asyncio.run(
        client.run_batches(
            _items(4), id_fn=lambda it: it["id"], process_fn=streaming, output_path=output_path
        )
    )

    assert {r["id"] for r in _read_jsonl(output_path)} == {"item-0", "item-1", "item-2"}

    client2 = build_client(config)
    asyncio.run(
        client2.run_batches(
            _items(4), id_fn=lambda it: it["id"], process_fn=_multi_call_process_fn,
            output_path=output_path,
        )
    )
    assert len(client2._client.models.calls) == 1, "only item-3 should be retried"


def test_async_generator_success_path_writes_all_rows(build_client, tmp_path, flat_pricing):
    config = make_config(
        tmp_path, flat_pricing, mode=GenerationMode.BATCHED, batch_size=3,
        max_concurrency=2, resumable=True,
    )
    output_path = tmp_path / "output.jsonl"

    async def streaming(client, batch, call_index):
        for item in batch:
            await client.generate(item["id"], label="stream", call_index=call_index)
            yield [{"id": item["id"], "result": "ok"}]

    client = build_client(config)
    asyncio.run(
        client.run_batches(
            _items(5), id_fn=lambda it: it["id"], process_fn=streaming, output_path=output_path
        )
    )
    assert {r["id"] for r in _read_jsonl(output_path)} == {f"item-{i}" for i in range(5)}
