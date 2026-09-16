"""
client.py

Thin wrapper around google.genai that:

  - Applies GeminiConfig's model + thinking setting to every call, so a
    caller can never "forget" to set thinking_config -- the exact gap that
    let one script in the codebase this module replaces silently run a
    thinking-capable model with its (uncosted, un-audited) default
    thinking behavior. Which parameter gets sent (`thinking_level` for
    Gemini 3.0+, the legacy `thinking_budget` for the 2.5 family) follows
    from the config, which has already validated the pairing against the
    model -- so exactly one is ever put on the wire.
  - Retries transient failures with exponential backoff.
  - In batched mode (`run_batches`), runs many calls concurrently (bounded
    by `max_concurrency`) with per-item resumable checkpointing: completed
    batches are flushed to output_path immediately, and already-done ids
    are skipped on restart -- a mid-run crash only replays in-flight work,
    never previously-written batches.
  - Logs every call's real cost (tiered pricing + thinking tokens) via
    CostLogger automatically -- callers never touch pricing math directly.
"""

from __future__ import annotations

import asyncio
import inspect
import json
from pathlib import Path
from typing import Any, Awaitable, Callable, TypeVar

from google import genai
from google.genai import types as genai_types

from .config import GeminiConfig
from .logger import CostLogger
from .utils import load_api_key

T = TypeVar("T")


def _require_thinking_level_support() -> None:
    """Fail with an actionable message if the installed google-genai is old
    enough that ThinkingConfig has no `thinking_level` field.

    Without this the SDK raises a bare pydantic "unexpected keyword"
    somewhere inside the request builder, which reads like a bug in this
    module rather than what it is: an SDK predating the parameter that
    every Gemini 3.0+ model now requires.
    """
    fields = getattr(genai_types.ThinkingConfig, "model_fields", None)
    if fields is not None and "thinking_level" not in fields:
        raise RuntimeError(
            "The installed google-genai SDK's ThinkingConfig has no "
            "`thinking_level` field, so thinking depth cannot be set on Gemini "
            "3.0+ models. Upgrade the SDK (e.g. `uv pip install -U google-genai`)."
        )


class PartialBatchError(Exception):
    """Raised by a `process_fn` that failed partway through a batch but has
    already-completed rows worth keeping.

    Why this exists: if a process_fn makes several `generate()` calls per
    batch and dies on (say) the fourth, the first three were really sent and
    really billed. Without a way to hand those rows back, `run_batches`
    would write nothing for the batch, the whole batch would replay on the
    next run, and those three calls would be paid for twice. Raise this
    instead of a bare exception and the completed rows are persisted (so
    they're skipped on resume) while the batch's remaining items are still
    retried.

        raise PartialBatchError(rows_done, cause=exc)
    """

    def __init__(self, rows: list[dict], cause: BaseException | None = None) -> None:
        super().__init__(
            f"batch partially completed: {len(rows)} row(s) done before failure"
            + (f" -- {type(cause).__name__}: {cause}" if cause else "")
        )
        self.rows = rows
        self.cause = cause


class GeminiClient:
    def __init__(self, config: GeminiConfig, api_key: str | None = None) -> None:
        self.config = config
        api_key = api_key or load_api_key()
        if not api_key:
            raise RuntimeError(
                "No Gemini API key found -- set GEMINI_API_KEY in the environment "
                "or a .env file (searched from the current working directory "
                "upward), or pass api_key= explicitly to GeminiClient()."
            )
        self._client = genai.Client(api_key=api_key)
        self.cost_logger = CostLogger(config)

    def _generation_config(
        self,
        response_mime_type: str | None,
        response_schema: Any,
        extra_config: dict | None,
    ) -> genai_types.GenerateContentConfig:
        kwargs: dict = dict(extra_config or {})
        if response_mime_type:
            kwargs["response_mime_type"] = response_mime_type
        if response_schema is not None:
            kwargs["response_schema"] = response_schema
        # Exactly one thinking parameter, never both: GeminiConfig has
        # already rejected the combinations the API would 400 on or ignore,
        # so this only has to pick whichever one the config carries.
        if self.config.thinking_level is not None:
            _require_thinking_level_support()
            kwargs["thinking_config"] = genai_types.ThinkingConfig(
                thinking_level=self.config.thinking_level_value
            )
        elif self.config.thinking_budget is not None:
            kwargs["thinking_config"] = genai_types.ThinkingConfig(
                thinking_budget=self.config.thinking_budget
            )
        return genai_types.GenerateContentConfig(**kwargs)

    async def generate(
        self,
        contents: str,
        *,
        response_mime_type: str | None = None,
        response_schema: Any = None,
        extra_config: dict | None = None,
        label: str = "call",
        call_index: int = 1,
        n_items: int = 1,
        log_extra: dict | None = None,
    ):
        """One Gemini call, with retries and automatic cost logging applied.

        Returns the raw google-genai response on success. Raises RuntimeError
        after `config.max_retries` failed attempts -- usage for failed
        attempts is never billed (Gemini doesn't charge for calls that
        errored out before returning), so nothing is logged for them beyond
        the error itself.
        """
        gen_config = self._generation_config(response_mime_type, response_schema, extra_config)

        last_exc: Exception | None = None
        for attempt in range(self.config.max_retries):
            try:
                response = await asyncio.to_thread(
                    self._client.models.generate_content,
                    model=self.config.model,
                    contents=contents,
                    config=gen_config,
                )
            except Exception as e:  # noqa: BLE001 -- retry any transient failure, surface after exhausting attempts
                last_exc = e
                if attempt < self.config.max_retries - 1:
                    await asyncio.sleep(self.config.retry_base_delay_s * (2 ** attempt))
                continue

            # The call returned, so Google has already billed it. Logging
            # happens OUTSIDE the retry try/except on purpose: if record()
            # raised in here (e.g. a non-JSON-serialisable value in
            # log_extra, or a full disk), the retry loop would treat an
            # already-paid-for call as a failure and re-send it -- burning
            # real money on every attempt and then reporting the call as
            # failed. A logging failure now propagates as itself, and the
            # call is never repeated.
            self.cost_logger.record(call_index, label, n_items, response.usage_metadata, extra=log_extra)
            return response
        raise RuntimeError(
            f"Gemini call ({label}) failed after {self.config.max_retries} attempts"
        ) from last_exc

    async def run_batches(
        self,
        items: list[T],
        *,
        id_fn: Callable[[T], str],
        process_fn: Callable[["GeminiClient", list[T], int], Awaitable[list[dict]]],
        output_path: str | Path,
        id_field: str = "id",
        error_log_path: str | Path | None = None,
    ) -> None:
        """Resumable, concurrently-dispatched batch runner.

        `process_fn(client, batch, call_index)` must call `client.generate(...)`
        itself (so its cost gets logged) and return the list of JSON-serialisable
        row dicts to write -- this module makes no assumption about your prompt
        or response schema. Each returned row must contain `id_field` so it can
        be recognised as done on a future resumed run.

        Granularity note: a single Gemini call is atomic (no partial/streamed
        results), so the finest resumability granularity possible is "did this
        batch's call return," not "which individual item inside a still
        in-flight call succeeded." A batch that's mid-flight when the process
        dies is retried in full on the next run; a batch that already
        returned is written immediately and never resent.

        Partial batches: if your `process_fn` makes MORE THAN ONE
        `generate()` call per batch, a failure partway through would
        otherwise throw away the calls that already succeeded (and were
        already billed), replaying -- and re-paying for -- them next run.
        Two ways to avoid that:

          1. Make `process_fn` an async generator that `yield`s row-lists as
             sub-work completes. Each yield is checkpointed to output_path
             immediately, so only genuinely unfinished work replays.

          2. Catch the failure and `raise PartialBatchError(rows_done, cause)`
             -- the completed rows are persisted, the rest retry next run.

        A process_fn making a single call per batch needs neither; returning
        a plain list is already all-or-nothing and safe.
        """
        output_path = Path(output_path)
        done_ids = self._load_done_ids(output_path, id_field) if self.config.resumable else set()
        pending = [it for it in items if id_fn(it) not in done_ids]
        if not pending:
            print(f"All {len(items)} items already done -- nothing to do.")
            return
        print(f"{len(done_ids)} already done, {len(pending)} remaining (of {len(items)} total)")

        bs = self.config.batch_size
        batches = [pending[i:i + bs] for i in range(0, len(pending), bs)]
        sem = asyncio.Semaphore(self.config.max_concurrency)
        error_log = open(error_log_path, "a", buffering=1) if error_log_path else None

        def _log_error(msg: str) -> None:
            print(f"  [ERROR] {msg}", flush=True)
            if error_log:
                error_log.write(msg + "\n")

        async def _run_one(batch: list[T], idx: int) -> int:
            """Run one batch and persist its rows as soon as they exist.

            Writing happens here rather than in the collector loop so that
            an async-generator process_fn can checkpoint incrementally, and
            so a PartialBatchError's completed rows survive the failure.
            _append_jsonl is fully synchronous, so concurrent batches can
            never interleave mid-row on the event loop.
            """
            written = 0
            async with sem:
                try:
                    result = process_fn(self, batch, idx)
                    if inspect.isasyncgen(result):
                        # process_fn yields row-lists as sub-work completes;
                        # each yield is checkpointed immediately.
                        async for rows in result:
                            if rows:
                                self._append_jsonl(output_path, rows)
                                written += len(rows)
                    else:
                        rows = await result
                        if rows:
                            self._append_jsonl(output_path, rows)
                            written += len(rows)
                except PartialBatchError as e:
                    if e.rows:
                        self._append_jsonl(output_path, e.rows)
                        written += len(e.rows)
                    _log_error(
                        f"Batch {idx}: PARTIAL -- kept {written} completed row(s), "
                        f"remaining items retry on next run -- {e}"
                    )
                except Exception as e:  # noqa: BLE001 -- process_fn/generate() already retried internally
                    if written:
                        _log_error(
                            f"Batch {idx}: FAILED after writing {written} row(s) -- "
                            f"{type(e).__name__}: {e} -- remaining items retry on next run"
                        )
                    else:
                        _log_error(f"Batch {idx}: FAILED -- {type(e).__name__}: {e} -- will retry on next run")
            return written

        # Continue call_index from the calls this log has already recorded,
        # so a resumed run doesn't restart at 1 and produce duplicate
        # call_index values inside one resumable cost log.
        base_index = self.cost_logger.data["priceResults"]["total_calls"]
        tasks = [asyncio.ensure_future(_run_one(b, base_index + i + 1)) for i, b in enumerate(batches)]
        completed = 0
        try:
            for coro in asyncio.as_completed(tasks):
                n_written = await coro
                completed += 1
                print(f"  [{completed}/{len(batches)}] batch done -- wrote {n_written} rows", flush=True)
        except BaseException:
            # Covers KeyboardInterrupt, cancellation, and a failure to write
            # results. Any still-pending batch is cancelled rather than left
            # orphaned (which would otherwise keep running against a
            # half-torn-down runner and log "Task was destroyed but it is
            # pending"). Completed batches are already flushed to disk.
            print("\nInterrupted -- completed batches are already saved; rerun to resume.")
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise
        finally:
            if error_log:
                error_log.close()

    @staticmethod
    def _load_done_ids(output_path: Path, id_field: str) -> set:
        if not output_path.exists():
            return set()
        done: set = set()
        with output_path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    done.add(json.loads(line)[id_field])
                except (json.JSONDecodeError, KeyError):
                    continue
        return done

    @staticmethod
    def _append_jsonl(output_path: Path, rows: list[dict]) -> None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("a", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
