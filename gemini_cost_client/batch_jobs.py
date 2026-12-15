"""
batch_jobs.py

The Gemini Batch API path (GenerationMode.BATCHED): requests are submitted
as asynchronous server-side batch jobs via `client.batches.create`, polled
until they finish, and their responses collected, cost-logged at the
discounted batch rate, and checkpointed to output_path.

This is a different animal from `GeminiClient.run_batches()`, which fires
many *real-time* calls concurrently at full price. A batch job costs less
but can take hours, so the thing that matters most here is never paying
for the same work twice across restarts. Three mechanisms cover that:

  - Job ledger (`{output_path}.batch_jobs.json`): every job is recorded
    BEFORE it is submitted, under a unique display name, and updated as it
    progresses. A restarted run re-attaches to jobs still in flight instead
    of resubmitting their requests. If a create call fails in a way that
    leaves it unclear whether the job exists (e.g. a timeout after the
    server accepted it), the job is looked up by display name before
    anything is resubmitted.
  - Output rows: an item whose id is already in output_path is never
    requested again -- same rule as run_batches().
  - Cost-log keys: each collected response is logged with its job name and
    request key, so re-collecting a job after a mid-collection crash skips
    responses that were already billed.

Interrupting a run (Ctrl+C) does NOT cancel the server-side jobs -- they're
already queued and will finish either way. Rerun the same script to
re-attach and collect them.
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import os
import uuid
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Awaitable, Callable, TypeVar, Union

from google.genai import _common
from google.genai import batches as genai_batches
from google.genai import types as genai_types

from .config import BatchInput

if TYPE_CHECKING:
    from .client import GeminiClient

T = TypeVar("T")

# Job states, compared as plain strings: the SDK hands back a JobState enum,
# but the ledger stores strings and a test double may too.
SUCCEEDED = "JOB_STATE_SUCCEEDED"
PARTIALLY_SUCCEEDED = "JOB_STATE_PARTIALLY_SUCCEEDED"
RESULT_STATES = {SUCCEEDED, PARTIALLY_SUCCEEDED}
TERMINAL_STATES = RESULT_STATES | {"JOB_STATE_FAILED", "JOB_STATE_CANCELLED", "JOB_STATE_EXPIRED"}

# Ledger statuses (this module's own bookkeeping, not API states).
SUBMITTING = "submitting"   # recorded, create() not yet confirmed
SUBMITTED = "submitted"     # job exists server-side, results not yet collected
COLLECTED = "collected"     # finished and results written -- done for good
ABANDONED = "abandoned"     # failed/cancelled/expired -- its items retry next run


@dataclass
class BatchRequest:
    """What a `request_fn` may return instead of bare contents, when one
    request needs its own generation settings (e.g. a per-request system
    instruction). `extra_config` is merged over run_batch_job's shared
    `extra_config`; thinking settings still always come from GeminiConfig.
    """

    contents: Any
    extra_config: dict | None = None


class BatchJobError(RuntimeError):
    """A batch job couldn't be submitted, or its state couldn't be read,
    after exhausting retries."""


def _state_name(job: Any) -> str:
    state = getattr(job, "state", None)
    return str(getattr(state, "value", state) or "JOB_STATE_UNSPECIFIED")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def request_key(ids: list[str]) -> str:
    """Stable key for the request covering `ids`. Stable across restarts, so
    a re-attached job's responses still map back to the right items."""
    return hashlib.sha1("\x1f".join(ids).encode("utf-8")).hexdigest()[:20]


class JobLedger:
    """Atomic JSON record of every batch job this output_path has submitted."""

    def __init__(self, path: Path, load: bool) -> None:
        self.path = path
        self.jobs: list[dict] = []
        if load and path.exists():
            with path.open(encoding="utf-8") as f:
                self.jobs = json.load(f).get("jobs", [])

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"jobs": self.jobs}, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        tmp.replace(self.path)

    def with_status(self, *statuses: str) -> list[dict]:
        return [job for job in self.jobs if job["status"] in statuses]


class BatchJobRunner:
    def __init__(
        self,
        client: "GeminiClient",
        items: list[T],
        *,
        id_fn: Callable[[T], str],
        request_fn: Callable[[list[T]], Any],
        result_fn: Callable[[list[T], Any], Union[list[dict], Awaitable[list[dict]]]],
        output_path: Path,
        id_field: str,
        error_log_path: str | Path | None,
        response_mime_type: str | None,
        response_schema: Any,
        extra_config: dict | None,
        label: str,
    ) -> None:
        self.client = client
        self.config = client.config
        self.genai = client._client
        self.items = items
        self.id_fn = id_fn
        self.request_fn = request_fn
        self.result_fn = result_fn
        self.output_path = output_path
        self.id_field = id_field
        self.error_log_path = error_log_path
        self.response_mime_type = response_mime_type
        self.response_schema = response_schema
        self.extra_config = extra_config
        self.label = label
        self._error_log = None

        if self.config.resumable:
            ledger_path = output_path.with_name(output_path.name + ".batch_jobs.json")
        else:
            # A fresh run must not read a previous run's ledger, but must not
            # overwrite it either -- it may be the only record of job names
            # that are still running and still billable.
            ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
            ledger_path = output_path.with_name(f"{output_path.name}.batch_jobs_{ts}.json")
        self.ledger = JobLedger(ledger_path, load=self.config.resumable)

    # ------------------------------------------------------------------ run

    async def run(self) -> None:
        ids = [self.id_fn(it) for it in self.items]
        dupes = sorted(i for i, n in Counter(ids).items() if n > 1)
        if dupes:
            raise ValueError(
                f"run_batch_job needs unique item ids; duplicated: {dupes[:5]}"
                + (" ..." if len(dupes) > 5 else "")
            )
        self.items_by_id = dict(zip(ids, self.items))
        self.done_ids = (
            self.client._load_done_ids(self.output_path, self.id_field) if self.config.resumable else set()
        )
        self._call_index = self.client.cost_logger.data["priceResults"]["total_calls"]
        self._error_log = open(self.error_log_path, "a", buffering=1) if self.error_log_path else None

        try:
            await self._reconcile_submitting()

            in_flight = {
                item_id
                for job in self.ledger.with_status(SUBMITTED)
                for req_ids in job["requests"].values()
                for item_id in req_ids
            }
            pending = [it for it, i in zip(self.items, ids) if i not in self.done_ids and i not in in_flight]
            reattached = self.ledger.with_status(SUBMITTED)
            print(
                f"{len(self.done_ids)} already done, {len(in_flight)} in {len(reattached)} running job(s), "
                f"{len(pending)} to submit (of {len(self.items)} total)"
            )
            for job in reattached:
                print(f"  re-attaching to {job['name']} (state {job.get('state')})")

            await self._submit_pending(pending)

            active = self.ledger.with_status(SUBMITTED)
            if not active:
                print("Nothing in flight -- nothing to do.")
                return
            await asyncio.gather(*(self._await_and_collect(job) for job in active))
        except (KeyboardInterrupt, asyncio.CancelledError):
            names = [j["name"] for j in self.ledger.with_status(SUBMITTED)]
            print(
                "\nInterrupted -- batch job(s) keep running server-side and are recorded in "
                f"{self.ledger.path}. Rerun to re-attach and collect: {names}"
            )
            raise
        finally:
            if self._error_log:
                self._error_log.close()

    # --------------------------------------------------------- submission

    async def _submit_pending(self, pending: list[T]) -> None:
        if not pending:
            return
        bs = self.config.batch_size
        requests = [pending[i:i + bs] for i in range(0, len(pending), bs)]
        per_job = self.config.max_requests_per_job or len(requests)
        for start in range(0, len(requests), per_job):
            await self._submit_job(requests[start:start + per_job])

    def _build_inlined_request(self, key: str, batch: list[T]) -> genai_types.InlinedRequest:
        built = self.request_fn(batch)
        if isinstance(built, BatchRequest):
            contents, extra = built.contents, {**(self.extra_config or {}), **(built.extra_config or {})}
        else:
            contents, extra = built, self.extra_config
        return genai_types.InlinedRequest(
            model=self.config.model,
            contents=contents,
            metadata={"key": key},
            config=self.client._generation_config(self.response_mime_type, self.response_schema, extra),
        )

    def _to_wire(self, request: genai_types.InlinedRequest) -> dict:
        """The REST form of one request, produced by the SDK's own converter
        -- the same one batches.create() uses for inline requests -- so the
        JSONL file path sends exactly what the inline path would."""
        wire = genai_batches._InlinedRequest_to_mldev(self.genai._api_client, request)
        return _common.encode_unserializable_types(_common.convert_to_dict(wire))

    async def _submit_job(self, request_batches: list[list[T]]) -> None:
        keyed = {request_key([self.id_fn(it) for it in batch]): batch for batch in request_batches}
        inlined = [self._build_inlined_request(key, batch) for key, batch in keyed.items()]

        wire = [self._to_wire(req) for req in inlined]
        size = sum(len(json.dumps(w, ensure_ascii=False).encode("utf-8")) for w in wire)
        use_file = self.config.batch_input == BatchInput.FILE or (
            self.config.batch_input == BatchInput.AUTO and size > self.config.batch_inline_max_bytes
        )

        job = {
            "display_name": f"{self.config.log_name}-{uuid.uuid4().hex[:12]}",
            "name": None,
            "status": SUBMITTING,
            "state": None,
            "model": self.config.model,
            "input": "file" if use_file else "inline",
            "input_file": None,
            "request_bytes": size,
            "requests": {key: [self.id_fn(it) for it in batch] for key, batch in keyed.items()},
            "created_at": _now(),
        }
        # Recorded before create() so a crash mid-submit leaves a trace that
        # the next run can resolve, rather than an unknown billable job.
        self.ledger.jobs.append(job)
        self.ledger.save()

        if use_file:
            src: Any = await self._upload_requests(job, wire)
        else:
            src = inlined

        created = await self._create_job(job, src)
        job.update(name=created.name, status=SUBMITTED, state=_state_name(created))
        self.ledger.save()
        print(
            f"  submitted {created.name}: {len(keyed)} request(s), "
            f"{sum(len(b) for b in keyed.values())} item(s), {job['input']} input ({size:,} bytes)"
        )

    async def _upload_requests(self, job: dict, wire: list[dict]) -> str:
        path = self.ledger.path.with_name(f"{job['display_name']}.requests.jsonl")
        with path.open("w", encoding="utf-8") as f:
            for w in wire:
                request = dict(w["request"])
                request.pop("model", None)  # the model is set on the job itself
                f.write(json.dumps({"key": w["metadata"]["key"], "request": request}, ensure_ascii=False) + "\n")
        uploaded = await self._with_retries(
            f"upload requests for {job['display_name']}",
            lambda: self.genai.files.upload(
                file=str(path),
                config=genai_types.UploadFileConfig(display_name=job["display_name"], mime_type="jsonl"),
            ),
        )
        path.unlink(missing_ok=True)
        job["input_file"] = uploaded.name
        self.ledger.save()
        return uploaded.name

    async def _create_job(self, job: dict, src: Any) -> Any:
        """batches.create() with retries -- but before any retry, check
        whether the failed attempt actually created the job. Blindly
        retrying a create whose response was lost would queue (and bill)
        the same requests twice."""
        last_exc: Exception | None = None
        for attempt in range(self.config.max_retries):
            if attempt:
                existing = await self._find_by_display_name(job["display_name"])
                if existing is not None:
                    return existing
            try:
                return await asyncio.to_thread(
                    self.genai.batches.create,
                    model=self.config.model,
                    src=src,
                    config=genai_types.CreateBatchJobConfig(display_name=job["display_name"]),
                )
            except Exception as e:  # noqa: BLE001 -- resolved via display-name lookup, then retried
                last_exc = e
                if attempt < self.config.max_retries - 1:
                    await asyncio.sleep(self.config.retry_base_delay_s * (2 ** attempt))
        existing = await self._find_by_display_name(job["display_name"])
        if existing is not None:
            return existing
        # Definitely not created: drop the ledger entry so these items are
        # submitted again next run instead of looking permanently in flight.
        self.ledger.jobs.remove(job)
        self.ledger.save()
        raise BatchJobError(
            f"Could not create batch job {job['display_name']} after {self.config.max_retries} attempts"
        ) from last_exc

    async def _find_by_display_name(self, display_name: str) -> Any | None:
        def lookup():
            for candidate in self.genai.batches.list(config=genai_types.ListBatchJobsConfig(page_size=100)):
                if getattr(candidate, "display_name", None) == display_name:
                    return candidate
            return None

        return await self._with_retries(f"look up batch job {display_name}", lookup)

    async def _reconcile_submitting(self) -> None:
        """Resolve jobs a previous run recorded but never confirmed created."""
        for job in self.ledger.with_status(SUBMITTING):
            found = await self._find_by_display_name(job["display_name"])
            if found is None:
                print(f"  {job['display_name']} was never created -- its items will be resubmitted")
                self.ledger.jobs.remove(job)
            else:
                print(f"  {job['display_name']} was created as {found.name} -- re-attaching")
                job.update(name=found.name, status=SUBMITTED, state=_state_name(found))
            self.ledger.save()

    # --------------------------------------------------------- collection

    async def _await_and_collect(self, job: dict) -> None:
        while True:
            remote = await self._with_retries(
                f"poll {job['name']}", lambda: self.genai.batches.get(name=job["name"])
            )
            state = _state_name(remote)
            if state != job.get("state"):
                print(f"  {job['name']}: {state}", flush=True)
                job["state"] = state
                self.ledger.save()
            if state in TERMINAL_STATES:
                break
            await asyncio.sleep(self.config.batch_poll_interval_s)

        if state not in RESULT_STATES:
            error = getattr(remote, "error", None)
            self._log_error(
                f"{job['name']} ended {state}"
                + (f" -- {getattr(error, 'message', error)}" if error else "")
                + " -- its unfinished items will be resubmitted on the next run"
            )
            job.update(status=ABANDONED, finished_at=_now())
            self.ledger.save()
            await self._delete_input_file(job)
            return

        results = await self._fetch_results(job, remote)
        written = await self._collect(job, results)
        job.update(status=COLLECTED, finished_at=_now())
        self.ledger.save()
        await self._delete_input_file(job)
        print(f"  {job['name']}: collected {len(results)} response(s), wrote {written} row(s)", flush=True)

    async def _fetch_results(self, job: dict, remote: Any) -> list[tuple[str | None, Any, Any]]:
        """(key, response, error) for every result the job produced."""
        dest = getattr(remote, "dest", None)
        inlined = getattr(dest, "inlined_responses", None)
        if inlined is not None:
            return [
                ((getattr(r, "metadata", None) or {}).get("key"), getattr(r, "response", None), getattr(r, "error", None))
                for r in inlined
            ]

        file_name = getattr(dest, "file_name", None)
        if not file_name:
            return []
        raw = await self._with_retries(
            f"download results of {job['name']}", lambda: self.genai.files.download(file=file_name)
        )
        results = []
        for line in raw.decode("utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            response = None
            if row.get("response") is not None:
                response = genai_types.GenerateContentResponse._from_response(
                    response=genai_batches._GenerateContentResponse_from_mldev(row["response"]),
                    kwargs={"config": {"response_schema": self.response_schema}},
                )
            key = row.get("key") or (row.get("metadata") or {}).get("key")
            results.append((key, response, row.get("error")))
        return results

    def _with_parsed(self, response: Any) -> Any:
        """Inline batch responses come back without `.parsed` populated
        (the SDK only fills it on real-time calls). Re-hydrate it from the
        response schema so result_fn sees the same shape either way."""
        if self.response_schema is None or getattr(response, "parsed", None) is not None:
            return response
        dump = getattr(response, "model_dump", None)
        if dump is None:
            return response
        try:
            return genai_types.GenerateContentResponse._from_response(
                response=dump(exclude_none=True),
                kwargs={"config": {"response_schema": self.response_schema}},
            )
        except Exception:  # noqa: BLE001 -- .text is still there; parsing is a convenience
            return response

    async def _collect(self, job: dict, results: list[tuple[str | None, Any, Any]]) -> int:
        already_billed = self.client.cost_logger.logged_batch_keys(job["name"])
        seen: set[str] = set()
        written = 0

        for key, response, error in results:
            ids = job["requests"].get(key) if key else None
            if ids is None:
                self._log_error(f"{job['name']}: response with unknown key {key!r} -- skipped")
                continue
            seen.add(key)
            if error is not None or response is None:
                message = getattr(error, "message", None) or (error.get("message") if isinstance(error, dict) else error)
                self._log_error(f"{job['name']}: request {key} ({len(ids)} item(s)) failed -- {message} -- retries next run")
                continue

            if key not in already_billed:
                self._call_index += 1
                self.client.cost_logger.record(
                    self._call_index, self.label, len(ids), getattr(response, "usage_metadata", None),
                    batch_job=job["name"], batch_key=key,
                )

            if all(i in self.done_ids for i in ids):
                continue  # rows already written before a previous run died
            batch = [self.items_by_id[i] for i in ids if i in self.items_by_id]
            if len(batch) != len(ids):
                self._log_error(
                    f"{job['name']}: request {key} covers item id(s) no longer in `items` -- "
                    "response was billed but no rows were written"
                )
                continue
            try:
                rows = self.result_fn(batch, self._with_parsed(response))
                if inspect.isawaitable(rows):
                    rows = await rows
            except Exception as e:  # noqa: BLE001 -- one bad response must not abandon the rest of the job
                self._log_error(
                    f"{job['name']}: result_fn failed for request {key} -- {type(e).__name__}: {e} -- "
                    "this response was already billed; its items will be resubmitted (and billed again) next run"
                )
                continue
            if rows:
                self.client._append_jsonl(self.output_path, rows)
                written += len(rows)
                self.done_ids.update(r[self.id_field] for r in rows if self.id_field in r)

        missing = set(job["requests"]) - seen
        if missing:
            self._log_error(f"{job['name']}: {len(missing)} request(s) returned no result -- retry next run")
        return written

    async def _delete_input_file(self, job: dict) -> None:
        """Best-effort: uploaded request files count against Files API
        storage until they expire (48h), so drop them once a job is done."""
        if not job.get("input_file"):
            return
        try:
            await asyncio.to_thread(self.genai.files.delete, name=job["input_file"])
        except Exception:  # noqa: BLE001 -- it expires on its own
            pass

    # ------------------------------------------------------------ helpers

    async def _with_retries(self, what: str, fn: Callable[[], Any]) -> Any:
        last_exc: Exception | None = None
        for attempt in range(self.config.max_retries):
            try:
                return await asyncio.to_thread(fn)
            except Exception as e:  # noqa: BLE001 -- surfaced after exhausting attempts
                last_exc = e
                if attempt < self.config.max_retries - 1:
                    await asyncio.sleep(self.config.retry_base_delay_s * (2 ** attempt))
        raise BatchJobError(f"Failed to {what} after {self.config.max_retries} attempts") from last_exc

    def _log_error(self, msg: str) -> None:
        print(f"  [ERROR] {msg}", flush=True)
        if self._error_log:
            self._error_log.write(msg + "\n")
