"""
logger.py

Writes Gemini call cost records to a JSON log file (not CSV):

  - `metaData`: the full GeminiConfig the run used -- the log is
    self-describing without needing the script/config that produced it.
  - `priceResults`: running totals, shaped to be copy-pasted straight into
    a costing spreadsheet -- total tokens (input / cached / candidate /
    thinking / billable output), the effective blended $/1M rate actually
    realized for input and output, and the cost split three ways (input,
    output, cache-storage rent) plus the grand total, where
    `total_cost_usd == cost_input_usd + cost_output_usd + cost_cache_storage_usd`.
  - `logs`: one detailed entry per request, with thinking tokens broken out
    separately from candidate tokens (billing folds them together into
    `output_tokens`, but they're never hidden).

Two logging modes, controlled by GeminiConfig.resumable:
  - resumable=True:  a single stable file (`{log_name}.cost.json`) is
    loaded on init if it exists, and every record() call appends to its
    `logs` array and rewrites the file -- a restart never destroys prior
    runs' cost history, it picks up the running total and keeps going.
  - resumable=False: a new file is created per run, named with that run's
    start timestamp (`{log_name}_{YYYYMMDDTHHMMSSffffff}.cost.json`) -- every
    run gets its own independent record; nothing is ever appended to or
    overwritten from a prior run.

Every write is atomic (write to a .tmp file, then os.replace) so a crash
mid-write can never leave a truncated/corrupt JSON file behind -- unlike
CSV, a partial JSON write isn't just a missing trailing row, it can make
the whole file unparseable.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

from .config import GeminiConfig
from .pricing import CallCost, price_call


class CostLogger:
    def __init__(self, config: GeminiConfig) -> None:
        self.config = config
        log_dir = Path(config.log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)

        if config.resumable:
            self.log_path = log_dir / f"{config.log_name}.cost.json"
        else:
            # Microsecond resolution (not just seconds) so two CostLoggers
            # constructed in quick succession -- e.g. back-to-back runs in
            # the same script -- never collide on filename and silently
            # overwrite each other.
            ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
            self.log_path = log_dir / f"{config.log_name}_{ts}.cost.json"

        existing = self._load_existing() if config.resumable and self.log_path.exists() else None
        if existing is not None:
            self._refuse_mixed_api_log(existing, config)
            self.data = existing
            # Refresh metaData to the config this process was constructed
            # with (e.g. pricing may have been corrected since the last
            # restart) but never touch already-written `logs` entries --
            # each entry keeps the pricing that was actually in effect when
            # it was recorded.
            self.data.setdefault("metaData", {"created_at": self._now()})
            self.data["metaData"].update(config.to_metadata())
            self.data["metaData"]["last_updated"] = self._now()
            self.data.setdefault("priceResults", self._empty_price_results(config))
            # Backfill any totals key a log written by an older version of
            # this module predates, so arithmetic below never KeyErrors.
            for key, default in self._empty_price_results(config).items():
                self.data["priceResults"].setdefault(key, default)
            # The thinking settings/generation_mode describe the config in
            # effect, not accumulated totals -- refresh them on every
            # construction (including a resumed restart) the same way
            # metaData is refreshed.
            self.data["priceResults"]["thinking_budget"] = config.thinking_budget
            self.data["priceResults"]["thinking_level"] = config.thinking_level_value
            self.data["priceResults"]["generation_mode"] = self._mode_value(config)
            self.data.setdefault("logs", [])
        else:
            self.data = {
                "metaData": {
                    **config.to_metadata(),
                    "created_at": self._now(),
                    "last_updated": self._now(),
                },
                "priceResults": self._empty_price_results(config),
                "logs": [],
            }
        self._write()

    def _load_existing(self) -> dict | None:
        """Load an existing resumable log. If it's unreadable/corrupt (e.g. a
        power loss truncated it, or it was hand-edited), quarantine it under
        a `.corrupt-{ts}` name and start a fresh log rather than crashing --
        a damaged log must never permanently block every future resumed run.
        The bad file is renamed, never deleted, so its cost history can still
        be recovered by hand.
        """
        try:
            with open(self.log_path, encoding="utf-8") as f:
                data = json.load(f)
        except (json.JSONDecodeError, OSError, UnicodeDecodeError) as e:
            quarantine = self.log_path.with_name(
                f"{self.log_path.name}.corrupt-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')}"
            )
            self.log_path.replace(quarantine)
            print(
                f"[CostLogger] WARNING: {self.log_path} was unreadable ({type(e).__name__}: {e}). "
                f"Moved it to {quarantine} and started a fresh log. "
                f"Prior cost history is preserved in that file but is NOT included in this run's totals."
            )
            return None
        if not isinstance(data, dict):
            quarantine = self.log_path.with_name(
                f"{self.log_path.name}.corrupt-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')}"
            )
            self.log_path.replace(quarantine)
            print(
                f"[CostLogger] WARNING: {self.log_path} was not a JSON object. "
                f"Moved it to {quarantine} and started a fresh log."
            )
            return None
        return data

    def _refuse_mixed_api_log(self, existing: dict, config: GeminiConfig) -> None:
        """Refuse to resume a log whose entries came through the other API.

        Real-time and Batch API calls bill at different rates; one log
        holding both would report a blended $/1M rate that describes
        neither. Decided from the entries themselves (batch entries carry
        `batch_job`), not the stored `mode` label -- logs written before the
        Batch API existed here say "batched" for what were real-time calls.
        """
        entries = [e for e in existing.get("logs", []) if isinstance(e, dict) and e.get("label") != "cache_storage"]
        has_batch = any(e.get("batch_job") for e in entries)
        has_realtime = any(not e.get("batch_job") for e in entries)
        mode = self._mode_value(config)
        if (mode == "batched" and has_realtime) or (mode == "standard" and has_batch):
            other = "real-time (STANDARD)" if mode == "batched" else "Batch API (BATCHED)"
            raise ValueError(
                f"{self.log_path} already holds {other} calls, but this config is mode={mode!r}. "
                "The two APIs bill at different rates, so they can't share a cost log -- "
                "give this config a different log_name."
            )

    @staticmethod
    def _mode_value(config: GeminiConfig) -> str:
        mode = config.mode
        return mode.value if hasattr(mode, "value") else mode

    @classmethod
    def _empty_price_results(cls, config: GeminiConfig) -> dict:
        return {
            "total_calls": 0,
            # Only one of these is ever non-None: thinking_budget for the
            # legacy Gemini 2.5 family, thinking_level for 3.0 and above.
            "thinking_budget": config.thinking_budget,
            "thinking_level": config.thinking_level_value,
            "generation_mode": cls._mode_value(config),
            "total_input_tokens": 0,
            "total_cached_tokens": 0,
            "total_candidate_tokens": 0,
            "total_thinking_tokens": 0,
            "total_output_tokens": 0,
            "input_price_per_m": 0.0,
            "output_price_per_m": 0.0,
            "cost_input_usd": 0.0,
            # Breakdown of cost_input_usd (NOT an extra bucket): how much of
            # the prompt-side spend came from discounted context-cache reads.
            "cost_cached_read_usd": 0.0,
            "cost_output_usd": 0.0,
            # Hourly rent on explicit context caches (record_cache_storage).
            # Kept in its own bucket rather than folded into cost_output_usd:
            # it has no output tokens behind it, so adding it there would
            # corrupt the blended output_price_per_m below.
            "cost_cache_storage_usd": 0.0,
            "total_cost_usd": 0.0,
        }

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat(timespec="seconds")

    def record(
        self,
        call_index: int,
        label: str,
        n_items: int,
        usage,
        extra: dict | None = None,
        *,
        batch_job: str | None = None,
        batch_key: str | None = None,
    ) -> CallCost:
        """Price one call's usage, append it to the log, flush to disk, and
        return the CallCost (so a caller can e.g. print running spend).

        Pass `batch_job` (the Batch API job name) for a response collected
        from a batch job: it is priced at the discounted batch rate
        (`TieredPricing.for_batch()`) instead of the real-time rate, and
        tagged with `batch_job`/`batch_key` so `logged_batch_keys()` can tell
        a resumed run it has already been billed.

        All-or-nothing: if the flush fails (full disk, or an `extra` value
        that isn't JSON-serialisable) the in-memory totals and `logs` are
        rolled back before the error propagates, so a failed write can never
        leave this logger reporting spend it didn't successfully persist.
        """
        pricing = self.config.pricing.for_batch() if batch_job is not None else self.config.pricing
        cc = price_call(usage, pricing)

        prev_price_results = dict(self.data["priceResults"])
        prev_last_updated = self.data["metaData"].get("last_updated")

        pr = self.data["priceResults"]
        pr["total_calls"] += 1
        pr["total_input_tokens"] += cc.input_tokens
        pr["total_cached_tokens"] += cc.cached_tokens
        pr["total_candidate_tokens"] += cc.candidate_tokens
        pr["total_thinking_tokens"] += cc.thinking_tokens
        pr["total_output_tokens"] += cc.output_tokens
        pr["cost_input_usd"] += cc.cost_input_usd
        pr["cost_cached_read_usd"] += cc.cost_cached_read_usd
        pr["cost_output_usd"] += cc.cost_output_usd
        pr["total_cost_usd"] += cc.cost_usd
        # Effective blended $/1M actually realized so far -- accurate even
        # when calls in this run straddle both pricing tiers, unlike a
        # static config value.
        pr["input_price_per_m"] = (
            pr["cost_input_usd"] / pr["total_input_tokens"] * 1_000_000 if pr["total_input_tokens"] else 0.0
        )
        pr["output_price_per_m"] = (
            pr["cost_output_usd"] / pr["total_output_tokens"] * 1_000_000 if pr["total_output_tokens"] else 0.0
        )

        entry = {
            "timestamp": self._now(),
            "call_index": call_index,
            "label": label,
            "n_items": n_items,
            "input_tokens": cc.input_tokens,
            "cached_tokens": cc.cached_tokens,
            "uncached_input_tokens": cc.uncached_input_tokens,
            "candidate_tokens": cc.candidate_tokens,
            "thinking_tokens": cc.thinking_tokens,
            "output_tokens": cc.output_tokens,
            "tier": cc.tier,
            "input_price_per_m": cc.input_price_per_m,
            "output_price_per_m": cc.output_price_per_m,
            "cache_read_price_per_m": cc.cache_read_price_per_m,
            "cost_uncached_input_usd": round(cc.cost_uncached_input_usd, 6),
            "cost_cached_read_usd": round(cc.cost_cached_read_usd, 6),
            "cost_input_usd": round(cc.cost_input_usd, 6),
            "cost_output_usd": round(cc.cost_output_usd, 6),
            "call_cost_usd": round(cc.cost_usd, 6),
            "cumulative_cost_usd": round(pr["total_cost_usd"], 6),
        }
        if batch_job is not None:
            entry["batch_job"] = batch_job
            entry["batch_key"] = batch_key
        if extra:
            entry["extra"] = extra

        self.data["logs"].append(entry)
        self.data["metaData"]["last_updated"] = self._now()
        try:
            self._write()
        except Exception:
            self.data["priceResults"] = prev_price_results
            self.data["logs"].pop()
            self.data["metaData"]["last_updated"] = prev_last_updated
            raise
        return cc

    def logged_batch_keys(self, batch_job: str) -> set[str]:
        """Request keys from `batch_job` that already have a cost entry.

        Collecting a finished batch job logs cost and writes output rows
        per response, and those two writes can't be made atomic together.
        If a run dies between them, the rerun re-collects the same job --
        this is what stops it billing those responses a second time.
        """
        return {
            entry["batch_key"]
            for entry in self.data["logs"]
            if entry.get("batch_job") == batch_job and entry.get("batch_key") is not None
        }

    def record_cache_storage(self, tokens: int, elapsed_seconds: float) -> float:
        """Log the hourly storage cost of an explicit context cache that just
        expired or was deleted after living for `elapsed_seconds`. This is
        separate from the per-token cached-read cost noted in pricing.py --
        it's the hourly rent on keeping the cache alive."""
        price = self.config.cache_storage_price_per_m_hour
        if price is None:
            raise ValueError(
                "cache_storage_price_per_m_hour is not set on this GeminiConfig -- "
                "set it before calling record_cache_storage()."
            )
        hours = elapsed_seconds / 3600
        cost = tokens * price / 1_000_000 * hours

        pr = self.data["priceResults"]
        pr["cost_cache_storage_usd"] = pr.get("cost_cache_storage_usd", 0.0) + cost
        pr["total_cost_usd"] += cost

        self.data["logs"].append({
            "timestamp": self._now(),
            "call_index": None,
            "label": "cache_storage",
            "n_items": tokens,
            "input_tokens": 0,
            "cached_tokens": tokens,
            "candidate_tokens": 0,
            "thinking_tokens": 0,
            "output_tokens": 0,
            "tier": None,
            "input_price_per_m": None,
            "output_price_per_m": None,
            "cache_storage_price_per_m_hour": price,
            "cost_input_usd": 0.0,
            "cost_output_usd": 0.0,
            "cost_cache_storage_usd": round(cost, 6),
            "call_cost_usd": round(cost, 6),
            "cumulative_cost_usd": round(pr["total_cost_usd"], 6),
        })
        self.data["metaData"]["last_updated"] = self._now()
        self._write()
        return cost

    def _write(self) -> None:
        tmp = self.log_path.with_suffix(self.log_path.suffix + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.data, f, ensure_ascii=False, indent=2)
            # Force the bytes to disk before the rename. Without this the
            # rename can land while the data is still only in the page
            # cache, so a power loss (not just a process crash) could leave
            # a truncated file behind -- exactly what the atomic-write
            # claim above is supposed to rule out.
            f.flush()
            os.fsync(f.fileno())
        tmp.replace(self.log_path)

    def summary(self) -> str:
        pr = self.data["priceResults"]
        return (
            f"Total — input: {pr['total_input_tokens']:,} tok  "
            f"cached: {pr['total_cached_tokens']:,} tok  "
            f"output: {pr['total_output_tokens']:,} tok "
            f"(thinking: {pr['total_thinking_tokens']:,})  "
            f"cost: ${pr['total_cost_usd']:.4f}"
        )
