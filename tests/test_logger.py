"""
Tests for CostLogger's two logging modes (logger.py's core contract):

  - resumable=True:  one stable {log_name}.cost.json, appended to across
    "restarts" (simulated by constructing a fresh CostLogger against the
    same log_dir/log_name).
  - resumable=False: a new {log_name}_{timestamp}.cost.json per run --
    never appended to, never overwritten.
"""

from __future__ import annotations

import json

import pytest

from tests.conftest import make_config, make_usage

from gemini_cost_client.logger import CostLogger


def test_resumable_first_run_creates_stable_filename(tmp_path, flat_pricing):
    config = make_config(tmp_path, flat_pricing, resumable=True)
    logger = CostLogger(config)
    assert logger.log_path == tmp_path / "cost_logs" / "run.cost.json"
    assert logger.log_path.exists()


def test_resumable_restart_appends_not_overwrites(tmp_path, flat_pricing):
    config = make_config(tmp_path, flat_pricing, resumable=True)

    logger1 = CostLogger(config)
    logger1.record(1, "call", 1, make_usage(prompt_tokens=100, candidate_tokens=50))
    logger1.record(2, "call", 1, make_usage(prompt_tokens=100, candidate_tokens=50))
    assert len(logger1.data["logs"]) == 2

    # Simulate a process restart: brand-new CostLogger, same log_dir/log_name.
    logger2 = CostLogger(config)
    assert len(logger2.data["logs"]) == 2, "restart must load prior logs, not start empty"
    assert logger2.data["priceResults"]["total_calls"] == 2

    logger2.record(3, "call", 1, make_usage(prompt_tokens=100, candidate_tokens=50))
    assert len(logger2.data["logs"]) == 3
    assert logger2.data["priceResults"]["total_calls"] == 3

    # And the file on disk reflects all three, in order -- nothing lost.
    on_disk = json.loads(logger2.log_path.read_text())
    assert len(on_disk["logs"]) == 3
    assert [e["call_index"] for e in on_disk["logs"]] == [1, 2, 3]

    # Only one file should exist for the whole resumable run history.
    files = list((tmp_path / "cost_logs").glob("*.cost.json"))
    assert len(files) == 1


def test_resumable_running_totals_are_cumulative_across_restart(tmp_path, flat_pricing):
    config = make_config(tmp_path, flat_pricing, resumable=True)
    logger1 = CostLogger(config)
    logger1.record(1, "call", 1, make_usage(prompt_tokens=1000, candidate_tokens=500))
    total_after_first = logger1.data["priceResults"]["total_cost_usd"]

    logger2 = CostLogger(config)
    logger2.record(2, "call", 1, make_usage(prompt_tokens=1000, candidate_tokens=500))
    total_after_second = logger2.data["priceResults"]["total_cost_usd"]

    assert total_after_second == pytest.approx(2 * total_after_first)


def test_non_resumable_each_construction_makes_a_new_file(tmp_path, flat_pricing):
    config = make_config(tmp_path, flat_pricing, resumable=False)

    logger1 = CostLogger(config)
    logger1.record(1, "call", 1, make_usage())
    logger2 = CostLogger(config)
    logger2.record(1, "call", 1, make_usage())

    assert logger1.log_path != logger2.log_path
    files = sorted((tmp_path / "cost_logs").glob("run_*.cost.json"))
    assert len(files) == 2, "non-resumable mode must not overwrite the previous run's file"

    data1 = json.loads(logger1.log_path.read_text())
    data2 = json.loads(logger2.log_path.read_text())
    assert len(data1["logs"]) == 1
    assert len(data2["logs"]) == 1
    assert data1["priceResults"]["total_calls"] == 1
    assert data2["priceResults"]["total_calls"] == 1, (
        "second run's totals must not include the first run's calls"
    )


def test_non_resumable_never_reads_existing_file_of_same_run_name(tmp_path, flat_pricing):
    """Even if a stray file matching the resumable naming scheme exists,
    non-resumable mode must never load or touch it."""
    config = make_config(tmp_path, flat_pricing, resumable=False)
    stable_path = tmp_path / "cost_logs" / "run.cost.json"
    stable_path.parent.mkdir(parents=True, exist_ok=True)
    stable_path.write_text(json.dumps({"sentinel": True}))

    logger = CostLogger(config)
    logger.record(1, "call", 1, make_usage())

    assert json.loads(stable_path.read_text()) == {"sentinel": True}, (
        "non-resumable run must not touch a resumable-style log file"
    )


def test_record_returns_call_cost_and_matches_logged_entry(tmp_path, flat_pricing):
    config = make_config(tmp_path, flat_pricing, resumable=True)
    logger = CostLogger(config)
    cc = logger.record(1, "call", 1, make_usage(prompt_tokens=1000, candidate_tokens=500, thinking_tokens=100))
    entry = logger.data["logs"][-1]
    assert entry["input_tokens"] == cc.input_tokens
    assert entry["thinking_tokens"] == cc.thinking_tokens
    assert entry["output_tokens"] == cc.candidate_tokens + cc.thinking_tokens
    assert entry["call_cost_usd"] == round(cc.cost_usd, 6)


def test_thinking_level_recorded_and_refreshed_on_resume(tmp_path, flat_pricing):
    """thinking_level describes the config in effect, so -- like
    thinking_budget -- it must be rewritten on a resumed restart rather than
    left showing whatever the previous run used."""
    first = make_config(tmp_path, flat_pricing, model="gemini-3.5-flash",
                        thinking_level="low", resumable=True)
    logger1 = CostLogger(first)
    logger1.record(1, "call", 1, make_usage())
    assert logger1.data["priceResults"]["thinking_level"] == "low"
    assert logger1.data["priceResults"]["thinking_budget"] is None
    assert logger1.data["metaData"]["thinking_level"] == "low"

    resumed = make_config(tmp_path, flat_pricing, model="gemini-3.5-flash",
                          thinking_level="high", resumable=True)
    logger2 = CostLogger(resumed)
    assert logger2.data["priceResults"]["thinking_level"] == "high"
    assert len(logger2.data["logs"]) == 1, "prior history must survive the refresh"


def test_thinking_level_backfilled_into_a_log_written_before_it_existed(tmp_path, flat_pricing):
    """Logs written by an older version of this module have no
    thinking_level key; resuming one must not KeyError."""
    config = make_config(tmp_path, flat_pricing, model="gemini-3.6-flash",
                         thinking_level="minimal", resumable=True)
    stale = {
        "metaData": {"model": "gemini-3.6-flash"},
        "priceResults": {"total_calls": 2, "thinking_budget": None, "total_cost_usd": 1.0},
        "logs": [{"call_index": 1}, {"call_index": 2}],
    }
    log_path = tmp_path / "cost_logs" / "run.cost.json"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(json.dumps(stale))

    logger = CostLogger(config)
    assert logger.data["priceResults"]["thinking_level"] == "minimal"
    assert logger.data["priceResults"]["total_calls"] == 2, "existing totals preserved"
    logger.record(3, "call", 1, make_usage())  # must not KeyError on backfilled keys


def test_metadata_refreshed_but_past_log_entries_untouched_on_resume(tmp_path, flat_pricing):
    """metaData/priceResults config fields (e.g. pricing) refresh on restart,
    but already-written `logs` entries must keep the pricing that was in
    effect when they were recorded."""
    cheap = make_config(tmp_path, flat_pricing, resumable=True)
    logger1 = CostLogger(cheap)
    logger1.record(1, "call", 1, make_usage(prompt_tokens=1000, candidate_tokens=500))
    old_entry_price = logger1.data["logs"][0]["input_price_per_m"]
    assert old_entry_price == flat_pricing.input_price_per_m

    from gemini_cost_client.config import TieredPricing

    corrected_pricing = TieredPricing(input_price_per_m=999.0, output_price_per_m=999.0)
    corrected_config = make_config(tmp_path, corrected_pricing, resumable=True)
    logger2 = CostLogger(corrected_config)

    # metaData reflects the corrected pricing...
    assert logger2.data["metaData"]["pricing"]["input_price_per_m"] == 999.0
    # ...but the old log entry's own recorded price is untouched.
    assert logger2.data["logs"][0]["input_price_per_m"] == old_entry_price

    logger2.record(2, "call", 1, make_usage(prompt_tokens=1000, candidate_tokens=500))
    assert logger2.data["logs"][1]["input_price_per_m"] == 999.0


def test_write_is_atomic_no_tmp_file_left_behind(tmp_path, flat_pricing):
    config = make_config(tmp_path, flat_pricing, resumable=True)
    logger = CostLogger(config)
    logger.record(1, "call", 1, make_usage())
    tmp_file = logger.log_path.with_suffix(logger.log_path.suffix + ".tmp")
    assert not tmp_file.exists()


def test_record_rolls_back_totals_when_write_fails(tmp_path, flat_pricing):
    """A failed flush must leave no trace in the in-memory totals or logs --
    otherwise the logger reports spend it never persisted."""
    config = make_config(tmp_path, flat_pricing, resumable=True)
    logger = CostLogger(config)
    logger.record(1, "call", 1, make_usage(prompt_tokens=1000, candidate_tokens=500))
    before = dict(logger.data["priceResults"])
    n_logs_before = len(logger.data["logs"])

    def boom():
        raise OSError("simulated disk full")

    logger._write = boom
    with pytest.raises(OSError):
        logger.record(2, "call", 1, make_usage(prompt_tokens=1000, candidate_tokens=500))

    assert logger.data["priceResults"] == before, "totals must be rolled back"
    assert len(logger.data["logs"]) == n_logs_before, "log entry must be rolled back"


def test_record_rolls_back_on_unserialisable_extra(tmp_path, flat_pricing):
    config = make_config(tmp_path, flat_pricing, resumable=True)
    logger = CostLogger(config)
    before = dict(logger.data["priceResults"])

    with pytest.raises(TypeError):
        logger.record(1, "call", 1, make_usage(), extra={"bad": {"a", "b"}})  # set isn't JSON

    assert logger.data["priceResults"] == before
    assert logger.data["logs"] == []


def test_resume_from_log_missing_metadata_does_not_crash(tmp_path, flat_pricing):
    config = make_config(tmp_path, flat_pricing, resumable=True)
    path = tmp_path / "cost_logs" / "run.cost.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"logs": [], "priceResults": {}}))

    logger = CostLogger(config)  # must not raise KeyError
    logger.record(1, "call", 1, make_usage())
    assert logger.data["metaData"]["model"] == config.model
    assert logger.data["priceResults"]["total_calls"] == 1


def test_resume_from_corrupt_log_quarantines_and_continues(tmp_path, flat_pricing):
    config = make_config(tmp_path, flat_pricing, resumable=True)
    path = tmp_path / "cost_logs" / "run.cost.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('{"metaData": {}, "logs": [')  # truncated by a power loss

    logger = CostLogger(config)  # must not raise JSONDecodeError
    logger.record(1, "call", 1, make_usage())

    quarantined = list((tmp_path / "cost_logs").glob("run.cost.json.corrupt-*"))
    assert len(quarantined) == 1, "the damaged file must be preserved, not deleted"
    assert quarantined[0].read_text() == '{"metaData": {}, "logs": ['
    assert logger.data["priceResults"]["total_calls"] == 1


def test_record_cache_storage_adds_cost_entry(tmp_path, flat_pricing):
    config = make_config(
        tmp_path, flat_pricing, resumable=True, cache_storage_price_per_m_hour=10.0
    )
    logger = CostLogger(config)
    cost = logger.record_cache_storage(tokens=1_000_000, elapsed_seconds=3600)
    assert cost == 10.0
    assert logger.data["priceResults"]["total_cost_usd"] == 10.0
    assert logger.data["logs"][-1]["label"] == "cache_storage"


def test_record_cache_storage_requires_price_configured(tmp_path, flat_pricing):
    config = make_config(tmp_path, flat_pricing, resumable=True)  # no cache price set
    logger = CostLogger(config)
    try:
        logger.record_cache_storage(tokens=100, elapsed_seconds=60)
        assert False, "expected ValueError when cache_storage_price_per_m_hour is unset"
    except ValueError:
        pass


def test_non_resumable_same_second_construction_does_not_collide(tmp_path, flat_pricing):
    """Regression test for a fixed bug: filenames used to be second-resolution
    ({log_name}_{YYYYMMDDTHHMMSS}.cost.json), so two CostLoggers constructed
    within the same wall-clock second would collide on filename and the
    second would silently overwrite the first's file. Now microsecond
    resolution."""
    config = make_config(tmp_path, flat_pricing, resumable=False)
    logger1 = CostLogger(config)
    logger1.record(1, "call", 1, make_usage())
    logger2 = CostLogger(config)  # constructed in the same second as logger1
    logger2.record(1, "call", 1, make_usage())

    assert logger1.log_path != logger2.log_path, "two runs must never share a filename"
    assert logger1.log_path.exists()
    assert json.loads(logger1.log_path.read_text())["priceResults"]["total_calls"] == 1, (
        "logger1's run must survive logger2 being constructed/writing afterwards"
    )


def test_record_cache_storage_keeps_total_consistent_with_cost_split(tmp_path, flat_pricing):
    """total_cost_usd must always equal the sum of the three cost buckets.
    Cache-storage rent gets its own bucket rather than being folded into
    cost_output_usd -- see the next test for why."""
    config = make_config(
        tmp_path, flat_pricing, resumable=True, cache_storage_price_per_m_hour=10.0
    )
    logger = CostLogger(config)
    logger.record(1, "call", 1, make_usage(prompt_tokens=1000, candidate_tokens=500))
    logger.record_cache_storage(tokens=1_000_000, elapsed_seconds=3600)
    pr = logger.data["priceResults"]
    assert pr["total_cost_usd"] == pytest.approx(
        pr["cost_input_usd"] + pr["cost_output_usd"] + pr["cost_cache_storage_usd"]
    )
    assert pr["cost_cache_storage_usd"] == pytest.approx(10.0)


def test_cache_storage_does_not_corrupt_blended_output_rate(tmp_path, flat_pricing):
    """Regression test: cache-storage rent has no output tokens behind it,
    so folding it into cost_output_usd made the blended output_price_per_m
    (cost_output_usd / total_output_tokens) wildly wrong -- 2.0 $/1M became
    ~10002 $/1M after one hour of rent on a 1M-token cache."""
    config = make_config(
        tmp_path, flat_pricing, resumable=True, cache_storage_price_per_m_hour=10.0
    )
    logger = CostLogger(config)
    logger.record(1, "call", 1, make_usage(prompt_tokens=1000, candidate_tokens=500))
    logger.record_cache_storage(tokens=1_000_000, elapsed_seconds=3600)
    logger.record(2, "call", 1, make_usage(prompt_tokens=1000, candidate_tokens=500))

    pr = logger.data["priceResults"]
    # Every call was billed at the flat configured rate, so the blended
    # realized rate must still be exactly that rate.
    assert pr["output_price_per_m"] == pytest.approx(flat_pricing.output_price_per_m)
    assert pr["input_price_per_m"] == pytest.approx(flat_pricing.input_price_per_m)
