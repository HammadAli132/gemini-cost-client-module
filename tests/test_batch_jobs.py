"""
Tests for GeminiClient.run_batch_job() -- the real Gemini Batch API path
(GenerationMode.BATCHED). Fully offline: FakeBatches/FakeFiles build jobs
from REST-shaped JSON and parse them with the SDK's own converters.

Most of what's tested here is about never paying twice: re-attaching to
in-flight jobs on restart, not resubmitting a job whose create() response
was lost, and not re-billing responses when a job is collected again.
"""

from __future__ import annotations

import asyncio
import json

import pytest
from pydantic import BaseModel

from gemini_cost_client import BatchJobError, BatchRequest, GenerationMode, TieredPricing
from gemini_cost_client.batch_jobs import ABANDONED, COLLECTED, SUBMITTED, SUBMITTING, request_key
from tests.conftest import make_config
from tests.fake_backend import rest_response


def _items(n: int) -> list[dict]:
    return [{"id": f"item-{i}", "topic": f"topic-{i}"} for i in range(n)]


def _request_fn(batch):
    return "Write about: " + ", ".join(it["topic"] for it in batch)


def _result_fn(batch, response):
    return [{"id": it["id"], "text": response.text} for it in batch]


def _read_jsonl(path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _ledger(output_path) -> list[dict]:
    return json.loads(output_path.with_name(output_path.name + ".batch_jobs.json").read_text())["jobs"]


def _batched(tmp_path, pricing, **overrides):
    overrides.setdefault("mode", GenerationMode.BATCHED)
    return make_config(tmp_path, pricing, **overrides)


def _run(client, items, output_path, **kwargs):
    kwargs.setdefault("request_fn", _request_fn)
    kwargs.setdefault("result_fn", _result_fn)
    asyncio.run(client.run_batch_job(items, id_fn=lambda it: it["id"], output_path=output_path, **kwargs))


# --------------------------------------------------------------------------
# Mode enforcement
# --------------------------------------------------------------------------


def test_run_batch_job_refuses_standard_mode(build_client, tmp_path, flat_pricing):
    client = build_client(make_config(tmp_path, flat_pricing, mode=GenerationMode.STANDARD))
    with pytest.raises(RuntimeError, match="requires mode='batched'"):
        _run(client, _items(2), tmp_path / "out.jsonl")
    assert client._client.batches.create_calls == []


def test_realtime_calls_refused_in_batched_mode(build_client, tmp_path, flat_pricing):
    """A BATCHED config's log is priced at batch rates; letting a full-price
    real-time call into it would make the log lie."""
    client = build_client(_batched(tmp_path, flat_pricing))
    with pytest.raises(RuntimeError, match="requires mode='standard'"):
        asyncio.run(client.generate("hello"))

    async def process_fn(c, batch, idx):
        return []

    with pytest.raises(RuntimeError, match="requires mode='standard'"):
        asyncio.run(client.run_batches(_items(1), id_fn=lambda it: it["id"], process_fn=process_fn,
                                       output_path=tmp_path / "rt.jsonl"))
    assert client._client.models.calls == []


def test_resumed_log_refuses_calls_from_the_other_api(build_client, tmp_path, flat_pricing):
    """Mode enforcement per client isn't enough: two runs sharing a log_name
    could still mix full-price and discounted calls in one log."""
    realtime = build_client(make_config(tmp_path, flat_pricing, mode=GenerationMode.STANDARD))
    asyncio.run(realtime.generate("hello"))

    with pytest.raises(ValueError, match="different log_name"):
        build_client(_batched(tmp_path, flat_pricing))

    batch = build_client(_batched(tmp_path, flat_pricing, log_name="batch_run"))
    _run(batch, _items(1), tmp_path / "out.jsonl")
    with pytest.raises(ValueError, match="different log_name"):
        build_client(make_config(tmp_path, flat_pricing, mode=GenerationMode.STANDARD, log_name="batch_run"))


def test_legacy_batched_label_on_realtime_log_still_resumes_as_standard(build_client, tmp_path, flat_pricing):
    """Before the Batch API existed, mode="batched" labelled run_batches()
    logs, which were real-time. Those must keep resuming under STANDARD."""
    legacy = build_client(make_config(tmp_path, flat_pricing, mode=GenerationMode.STANDARD))
    asyncio.run(legacy.generate("hello"))
    log = json.loads(legacy.cost_logger.log_path.read_text())
    log["metaData"]["mode"] = log["priceResults"]["generation_mode"] = "batched"
    legacy.cost_logger.log_path.write_text(json.dumps(log))

    resumed = build_client(make_config(tmp_path, flat_pricing, mode=GenerationMode.STANDARD))
    assert resumed.cost_logger.data["priceResults"]["generation_mode"] == "standard"
    assert len(resumed.cost_logger.data["logs"]) == 1


def test_mode_accepts_plain_string(tmp_path, flat_pricing):
    assert make_config(tmp_path, flat_pricing, mode="batched").mode is GenerationMode.BATCHED
    with pytest.raises(ValueError, match="mode must be one of"):
        make_config(tmp_path, flat_pricing, mode="bulk")


# --------------------------------------------------------------------------
# Pricing
# --------------------------------------------------------------------------


def test_for_batch_halves_every_token_rate_once():
    pricing = TieredPricing(
        input_price_per_m=2.0, output_price_per_m=12.0,
        input_price_per_m_high=4.0, output_price_per_m_high=18.0,
        cache_read_price_per_m=0.2, cache_read_price_per_m_high=0.4,
        cache_read_price_per_m_by_modality={"audio": 1.0},
    )
    batch = pricing.for_batch()
    assert (batch.input_price_per_m, batch.output_price_per_m) == (1.0, 6.0)
    assert (batch.input_price_per_m_high, batch.output_price_per_m_high) == (2.0, 9.0)
    assert (batch.cache_read_price_per_m, batch.cache_read_price_per_m_high) == (0.1, 0.2)
    assert batch.cache_read_price_per_m_by_modality == {"audio": 0.5}
    assert batch.for_batch() == batch, "discount must never be applied twice"
    assert pricing.input_price_per_m == 2.0, "original pricing untouched"


def test_batch_price_multiplier_validated():
    with pytest.raises(ValueError, match="batch_price_multiplier"):
        TieredPricing(input_price_per_m=1.0, output_price_per_m=1.0, batch_price_multiplier=0)


def test_batch_responses_are_logged_at_batch_rate(build_client, tmp_path, flat_pricing):
    # flat_pricing: $1/M input, $2/M output. Fake response: 1000 in, 500 candidate.
    client = build_client(_batched(tmp_path, flat_pricing))
    _run(client, _items(1), tmp_path / "out.jsonl")

    (entry,) = client.cost_logger.data["logs"]
    assert entry["input_price_per_m"] == 0.5
    assert entry["output_price_per_m"] == 1.0
    assert entry["call_cost_usd"] == pytest.approx((1000 * 0.5 + 500 * 1.0) / 1_000_000)
    assert entry["batch_job"] == "batches/fake-1"
    assert entry["batch_key"] == request_key(["item-0"])


# --------------------------------------------------------------------------
# Happy paths
# --------------------------------------------------------------------------


def test_inline_job_end_to_end(build_client, tmp_path, flat_pricing):
    client = build_client(_batched(tmp_path, flat_pricing, batch_size=2))
    out = tmp_path / "out.jsonl"
    _run(client, _items(5), out)

    fake = client._client.batches
    assert len(fake.create_calls) == 1, "one job for everything by default"
    assert isinstance(fake.create_calls[0]["src"], list), "small job goes inline"
    assert len(fake.create_calls[0]["requests"]) == 3, "5 items at batch_size=2 -> 3 requests"
    assert sorted(r["id"] for r in _read_jsonl(out)) == [f"item-{i}" for i in range(5)]
    assert client.cost_logger.data["priceResults"]["total_calls"] == 3
    assert _ledger(out)[0]["status"] == COLLECTED


def test_request_carries_model_thinking_and_per_request_config(build_client, tmp_path, flat_pricing):
    config = _batched(tmp_path, flat_pricing, model="gemini-3.5-flash", thinking_level="low")
    client = build_client(config)

    def request_fn(batch):
        return BatchRequest(contents=batch[0]["topic"], extra_config={"system_instruction": "be terse"})

    _run(client, _items(1), tmp_path / "out.jsonl", request_fn=request_fn, extra_config={"temperature": 0.2})

    wire = client._client.batches.create_calls[0]["requests"][0]["request"]
    assert client._client.batches.create_calls[0]["model"] == "gemini-3.5-flash"
    assert wire["generationConfig"]["thinkingConfig"]["thinking_level"] == "LOW"
    assert wire["generationConfig"]["temperature"] == 0.2, "shared extra_config applied"
    assert wire["systemInstruction"]["parts"][0]["text"] == "be terse", "per-request config merged in"


def test_max_requests_per_job_splits_jobs(build_client, tmp_path, flat_pricing):
    client = build_client(_batched(tmp_path, flat_pricing, max_requests_per_job=2))
    out = tmp_path / "out.jsonl"
    _run(client, _items(5), out)

    assert [len(c["requests"]) for c in client._client.batches.create_calls] == [2, 2, 1]
    assert len(_read_jsonl(out)) == 5
    assert all(job["status"] == COLLECTED for job in _ledger(out))


def test_file_input_uploads_jsonl_and_parses_results(build_client, tmp_path, flat_pricing):
    class Answer(BaseModel):
        topic: str

    def responder(key, request):
        return rest_response(json.dumps({"topic": key}))

    client = build_client(_batched(tmp_path, flat_pricing, batch_input="file"), batch_responder=responder)
    out = tmp_path / "out.jsonl"
    seen = []

    def result_fn(batch, response):
        seen.append(response.parsed)
        return [{"id": it["id"]} for it in batch]

    _run(client, _items(3), out, result_fn=result_fn, response_mime_type="application/json", response_schema=Answer)

    files = client._client.files
    (upload,) = files.uploads
    lines = [json.loads(line) for line in upload["content"].splitlines()]
    assert {line["key"] for line in lines} == {request_key([f"item-{i}"]) for i in range(3)}
    assert all("model" not in line["request"] for line in lines), "model belongs to the job, not each line"
    assert client._client.batches.create_calls[0]["src"] == upload["name"]
    assert all(isinstance(p, Answer) for p in seen), "response_schema parsed on file results"
    assert len(_read_jsonl(out)) == 3
    assert upload["name"] in files.deleted, "uploaded request file cleaned up after collection"
    assert not list(tmp_path.glob("*.requests.jsonl")), "local request file removed after upload"


def test_auto_input_switches_to_file_when_too_big(build_client, tmp_path, flat_pricing):
    client = build_client(_batched(tmp_path, flat_pricing, batch_inline_max_bytes=10))
    _run(client, _items(2), tmp_path / "out.jsonl")
    assert len(client._client.files.uploads) == 1
    assert isinstance(client._client.batches.create_calls[0]["src"], str)


def test_inline_results_get_parsed_populated(build_client, tmp_path, flat_pricing):
    class Answer(BaseModel):
        topic: str

    client = build_client(
        _batched(tmp_path, flat_pricing),
        batch_responder=lambda key, req: rest_response(json.dumps({"topic": "x"})),
    )
    seen = []

    def result_fn(batch, response):
        seen.append(response.parsed)
        return [{"id": it["id"]} for it in batch]

    _run(client, _items(1), tmp_path / "out.jsonl", result_fn=result_fn, response_schema=Answer,
         response_mime_type="application/json")
    assert seen == [Answer(topic="x")]


def test_async_result_fn_supported(build_client, tmp_path, flat_pricing):
    client = build_client(_batched(tmp_path, flat_pricing))

    async def result_fn(batch, response):
        return [{"id": it["id"]} for it in batch]

    out = tmp_path / "out.jsonl"
    _run(client, _items(2), out, result_fn=result_fn)
    assert len(_read_jsonl(out)) == 2


def test_duplicate_ids_rejected_before_submitting(build_client, tmp_path, flat_pricing):
    client = build_client(_batched(tmp_path, flat_pricing))
    with pytest.raises(ValueError, match="unique item ids"):
        _run(client, [{"id": "a", "topic": "x"}, {"id": "a", "topic": "y"}], tmp_path / "out.jsonl")
    assert client._client.batches.create_calls == []


# --------------------------------------------------------------------------
# Resumability / never paying twice
# --------------------------------------------------------------------------


def test_completed_items_are_not_resubmitted(build_client, tmp_path, flat_pricing):
    out = tmp_path / "out.jsonl"
    _run(build_client(_batched(tmp_path, flat_pricing)), _items(3), out)

    client2 = build_client(_batched(tmp_path, flat_pricing))
    _run(client2, _items(5), out)
    (create,) = client2._client.batches.create_calls
    assert {r["key"] for r in create["requests"]} == {request_key(["item-3"]), request_key(["item-4"])}
    assert len(_read_jsonl(out)) == 5


def test_restart_reattaches_to_running_job_instead_of_resubmitting(build_client, tmp_path, flat_pricing):
    """Run 1 submits, then can't poll (outage) and dies. Run 2 must pick the
    same job back up -- resubmitting would bill every request twice."""
    config = _batched(tmp_path, flat_pricing)
    out = tmp_path / "out.jsonl"
    client1 = build_client(config)
    client1._client.batches.fail_gets = 99
    with pytest.raises(BatchJobError, match="poll"):
        _run(client1, _items(3), out)
    assert _ledger(out)[0]["status"] == SUBMITTED

    client2 = build_client(config)
    # Hand run 2 the "server" from run 1 -- the job lives there, not in the client.
    client2._client = client1._client
    client2._client.batches.fail_gets = 0
    _run(client2, _items(3), out)

    assert len(client2._client.batches.create_calls) == 1, "no second job submitted"
    assert len(_read_jsonl(out)) == 3
    assert _ledger(out)[0]["status"] == COLLECTED


def test_lost_create_response_is_adopted_not_resubmitted(build_client, tmp_path, flat_pricing):
    client = build_client(_batched(tmp_path, flat_pricing, max_retries=3))
    client._client.batches.lose_create_responses = 1
    out = tmp_path / "out.jsonl"
    _run(client, _items(2), out)

    assert len(client._client.batches.jobs) == 1, "the job that was created must be reused"
    assert len(_read_jsonl(out)) == 2


def test_submitting_entry_from_crashed_run_is_reconciled(build_client, tmp_path, flat_pricing):
    """A previous run recorded a job and died inside create(). If the server
    has it, re-attach; if not, resubmit its items."""
    config = _batched(tmp_path, flat_pricing)
    out = tmp_path / "out.jsonl"
    client = build_client(config)
    fake = client._client.batches

    # "created" exists server-side under its display name; "ghost" never made it.
    from google.genai import types as genai_types

    fake.create(model=config.model, src=[], config=genai_types.CreateBatchJobConfig(display_name="created"))
    fake.jobs["batches/fake-1"]["requests"] = [{"key": request_key(["item-0"]), "request": {}}]
    ledger_path = out.with_name(out.name + ".batch_jobs.json")
    ledger_path.write_text(json.dumps({"jobs": [
        {"display_name": "created", "name": None, "status": SUBMITTING, "input": "inline", "input_file": None,
         "requests": {request_key(["item-0"]): ["item-0"]}},
        {"display_name": "ghost", "name": None, "status": SUBMITTING, "input": "inline", "input_file": None,
         "requests": {request_key(["item-1"]): ["item-1"]}},
    ]}))

    _run(client, _items(2), out)

    assert len(fake.create_calls) == 2, "only the ghost job's item was resubmitted"
    assert fake.create_calls[1]["requests"][0]["key"] == request_key(["item-1"])
    assert sorted(r["id"] for r in _read_jsonl(out)) == ["item-0", "item-1"]
    assert "ghost" not in {j["display_name"] for j in _ledger(out)}


def test_recollecting_a_job_never_bills_twice(build_client, tmp_path, flat_pricing):
    """Simulates a crash after results were logged/written but before the job
    was marked collected: the rerun collects the same job again."""
    config = _batched(tmp_path, flat_pricing)
    out = tmp_path / "out.jsonl"
    client1 = build_client(config)
    _run(client1, _items(3), out)

    ledger_path = out.with_name(out.name + ".batch_jobs.json")
    jobs = _ledger(out)
    jobs[0]["status"] = SUBMITTED
    ledger_path.write_text(json.dumps({"jobs": jobs}))

    client2 = build_client(config)
    client2._client = client1._client
    _run(client2, _items(3), out)

    assert client2.cost_logger.data["priceResults"]["total_calls"] == 3, "no duplicate cost entries"
    assert len(_read_jsonl(out)) == 3, "no duplicate rows"
    assert len(client2._client.batches.create_calls) == 1


def test_failed_job_items_are_resubmitted_next_run(build_client, tmp_path, flat_pricing):
    config = _batched(tmp_path, flat_pricing)
    out = tmp_path / "out.jsonl"
    errors = tmp_path / "errors.log"
    client1 = build_client(config)
    client1._client.batches.final_states = ["BATCH_STATE_EXPIRED"]
    _run(client1, _items(2), out, error_log_path=errors)

    assert _read_jsonl(out) == []
    assert _ledger(out)[0]["status"] == ABANDONED
    assert client1.cost_logger.data["logs"] == [], "a job that produced nothing bills nothing"
    assert "JOB_STATE_EXPIRED" in errors.read_text()

    client2 = build_client(config)
    client2._client = client1._client
    _run(client2, _items(2), out)
    assert len(client2._client.batches.create_calls) == 2
    assert len(_read_jsonl(out)) == 2


def test_individual_request_error_is_not_billed_and_retries(build_client, tmp_path, flat_pricing):
    bad = request_key(["item-1"])

    def responder(key, request):
        if key == bad:
            return {"error": {"code": 3, "message": "simulated bad request"}}
        return rest_response(f"ok-{key}")

    config = _batched(tmp_path, flat_pricing)
    out = tmp_path / "out.jsonl"
    client1 = build_client(config, batch_responder=responder)
    _run(client1, _items(3), out)

    assert sorted(r["id"] for r in _read_jsonl(out)) == ["item-0", "item-2"]
    assert client1.cost_logger.data["priceResults"]["total_calls"] == 2

    client2 = build_client(config)
    _run(client2, _items(3), out)
    (create,) = client2._client.batches.create_calls
    assert [r["key"] for r in create["requests"]] == [bad]


def test_result_fn_failure_keeps_rest_of_job(build_client, tmp_path, flat_pricing):
    def result_fn(batch, response):
        if batch[0]["id"] == "item-1":
            raise ValueError("unparseable")
        return [{"id": it["id"]} for it in batch]

    client = build_client(_batched(tmp_path, flat_pricing))
    out = tmp_path / "out.jsonl"
    _run(client, _items(3), out, result_fn=result_fn)

    assert sorted(r["id"] for r in _read_jsonl(out)) == ["item-0", "item-2"]
    assert client.cost_logger.data["priceResults"]["total_calls"] == 3, "the response was still paid for"


def test_non_resumable_run_leaves_existing_ledger_untouched(build_client, tmp_path, flat_pricing):
    out = tmp_path / "out.jsonl"
    ledger_path = out.with_name(out.name + ".batch_jobs.json")
    ledger_path.write_text(json.dumps({"jobs": [{"sentinel": True, "status": SUBMITTED}]}))

    client = build_client(_batched(tmp_path, flat_pricing, resumable=False))
    _run(client, _items(1), out)

    assert json.loads(ledger_path.read_text()) == {"jobs": [{"sentinel": True, "status": SUBMITTED}]}
    assert len(list(tmp_path.glob("out.jsonl.batch_jobs_*.json"))) == 1


@pytest.mark.parametrize(
    "kwargs, field",
    [
        ({"max_requests_per_job": 0}, "max_requests_per_job"),
        ({"batch_poll_interval_s": -1}, "batch_poll_interval_s"),
        ({"batch_input": "s3"}, "batch_input"),
        ({"batch_inline_max_bytes": 0}, "batch_inline_max_bytes"),
    ],
)
def test_invalid_batch_config_rejected(tmp_path, flat_pricing, kwargs, field):
    with pytest.raises(ValueError, match=field):
        _batched(tmp_path, flat_pricing, **kwargs)
