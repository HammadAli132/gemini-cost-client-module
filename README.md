# gemini-cost-client

A Gemini calling client with accurate, built-in cost tracking.

It exists to replace an ad-hoc CSV-based cost tracker that had three bugs:

1. **Thinking tokens weren't billed.**
   - `usage_metadata.thoughts_token_count` is billed at the output-token rate.
   - It is reported in a field separate from `candidates_token_count`.
   - The old tracker only read `candidates_token_count`, so any call that did
     any thinking had its real cost silently undercounted.
   - In one real run that was roughly 5x off: $79.77 logged vs $423 actually billed.

2. **No tiered pricing.**
   - Some models (for example `gemini-3.1-pro-preview`) charge a higher rate
     once a single call's prompt token count crosses a threshold such as 200k.
   - The old tracker only supported a flat rate, so large-context calls were
     always billed at the cheap tier.

3. **Thinking config could be silently omitted.**
   - Nothing forced a thinking setting to be applied consistently.
   - One call site simply forgot to pass `thinking_config`, so the model fell
     back to its own default thinking behavior, uncosted and unaudited.

All three are fixed by putting pricing and thinking settings in a single config
object that both the API client and the cost logger read from. There is no call
site where either can be forgotten.

That config also enforces the split between the two thinking parameters Gemini
now has — `thinking_level` for models 3.0 and above, the legacy
`thinking_budget` for the 2.5 family — because sending the wrong one is either
silently ignored or a hard 400. See
[Thinking](#thinking-thinking_level-vs-thinking_budget).

It can also route work through the **Gemini Batch API**: asynchronous jobs
billed at half the real-time price, with restarts that re-attach to running
jobs instead of paying for them twice. See [Batch API](#batch-api-run_batch_job).

## Install

```bash
pip install -e .

# or straight from GitHub:
pip install git+https://github.com/HammadAli132/gemini-cost-client-module.git
```

Authentication:

- Needs `GEMINI_API_KEY` in the environment, or a `.env` file containing it.
- `.env` loading is handled by `load_api_key()` in `utils.py`.
- The search starts at the current working directory and walks upward through
  parent directories, so it works whether you run scripts from the repo root or
  a subdirectory.
- An already-set environment variable wins and skips the file search entirely.

## Quick start

```python
from gemini_cost_client import GeminiClient, GeminiConfig, TieredPricing

config = GeminiConfig(
    model="gemini-2.5-flash",
    pricing=TieredPricing(
        input_price_per_m=0.30, output_price_per_m=2.50,
        cache_read_price_per_m=0.03,                          # cached prompt tokens (text/image/video)
        cache_read_price_per_m_by_modality={"audio": 0.10},   # drop if you never send audio
    ),
    cache_storage_price_per_m_hour=1.00,   # hourly rent, only if you use explicit caching
    resumable=False,           # one-off run, gets its own timestamped log file
    log_dir="cost_logs",
    log_name="my_run",
)
client = GeminiClient(config)

response = await client.generate("Translate 'hello' into Punjabi.")
print(response.text)
print(client.cost_logger.summary())
```

For a model with tiered pricing and thinking enabled:

```python
config = GeminiConfig(
    model="gemini-3.1-pro-preview",
    pricing=TieredPricing(
        input_price_per_m=2.00, output_price_per_m=12.00,            # <=200k-token calls
        input_price_per_m_high=4.00, output_price_per_m_high=18.00,  # >200k-token calls
        cache_read_price_per_m=0.20,                                 # cached tokens, <=200k calls
        cache_read_price_per_m_high=0.40,                            # cached tokens, >200k calls
        high_tier_token_threshold=200_000,
    ),
    cache_storage_price_per_m_hour=4.50,   # hourly rent, only if you use explicit caching
    thinking_level="low",      # 3.0+ models: minimal | low | medium | high
    resumable=True,
    log_dir="cost_logs",
    log_name="my_pro_run",
)
```

> **Prices are not fetched or validated at runtime.** The numbers above are
> whatever you type in. Check them against Gemini's current published pricing
> before trusting a bill, especially for `-preview` models.

More examples:

- `examples/example_usage.py` has four runnable modes: a single standard call,
  a resumable concurrent real-time run, a multi-call batch with incremental
  checkpointing, and a real Batch API job (`batch-api`).
- `tests/try_config.py` dry-runs a single hand-written config fully offline.
- `tests/mock_run_demo.py` exercises every standard/batched and resumable/new
  combination offline.

## Config: `GeminiConfig`

One object holds everything both the client and the logger need.

| Field | Meaning |
|---|---|
| `model` | Gemini model name |
| `pricing` | a `TieredPricing`, see below |
| `thinking_budget` | **Legacy, Gemini 2.5 family only.** `None` = don't send `thinking_config` at all; `-1` = dynamic; `0` = disabled (only valid on models that allow it); `>0` = fixed token cap. See [Thinking](#thinking-thinking_level-vs-thinking_budget) |
| `thinking_level` | **Gemini 3.0 and above only.** `"minimal"`, `"low"`, `"medium"`, or `"high"`; `None` = don't send `thinking_config` at all, letting the API apply its own default of `"medium"`. See [Thinking](#thinking-thinking_level-vs-thinking_budget) |
| `mode` | Which Gemini API this config uses, and **enforced**. `GenerationMode.STANDARD` = the real-time API, for `.generate()` and `.run_batches()`. `GenerationMode.BATCHED` = the Gemini Batch API, for `.run_batch_job()`. Calling a method from the other mode raises. See [Batch API](#batch-api-run_batch_job) |
| `max_per_call` | how many items you intend to pack per call. Read by your own prompt-building code, for example via `split_count()` |
| `batch_size` | work items packed into one request, in both `run_batches()` and `run_batch_job()` |
| `max_concurrency` | concurrent in-flight real-time calls in `run_batches()` |
| `max_requests_per_job` | `run_batch_job()` only. Requests per submitted batch job; `None` (default) puts everything pending into one job |
| `batch_poll_interval_s` | `run_batch_job()` only. Seconds between job-state polls (default `30.0`) |
| `batch_input` | `run_batch_job()` only. `"auto"` (default), `"inline"`, or `"file"`. See [Batch API](#batch-api-run_batch_job) |
| `batch_inline_max_bytes` | `run_batch_job()` only. In `"auto"`, requests larger than this in total go by uploaded file instead of inline (default `15_000_000`; the API's inline cap is ~20MB) |
| `max_retries`, `retry_base_delay_s` | exponential-backoff retry settings. `max_retries` must be at least 1 |
| `resumable` | see [Resumability](#resumability) below |
| `log_dir`, `log_name` | where cost logs go |
| `cache_storage_price_per_m_hour` | optional. Hourly rent per 1M cached tokens, used by `record_cache_storage()`. This is separate from the per-token cache *read* rate in `TieredPricing` |

### `TieredPricing`

| Field | Meaning |
|---|---|
| `input_price_per_m`, `output_price_per_m` | required. The flat or low tier |
| `input_price_per_m_high`, `output_price_per_m_high` | optional high tier. Leave as `None` to disable tiering entirely, which is correct for models with no tier such as `gemini-2.5-flash` |
| `high_tier_token_threshold` | prompt tokens above which the high tier applies (default `200_000`) |
| `cache_read_price_per_m` | optional. Rate for cached prompt tokens. Leave `None` to bill them at the full input rate |
| `cache_read_price_per_m_high` | optional. Cache-read rate above `high_tier_token_threshold` |
| `cache_read_price_per_m_by_modality` | optional, for example `{"audio": 0.10}`. Applied per modality using the response's `cache_tokens_details` |
| `batch_price_multiplier` | Batch API discount applied to every per-token rate above for `run_batch_job()` responses (default `0.5`). Set `1.0` to price batch calls at full rate |

Two things to know about tiering:

- The tier for a call is decided by **that call's own prompt token count**, never
  by cumulative usage across a run.
- Cache reads tier on the same threshold as input.

### Reference rates

Values for the two models this was built against:

| | `gemini-2.5-flash` | `gemini-3.1-pro-preview` |
|---|---|---|
| input | `0.30` | `2.00`, or `4.00` above 200k |
| output | `2.50` | `12.00`, or `18.00` above 200k |
| cache read | `0.03` text/image/video, `0.10` audio | `0.20`, or `0.40` above 200k |
| cache storage (per 1M per hour) | `1.00` | `4.50` |

Batch API calls are billed at `batch_price_multiplier` (50% by default) of every
rate above. Verify the batch discount against current published pricing, just
like the base rates. Hourly cache *storage* rent is not discounted.

## Thinking: `thinking_level` vs `thinking_budget`

Gemini changed how thinking depth is requested at the 3.0 boundary. The two
spellings are mutually exclusive, and which one a model accepts is decided by
its version:

| Model generation | Parameter | Type | Values |
|---|---|---|---|
| 3.0 and above (`gemini-3.1-pro-preview`, `gemini-3.5-flash`, `gemini-3.6-flash`, ...) | `thinking_level` | string | `minimal`, `low`, `medium`, `high` |
| Legacy 2.5 family (`gemini-2.5-flash`) | `thinking_budget` | int | `-1` dynamic, `0` off, `>0` fixed token cap |

```python
GeminiConfig(model="gemini-3.6-flash",  pricing=..., thinking_level="high")  # 3.0+
GeminiConfig(model="gemini-2.5-flash",  pricing=..., thinking_budget=-1)     # legacy
```

`GeminiConfig` validates the pairing at construction and raises
`ThinkingParameterError` on a mismatch, so a bad combination fails before any
billed call is made rather than at the wire. Three things are rejected:

- **`thinking_budget` on a 3.0+ model.** These models dropped support for it:
  the API does not error, it *silently ignores* the parameter. A run you
  believed was capped would execute uncapped and bill you for it. The error
  tells you to use `thinking_level` instead.
- **`thinking_level` on a 2.5 model.** The parameter did not exist yet.
- **Both at once, on any model.** A request carrying both is rejected by the
  API with a 400.

Details worth knowing:

- **Omitting both** sends no `thinking_config` at all. On a 3.0+ model the API
  then applies its own default, `"medium"`. Setting it explicitly is still
  worth doing: it gets recorded in the cost log, so the log states the depth the
  run asked for instead of leaving a reader to assume.
- **`thinking_level` values are case-insensitive** and normalised to lowercase
  (`"HIGH"` and `"high"` are the same). An unrecognised value is rejected at
  config construction, not as a 400 mid-run. Use the `ThinkingLevel` enum if you
  prefer symbols to strings.
- **Model ids without a parseable version** (a custom alias, a tuned-model
  resource path) can't be classified, so either parameter is accepted alone —
  but never both. `thinking_parameter_for(model)` returns `None` for these.
- The version is read from anywhere in the model id, so `models/...` and
  `publishers/google/models/...` prefixes work.

`gemini-2.5-flash` is scheduled for deprecation, but `thinking_budget` remains
fully supported here for as long as you keep using that model.

## Batch API: `run_batch_job()`

There are two ways to process many items. They go through different Gemini
APIs and are billed differently:

| | `run_batches()` | `run_batch_job()` |
|---|---|---|
| API | real-time `generate_content`, many calls concurrently | Gemini Batch API (`batches.create`) |
| `mode` | `GenerationMode.STANDARD` | `GenerationMode.BATCHED` |
| Price | full | `batch_price_multiplier` of full (50% by default) |
| Latency | seconds per call | the whole job typically takes minutes to hours |
| You write | `process_fn(client, batch, call_index)`, which calls `generate()` | `request_fn(batch)` to build a request, `result_fn(batch, response)` to turn a response into rows |

`mode` is enforced both ways, so a log's stated mode always matches the rates it
was billed at. Real-time and batch calls also can't share a resumable cost log:
resuming a log that already holds the other API's calls raises and asks for a
different `log_name`.

```python
from gemini_cost_client import GeminiClient, GeminiConfig, GenerationMode, TieredPricing

config = GeminiConfig(
    model="gemini-3.5-flash",
    pricing=TieredPricing(input_price_per_m=..., output_price_per_m=...),  # real-time rates
    thinking_level="low",
    mode=GenerationMode.BATCHED,
    batch_size=1,                  # items per request
    max_requests_per_job=None,     # everything in one job
    log_name="my_batch_run",
)
client = GeminiClient(config)

await client.run_batch_job(
    items,
    id_fn=lambda it: it["id"],
    request_fn=lambda batch: f"Summarize: {batch[0]['text']}",
    result_fn=lambda batch, response: [{"id": batch[0]["id"], "summary": response.text}],
    output_path="summaries.jsonl",
    error_log_path="summaries.errors.log",
)
```

How a run proceeds:

1. Items already in `output_path` are skipped. The rest are packed
   `batch_size` per request, and requests are grouped `max_requests_per_job`
   per job.
2. Each job is **recorded before it is submitted** in
   `{output_path}.batch_jobs.json` (the job ledger), then created.
3. Every job is polled every `batch_poll_interval_s` until it finishes.
4. For each response: the cost is logged at batch rates, and `result_fn` rows
   are appended to `output_path`. `response` is a normal
   `GenerateContentResponse`, with `.text`, and `.parsed` when you pass a
   `response_schema`.
5. The call returns once every job it is tracking has been collected.

`request_fn` returns the request contents: a string, or anything
`generate_content` accepts. If one request needs its own settings (for example a
per-request system instruction), return
`BatchRequest(contents=..., extra_config={...})` instead. Its `extra_config` is
merged over the shared one. `response_mime_type`, `response_schema`,
`extra_config` and the config's thinking setting apply to every request.
`result_fn` may be sync or async.

### Inline vs file input

- `"inline"` sends requests inside the create call. It is the simplest option,
  but the API caps the request body at ~20MB.
- `"file"` writes a JSONL file, uploads it through the Files API, and submits it
  by name. Results come back as a file and are downloaded. The uploaded input
  file is deleted once the job finishes.
- `"auto"` (default) goes inline unless the serialized requests exceed
  `batch_inline_max_bytes`.

Both paths build requests with google-genai's own converters, so a request sent
by file is exactly what would have been sent inline.

### Resuming, and how double billing is avoided

A batch job keeps running server-side whatever happens to your process.
**Ctrl+C does not cancel it.** Rerun the same script with the same items and
`output_path`:

- **Jobs still running are re-attached, not resubmitted.** Their items are
  excluded from new submissions, and the run waits for and collects them.
- **Lost create responses are resolved before retrying.** Every job gets a
  unique display name. If `create` fails (a timeout after the server already
  accepted the job, for example), the job is looked up by that name before any
  retry, and adopted if it exists. The same lookup settles a job a crashed run
  had recorded but not confirmed.
- **Re-collecting a job never bills twice.** Cost entries for batch responses
  carry `batch_job` and `batch_key`. If a run dies partway through collecting a
  job, the rerun collects it again but skips responses already in the cost log
  and rows already in `output_path`.

What is retried on the next run:

| Outcome | Billed and logged? | Next run |
|---|---|---|
| Job failed, expired, or was cancelled | no | its items are resubmitted |
| One request in a job returned an error | no | that request's items are resubmitted |
| `result_fn` raised for a response | **yes** | its items are resubmitted and **billed again**, so make `result_fn` robust |
| Response returned no rows with `id_field` | yes | same as above |

With `resumable=False` nothing from earlier runs is read, and the ledger is
written to a new timestamped file (`{output_path}.batch_jobs_{ts}.json`), so a
previous run's record of still-running jobs is never overwritten.

## Cost logs

Logs are JSON rather than CSV, one file per run. A log has three top-level keys:

- `metaData`: the full config the run used, so the log is self-describing and
  can be audited or repriced later without the script that produced it.
- `priceResults`: running totals for the whole run, shaped to paste into a
  costing spreadsheet.
- `logs`: one detailed entry per request.

```json
{
  "metaData": {
    "model": "gemini-3.1-pro-preview",
    "pricing": {
      "input_price_per_m": 2.0, "output_price_per_m": 12.0,
      "input_price_per_m_high": 4.0, "output_price_per_m_high": 18.0,
      "high_tier_token_threshold": 200000,
      "cache_read_price_per_m": 0.2, "cache_read_price_per_m_high": 0.4,
      "cache_read_price_per_m_by_modality": null,
      "batch_price_multiplier": 0.5
    },
    "thinking_budget": null,
    "thinking_level": "low",
    "mode": "standard",
    "max_per_call": 25,
    "batch_size": 1,
    "max_concurrency": 20,
    "max_requests_per_job": null,
    "batch_poll_interval_s": 30.0,
    "batch_input": "auto",
    "batch_inline_max_bytes": 15000000,
    "max_retries": 5,
    "retry_base_delay_s": 5.0,
    "resumable": true,
    "cache_storage_price_per_m_hour": 4.5,
    "created_at": "2026-07-30T06:35:11+00:00",
    "last_updated": "2026-07-30T12:13:22+00:00"
  },
  "priceResults": {
    "total_calls": 3339,
    "thinking_budget": null,
    "thinking_level": "low",
    "generation_mode": "standard",
    "total_input_tokens": 3408706,
    "total_cached_tokens": 1200000,
    "total_candidate_tokens": 4127250,
    "total_thinking_tokens": 19842710,
    "total_output_tokens": 23969960,
    "input_price_per_m": 1.36629,
    "output_price_per_m": 12.284,
    "cost_input_usd": 4.657412,
    "cost_cached_read_usd": 0.24,
    "cost_output_usd": 294.484,
    "cost_cache_storage_usd": 1.35,
    "total_cost_usd": 300.491412
  },
  "logs": [
    {
      "timestamp": "2026-07-30T06:35:12+00:00",
      "call_index": 1,
      "label": "Daily conversation",
      "n_items": 25,
      "input_tokens": 1020,
      "cached_tokens": 400,
      "uncached_input_tokens": 620,
      "candidate_tokens": 1225,
      "thinking_tokens": 5931,
      "output_tokens": 7156,
      "tier": "low",
      "input_price_per_m": 2.0,
      "output_price_per_m": 12.0,
      "cache_read_price_per_m": 0.2,
      "cost_uncached_input_usd": 0.00124,
      "cost_cached_read_usd": 0.00008,
      "cost_input_usd": 0.00132,
      "cost_output_usd": 0.085872,
      "call_cost_usd": 0.087192,
      "cumulative_cost_usd": 0.087192
    }
  ]
}
```

In a `mode="batched"` log, each entry also carries `batch_job` (the Batch API job
name) and `batch_key` (the request within it), and its `input_price_per_m` /
`output_price_per_m` are the discounted batch rates actually applied.

### What every `priceResults` key means

**Run identity**

| Key | Meaning |
|---|---|
| `total_calls` | How many Gemini calls have been recorded in this log. Failed calls are never counted, because Gemini does not bill a request that errored before returning |
| `thinking_budget` | The legacy token budget in effect for this run, on a Gemini 2.5 model. `null` on 3.0+ models, which do not accept it. Copied from config, refreshed on every restart. It describes settings, not accumulated totals |
| `thinking_level` | The thinking level in effect for this run, on a Gemini 3.0+ model. `null` on 2.5 models, and `null` on a 3.0+ model when it was left unset (in which case the API applied its own default, `"medium"`). At most one of this and `thinking_budget` is ever non-`null`. Refreshed on every restart, same as above |
| `generation_mode` | `"standard"` (real-time API) or `"batched"` (Batch API), copied from `GeminiConfig.mode`. Every call in the log went through that API, and was priced at that API's rates |

**Token totals**

| Key | Meaning |
|---|---|
| `total_input_tokens` | Sum of `prompt_token_count` across all calls. This is the whole prompt, including any part served from cache |
| `total_cached_tokens` | Sum of `cached_content_token_count`. **A subset of `total_input_tokens`, not extra tokens on top of it.** These are the prompt tokens that came from a context cache and were billed at the cheaper cache-read rate |
| `total_candidate_tokens` | Sum of `candidates_token_count`, the visible generated answer tokens |
| `total_thinking_tokens` | Sum of `thoughts_token_count`, the model's internal reasoning tokens. Broken out separately so they are never hidden, but they are billed at the output rate |
| `total_output_tokens` | `total_candidate_tokens + total_thinking_tokens`. This is the number Gemini actually bills as output |

**Effective rates**

Both of these are computed as real cost divided by real tokens, not copied from config. That means they stay correct even when a run mixes low-tier and high-tier calls, or mixes cached and uncached prompts.

| Key | Meaning |
|---|---|
| `input_price_per_m` | The blended dollars per 1M input tokens actually realized so far: `cost_input_usd / total_input_tokens * 1_000_000`. It will sit *below* your configured `input_price_per_m` whenever cache hits occurred, since cached tokens cost less |
| `output_price_per_m` | The blended dollars per 1M output tokens actually realized: `cost_output_usd / total_output_tokens * 1_000_000` |

**Costs in USD**

| Key | Meaning |
|---|---|
| `cost_input_usd` | Total prompt-side cost. Covers uncached tokens at the input rate plus cached tokens at the cache-read rate |
| `cost_cached_read_usd` | How much of `cost_input_usd` came from discounted cache reads. **This is a breakdown of `cost_input_usd`, not an additional bucket.** Do not add it to the total |
| `cost_output_usd` | Total output-side cost, covering candidate tokens and thinking tokens together |
| `cost_cache_storage_usd` | Hourly rent paid for keeping explicit context caches alive, recorded via `record_cache_storage()`. Kept in its own bucket because it has no output tokens behind it, so folding it elsewhere would corrupt `output_price_per_m` |
| `total_cost_usd` | The grand total, and the number you actually report |

The one arithmetic rule to remember:

```
total_cost_usd == cost_input_usd + cost_output_usd + cost_cache_storage_usd
```

`cost_cached_read_usd` is deliberately *not* in that sum. It is already counted inside `cost_input_usd`.

### How cached tokens are priced

- `cached_tokens` comes from `cached_content_token_count` and is a subset of
  `input_tokens`, not additional tokens.
- The prompt is therefore split and priced in two parts:
  - `uncached_input_tokens` at `input_price_per_m`
  - `cached_tokens` at `cache_read_price_per_m`
- Per call these show up as `cost_uncached_input_usd` and `cost_cached_read_usd`,
  which sum to `cost_input_usd`.
- If you leave `cache_read_price_per_m` unset, cached tokens fall back to the
  full input rate. That is only correct if you never use caching.
- The difference is large on cache-heavy runs. A 100k prompt at a 90% cache hit
  on `gemini-2.5-flash` costs `$0.0057`, not the `$0.030` a flat input rate
  implies.

### How thinking tokens are handled

- They are always broken out separately, as `thinking_tokens` per call and
  `total_thinking_tokens` in `priceResults`.
- They are never hidden inside `candidate_tokens`.
- Billing still folds them into `output_tokens` and `cost_output_usd`, because
  that is what Gemini actually charges for.
- This is unaffected by which parameter set the thinking depth. `thinking_level`
  and `thinking_budget` change how much the model thinks, not how the resulting
  `thoughts_token_count` is counted or priced.

### Resumability

Controlled by `GeminiConfig.resumable`:

- **`True`**: one stable file, `{log_name}.cost.json`.
  - Loaded on init if it already exists.
  - Every call appends to `logs` and rewrites the file.
  - A restart never discards prior cost history; it picks up the running total.
- **`False`**: a new file every run, `{log_name}_{YYYYMMDDTHHMMSSffffff}.cost.json`.
  - Nothing is ever appended to or overwritten from a previous run.
  - Timestamps go to microsecond resolution so two runs started in the same
    second cannot collide on a filename.

Durability:

- Every write is atomic: write to `.tmp`, `fsync`, then rename. A crash
  mid-write cannot leave a truncated, unparseable JSON file behind.
- If a log is somehow unreadable on a resumed run, it is renamed to
  `.corrupt-{timestamp}` and a fresh log is started. The damaged file is never
  deleted, and one bad file cannot permanently block every future run.

## `run_batches()` resumability (real-time)

This mirrors the cost-log behavior above, but for your actual output data:

- Completed rows are flushed to `output_path` as JSONL the moment they exist.
- Already-written ids are read back from `output_path` on startup and skipped.
- A batch that is mid-flight when the process dies is retried in full next run.
- A batch that already returned is never resent.

### Partial batches, and how to avoid paying twice

If your `process_fn` makes **more than one** `generate()` call per batch, a
failure partway through would otherwise discard the calls that already
succeeded and were already billed, so the next run re-sends and re-pays for
them. There are two ways to keep that work:

```python
# 1. async generator: each yield is checkpointed to output_path immediately
async def process_fn(client, batch, call_index):
    for item in batch:
        await client.generate(item["id"], call_index=call_index)
        yield [{"id": item["id"], "result": ...}]

# 2. explicit, for plain coroutines
from gemini_cost_client import PartialBatchError

async def process_fn(client, batch, call_index):
    rows = []
    try:
        for item in batch:
            await client.generate(item["id"], call_index=call_index)
            rows.append({"id": item["id"], "result": ...})
    except Exception as e:
        raise PartialBatchError(rows, cause=e) from e   # completed rows are kept
    return rows
```

With either approach only genuinely unfinished items replay.

A `process_fn` that makes a **single** call per batch needs neither. Returning a
plain list is already all-or-nothing and safe.

## What this module does not do

- **It doesn't know your prompt format or response schema.** You write
  `process_fn` for `run_batches()`, `request_fn`/`result_fn` for
  `run_batch_job()`, or call `.generate()` directly, and pass
  `response_mime_type` and `response_schema` yourself.
- **It doesn't second-guess your pricing numbers.** `TieredPricing` values are
  exactly what you configure. Keep them in sync with Gemini's published pricing
  for the model you are using.
- **It doesn't reconstruct historical cost from logs written by another
  tracker.** The thinking-token gap in particular cannot be recovered
  retroactively once a call has already been made without a thinking-aware
  logger.

## Development

```bash
uv sync              # create the venv and install dependencies
uv run pytest        # run the test suite (130 tests, fully offline)
```

The test suite never touches the network and needs no API key. A fake
google-genai backend is injected in place of the real client, so the retry,
logging, pricing, and resumability code paths run exactly as they do in
production against canned in-memory responses. The Batch API fake builds its
jobs from the same REST JSON the real API returns and parses them with the
SDK's own converters, so batch tests exercise real `BatchJob` and response
objects.
