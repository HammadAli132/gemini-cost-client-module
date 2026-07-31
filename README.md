# gemini-cost-client

A Gemini calling client with accurate, built-in cost tracking.

It exists to replace an ad-hoc CSV-based cost tracker that had three bugs:

1. **Thinking tokens weren't billed.**
   - `usage_metadata.thoughts_token_count` is billed at the output-token rate.
   - It is reported in a field separate from `candidates_token_count`.
   - The old tracker only read `candidates_token_count`, so any call using a
     thinking budget (`thinking_budget=-1` or `>0`) had its real cost silently
     undercounted.
   - In one real run that was roughly 5x off: $79.77 logged vs $423 actually billed.

2. **No tiered pricing.**
   - Some models (for example `gemini-3.1-pro-preview`) charge a higher rate
     once a single call's prompt token count crosses a threshold such as 200k.
   - The old tracker only supported a flat rate, so large-context calls were
     always billed at the cheap tier.

3. **Thinking config could be silently omitted.**
   - Nothing forced a thinking budget to be set consistently.
   - One call site simply forgot to pass `thinking_config`, so the model fell
     back to its own default thinking behavior, uncosted and unaudited.

All three are fixed by putting pricing and thinking-budget settings in a single
config object that both the API client and the cost logger read from. There is
no call site where either can be forgotten.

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

For a model with tiered pricing and a thinking budget:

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
    thinking_budget=128,       # fixed floor budget, use -1 for dynamic/unbounded
    resumable=True,
    log_dir="cost_logs",
    log_name="my_pro_run",
)
```

> **Prices are not fetched or validated at runtime.** The numbers above are
> whatever you type in. Check them against Gemini's current published pricing
> before trusting a bill, especially for `-preview` models.

More examples:

- `examples/example_usage.py` has three runnable modes: a single standard call,
  a resumable batched run, and a multi-call batch with incremental checkpointing.
- `tests/try_config.py` dry-runs a single hand-written config fully offline.
- `tests/mock_run_demo.py` exercises every standard/batched and resumable/new
  combination offline.

## Config: `GeminiConfig`

One object holds everything both the client and the logger need.

| Field | Meaning |
|---|---|
| `model` | Gemini model name |
| `pricing` | a `TieredPricing`, see below |
| `thinking_budget` | `None` = don't send `thinking_config` at all; `-1` = dynamic; `0` = disabled (only valid on models that allow it); `>0` = fixed token cap |
| `mode` | `GenerationMode.STANDARD` or `.BATCHED`. Informational only, recorded in the log. It does not change client behavior; you call `.generate()` or `.run_batches()` directly either way |
| `max_per_call` | how many items you intend to pack per call. Read by your own prompt-building code, for example via `split_count()` |
| `batch_size` | work items grouped into one call in `run_batches()` |
| `max_concurrency` | concurrent in-flight calls in `run_batches()` |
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

Cache pricing is identical in standard and batched generation modes.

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
      "cache_read_price_per_m_by_modality": null
    },
    "thinking_budget": -1,
    "mode": "batched",
    "max_per_call": 25,
    "batch_size": 1,
    "max_concurrency": 20,
    "max_retries": 5,
    "retry_base_delay_s": 5.0,
    "resumable": true,
    "cache_storage_price_per_m_hour": 4.5,
    "created_at": "2026-07-30T06:35:11+00:00",
    "last_updated": "2026-07-30T12:13:22+00:00"
  },
  "priceResults": {
    "total_calls": 3339,
    "thinking_budget": -1,
    "generation_mode": "batched",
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

### What every `priceResults` key means

**Run identity**

| Key | Meaning |
|---|---|
| `total_calls` | How many Gemini calls have been recorded in this log. Failed calls are never counted, because Gemini does not bill a request that errored before returning |
| `thinking_budget` | The thinking budget in effect for this run. Copied from config, refreshed on every restart. It describes settings, not accumulated totals |
| `generation_mode` | `"standard"` or `"batched"`, copied from `GeminiConfig.mode`. Informational only |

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

## `run_batches()` resumability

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
  `process_fn` for `run_batches()`, or call `.generate()` directly, and pass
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
uv run pytest        # run the test suite (55 tests, fully offline)
```

The test suite never touches the network and needs no API key. A fake
google-genai backend is injected in place of the real client, so the retry,
logging, pricing, and resumability code paths run exactly as they do in
production against canned in-memory responses.
