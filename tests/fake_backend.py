"""
Shared offline stand-in for google.genai, used by both the pytest suite
(conftest.py) and the standalone demo/try-your-config scripts. Nothing here
touches the network.

The real-time fake (FakeModels) is pure SimpleNamespace. The Batch API fake
(FakeBatches / FakeFiles) deliberately does import google.genai's types and
converters: it builds its jobs from the same REST-shaped JSON the real API
returns and parses them with the SDK's own code, so tests exercise real
BatchJob / InlinedResponse / GenerateContentResponse objects and real state
enums rather than a hand-made imitation of them.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any, Callable

from google.genai import _common
from google.genai import batches as genai_batches
from google.genai import types as genai_types

from gemini_cost_client.client import GeminiClient
from gemini_cost_client.config import GeminiConfig


def make_usage(
    prompt_tokens: int = 100,
    cached_tokens: int = 0,
    candidate_tokens: int = 50,
    thinking_tokens: int = 0,
) -> SimpleNamespace:
    """Fake `usage_metadata` shaped like the real google-genai response field."""
    return SimpleNamespace(
        prompt_token_count=prompt_tokens,
        cached_content_token_count=cached_tokens,
        candidates_token_count=candidate_tokens,
        thoughts_token_count=thinking_tokens,
    )


class FakeModels:
    """Stands in for `genai.Client().models`. `generate_content` is called via
    `asyncio.to_thread` in client.py, so it must be a plain sync callable --
    never touches the network, never imports anything from google.genai."""

    def __init__(self, responder: Callable[..., Any]) -> None:
        self._responder = responder
        self.calls: list[dict] = []

    def generate_content(self, *, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        return self._responder(len(self.calls), model=model, contents=contents, config=config)


def rest_response(text: str, prompt_tokens: int = 1000, candidate_tokens: int = 500,
                  thinking_tokens: int = 0, cached_tokens: int = 0) -> dict:
    """A GenerateContentResponse in the REST (camelCase) shape the Batch API returns."""
    return {
        "candidates": [{"content": {"parts": [{"text": text}], "role": "model"}, "finishReason": "STOP"}],
        "usageMetadata": {
            "promptTokenCount": prompt_tokens,
            "candidatesTokenCount": candidate_tokens,
            "thoughtsTokenCount": thinking_tokens,
            "cachedContentTokenCount": cached_tokens,
        },
    }


def default_batch_responder(key: str, request: dict) -> dict:
    """Per-request result for a fake batch job. Return a REST response dict,
    or {"error": {"code": ..., "message": ...}} to fail just that request."""
    return rest_response(f"answer-{key}")


class FakeBatches:
    """Stands in for `genai.Client().batches` (Gemini Developer API flavour).

    Knobs, all optional:
      polls_until_done   -- get() calls before a job reaches its final state
      final_states       -- per created job, in order; default BATCH_STATE_SUCCEEDED
      lose_create_responses -- this many create() calls DO create the job but
                            then raise, like a timeout after the server accepted it
      fail_gets          -- this many get() calls raise before any succeed
    """

    def __init__(self, backend: "FakeGenaiClient", responder: Callable[[str, dict], dict]) -> None:
        self._backend = backend
        self._responder = responder
        self.jobs: dict[str, dict] = {}
        self.create_calls: list[dict] = []
        self.polls_until_done = 1
        self.final_states: list[str] = []
        self.lose_create_responses = 0
        self.fail_gets = 0

    def _to_job(self, name: str) -> genai_types.BatchJob:
        job = self.jobs[name]
        metadata: dict = {"displayName": job["display_name"], "state": job["state"], "model": job["model"]}
        if job["state"] == "BATCH_STATE_SUCCEEDED":
            results = []
            for req in job["requests"]:
                out = self._responder(req["key"], req["request"])
                entry = {"metadata": {"key": req["key"]}}
                entry.update({"error": out["error"]} if "error" in out else {"response": out})
                results.append(entry)
            if job["input"] == "file":
                results_file = f"files/results-{name.split('/')[-1]}"
                lines = [
                    json.dumps({"key": r["metadata"]["key"], **{k: v for k, v in r.items() if k != "metadata"}})
                    for r in results
                ]
                self._backend.files.store[results_file] = ("\n".join(lines) + "\n").encode("utf-8")
                metadata["output"] = {"responsesFile": results_file}
            else:
                metadata["output"] = {"inlinedResponses": {"inlinedResponses": results}}
        elif job["state"] in ("BATCH_STATE_FAILED", "BATCH_STATE_EXPIRED", "BATCH_STATE_CANCELLED"):
            job.setdefault("error", {"code": 13, "message": f"simulated {job['state']}"})
        payload = {"name": name, "metadata": metadata}
        if job.get("error"):
            payload["error"] = job["error"]
        return genai_types.BatchJob._from_response(
            response=genai_batches._BatchJob_from_mldev(payload), kwargs={}
        )

    def create(self, *, model, src, config=None):
        name = f"batches/fake-{len(self.jobs) + 1}"
        if isinstance(src, str):
            requests = [json.loads(line) for line in self._backend.files.store[src].decode().splitlines() if line]
            kind = "file"
        else:
            requests = []
            for r in src:
                wire = genai_batches._InlinedRequest_to_mldev(self._backend._api_client, r)
                wire = _common.encode_unserializable_types(_common.convert_to_dict(wire))
                requests.append({"key": wire["metadata"]["key"], "request": wire["request"]})
            kind = "inline"
        self.create_calls.append({"model": model, "src": src, "config": config, "requests": requests})
        final = self.final_states[len(self.jobs)] if len(self.jobs) < len(self.final_states) else "BATCH_STATE_SUCCEEDED"
        self.jobs[name] = {
            "display_name": getattr(config, "display_name", None), "model": model, "state": "BATCH_STATE_PENDING",
            "final": final, "polls": 0, "requests": requests, "input": kind,
        }
        if self.lose_create_responses > 0:
            self.lose_create_responses -= 1
            raise TimeoutError("simulated: job was created but the response was lost")
        return self._to_job(name)

    def get(self, *, name, config=None):
        if self.fail_gets > 0:
            self.fail_gets -= 1
            raise ConnectionError("simulated transient poll failure")
        job = self.jobs[name]
        job["polls"] += 1
        job["state"] = job["final"] if job["polls"] >= self.polls_until_done else "BATCH_STATE_RUNNING"
        return self._to_job(name)

    def list(self, *, config=None):
        return [self._to_job(name) for name in self.jobs]


class FakeFiles:
    """Stands in for `genai.Client().files`: upload/download/delete in memory."""

    def __init__(self) -> None:
        self.store: dict[str, bytes] = {}
        self.uploads: list[dict] = []
        self.deleted: list[str] = []

    def upload(self, *, file, config=None):
        name = f"files/upload-{len(self.uploads) + 1}"
        with open(file, "rb") as f:
            self.store[name] = f.read()
        self.uploads.append({"name": name, "config": config, "content": self.store[name].decode("utf-8")})
        return SimpleNamespace(name=name)

    def download(self, *, file, config=None):
        return self.store[file]

    def delete(self, *, name, config=None):
        self.deleted.append(name)
        self.store.pop(name, None)


class FakeGenaiClient:
    def __init__(
        self,
        responder: Callable[..., Any],
        batch_responder: Callable[[str, dict], dict] | None = None,
    ) -> None:
        self.models = FakeModels(responder)
        # The SDK's request converters only consult `vertexai` on the API
        # client; False selects the Gemini Developer API wire format.
        self._api_client = SimpleNamespace(vertexai=False)
        self.files = FakeFiles()
        self.batches = FakeBatches(self, batch_responder or default_batch_responder)


def default_responder(call_number: int, **_kwargs) -> SimpleNamespace:
    """Default fake response: usage grows a bit each call, no errors."""
    return SimpleNamespace(
        text=f"response-{call_number}",
        usage_metadata=make_usage(
            prompt_tokens=100 + call_number,
            candidate_tokens=50,
            thinking_tokens=0,
        ),
    )


def offline_client(
    config: GeminiConfig,
    responder: Callable[..., Any] | None = None,
    batch_responder: Callable[[str, dict], dict] | None = None,
) -> GeminiClient:
    """Build a real GeminiClient wired to a FakeGenaiClient -- exercises the
    exact same retry/logging/resumability code paths as production, no
    network, no real API key needed."""
    client = GeminiClient(config, api_key="fake-key-offline")
    client._client = FakeGenaiClient(responder or default_responder, batch_responder)
    return client
