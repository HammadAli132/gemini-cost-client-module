"""
Shared offline stand-in for google.genai, used by both the pytest suite
(conftest.py) and the standalone demo/try-your-config scripts. Nothing here
ever imports google.genai or touches the network.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Callable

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


class FakeGenaiClient:
    def __init__(self, responder: Callable[..., Any]) -> None:
        self.models = FakeModels(responder)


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


def offline_client(config: GeminiConfig, responder: Callable[..., Any] | None = None) -> GeminiClient:
    """Build a real GeminiClient wired to a FakeGenaiClient -- exercises the
    exact same retry/logging/resumability code paths as production, no
    network, no real API key needed."""
    client = GeminiClient(config, api_key="fake-key-offline")
    client._client = FakeGenaiClient(responder or default_responder)
    return client
