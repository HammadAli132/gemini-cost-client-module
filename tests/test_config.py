"""Validation tests for GeminiConfig.__post_init__."""

from __future__ import annotations

import pytest

from gemini_cost_client.config import (
    GeminiConfig,
    ThinkingLevel,
    ThinkingParameterError,
    TieredPricing,
    gemini_version,
    thinking_parameter_for,
)

P = TieredPricing(input_price_per_m=1.0, output_price_per_m=2.0)

LEGACY_MODEL = "gemini-2.5-flash"
MODERN_MODELS = ["gemini-3.1-pro-preview", "gemini-3.5-flash", "gemini-3.6-flash"]


@pytest.mark.parametrize(
    "kwargs, field",
    [
        ({"max_retries": 0}, "max_retries"),
        ({"max_retries": -1}, "max_retries"),
        ({"batch_size": 0}, "batch_size"),
        ({"max_concurrency": 0}, "max_concurrency"),
        ({"max_per_call": 0}, "max_per_call"),
    ],
)
def test_invalid_config_values_rejected(kwargs, field):
    """max_retries=0 in particular used to sail through and make generate()
    send no request at all, then raise 'failed after 0 attempts'."""
    with pytest.raises(ValueError, match=field):
        GeminiConfig(model="m", pricing=P, **kwargs)


def test_valid_config_accepted():
    cfg = GeminiConfig(model="m", pricing=P, max_retries=1, batch_size=1, max_concurrency=1)
    assert cfg.max_retries == 1


# --------------------------------------------------------------------------
# thinking_budget (legacy, 2.5 only) vs thinking_level (3.0+)
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "model, expected",
    [
        ("gemini-2.5-flash", (2, 5)),
        ("gemini-2.5-flash-lite", (2, 5)),
        ("models/gemini-3.1-pro-preview", (3, 1)),
        ("publishers/google/models/gemini-3.5-flash", (3, 5)),
        ("gemini-3.6-flash", (3, 6)),
        ("gemini-4", (4, 0)),
        ("some-tuned-alias", None),
    ],
)
def test_gemini_version_parsing(model, expected):
    assert gemini_version(model) == expected


@pytest.mark.parametrize(
    "model, expected",
    [
        ("gemini-2.5-flash", "thinking_budget"),
        ("gemini-3.1-pro-preview", "thinking_level"),
        ("gemini-3.5-flash", "thinking_level"),
        ("gemini-3.6-flash", "thinking_level"),
        # Unversioned/unrecognised ids can't be classified -- None means
        # "accept either", not "assume legacy".
        ("my-custom-alias", None),
    ],
)
def test_thinking_parameter_for_model(model, expected):
    assert thinking_parameter_for(model) == expected


@pytest.mark.parametrize("model", MODERN_MODELS)
def test_thinking_budget_rejected_on_3x_models(model):
    """The core regression this guards: 3.0+ models ignore thinking_budget
    outright, so a run the caller believed was capped would quietly execute
    uncapped and bill for it."""
    with pytest.raises(ThinkingParameterError) as exc:
        GeminiConfig(model=model, pricing=P, thinking_budget=-1)
    message = str(exc.value)
    assert "thinking_budget is not supported" in message
    assert "thinking_level" in message, "the error must say what to use instead"


@pytest.mark.parametrize("model", MODERN_MODELS)
def test_thinking_level_accepted_on_3x_models(model):
    cfg = GeminiConfig(model=model, pricing=P, thinking_level="high")
    assert cfg.thinking_level is ThinkingLevel.HIGH
    assert cfg.thinking_level_value == "high"
    assert cfg.thinking_budget is None


def test_thinking_budget_accepted_on_25_flash():
    cfg = GeminiConfig(model=LEGACY_MODEL, pricing=P, thinking_budget=1024)
    assert cfg.thinking_budget == 1024
    assert cfg.thinking_level is None


def test_thinking_level_rejected_on_25_flash():
    with pytest.raises(ThinkingParameterError) as exc:
        GeminiConfig(model=LEGACY_MODEL, pricing=P, thinking_level="low")
    assert "thinking_level is not supported" in str(exc.value)
    assert "thinking_budget" in str(exc.value)


@pytest.mark.parametrize("model", [LEGACY_MODEL, *MODERN_MODELS, "unversioned-alias"])
def test_both_thinking_parameters_rejected(model):
    """Sending both is a hard 400 from the API, so it's rejected for every
    model -- including ids this module can't version-classify."""
    with pytest.raises(ThinkingParameterError, match="400"):
        GeminiConfig(model=model, pricing=P, thinking_budget=128, thinking_level="low")


@pytest.mark.parametrize("value", ["minimal", "low", "medium", "high", "HIGH", " Medium "])
def test_thinking_level_values_normalized(value):
    cfg = GeminiConfig(model="gemini-3.5-flash", pricing=P, thinking_level=value)
    assert cfg.thinking_level is ThinkingLevel(value.strip().lower())


@pytest.mark.parametrize("value", ["none", "max", "dynamic", "", "-1"])
def test_invalid_thinking_level_rejected(value):
    with pytest.raises(ThinkingParameterError, match="must be one of"):
        GeminiConfig(model="gemini-3.5-flash", pricing=P, thinking_level=value)


def test_thinking_level_given_a_token_count_is_rejected():
    """A plausible mistake while migrating off thinking_budget: passing the
    old integer budget into the new string parameter."""
    with pytest.raises(ThinkingParameterError, match="must be a string"):
        GeminiConfig(model="gemini-3.5-flash", pricing=P, thinking_level=1024)


def test_unversioned_model_accepts_either_parameter_alone():
    assert GeminiConfig(model="custom-alias", pricing=P, thinking_budget=256).thinking_budget == 256
    assert GeminiConfig(model="custom-alias", pricing=P, thinking_level="low").thinking_level_value == "low"


def test_metadata_reports_both_thinking_fields():
    meta = GeminiConfig(model="gemini-3.6-flash", pricing=P, thinking_level="minimal").to_metadata()
    assert meta["thinking_level"] == "minimal"
    assert meta["thinking_budget"] is None
