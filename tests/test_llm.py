"""Tests for the shared LLM module (no network calls)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from renardo_loop_agent.core import llm
from renardo_loop_agent.core.llm import (
    LLMConfigError,
    embed_texts,
    get_chat_model,
    get_settings,
)

ENV_VARS = ("OPENROUTER_API_KEY", "OPENROUTER_BASE_URL", "CHAT_MODEL", "EMBEDDING_MODEL")


class FakeEmbeddings:
    """Records create() calls and returns one fake vector per input text."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def create(self, *, model: str, input: list[str]) -> SimpleNamespace:
        self.calls.append({"model": model, "input": list(input)})
        items = [
            SimpleNamespace(index=i, embedding=[float(len(self.calls)), float(i)])
            for i in range(len(input))
        ]
        # Return items in reverse order to check that embed_texts sorts by index
        return SimpleNamespace(data=list(reversed(items)))


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Neutralize LLM env vars ("" = unset; deleting them would let another module's
    load_dotenv() restore the .env values) and stop the real .env file from being loaded."""
    for name in ENV_VARS:
        monkeypatch.setenv(name, "")
    monkeypatch.setattr(llm, "load_dotenv", lambda *args, **kwargs: False)


@pytest.fixture
def api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Set a dummy API key."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")


@pytest.fixture
def fake_embeddings(monkeypatch: pytest.MonkeyPatch, api_key: None) -> FakeEmbeddings:
    """Replace the OpenAI client with a fake that has only embeddings.create()."""
    embeddings = FakeEmbeddings()
    client = SimpleNamespace(embeddings=embeddings)
    monkeypatch.setattr(llm, "get_openai_client", lambda: client)
    return embeddings


def test_missing_key_raises() -> None:
    with pytest.raises(LLMConfigError, match="OPENROUTER_API_KEY is not set"):
        get_settings()


def test_empty_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "  ")
    with pytest.raises(LLMConfigError):
        get_settings()


def test_defaults_are_applied(api_key: None) -> None:
    settings = get_settings()
    assert settings.openrouter_api_key == "test-key"
    assert settings.openrouter_base_url == "https://openrouter.ai/api/v1"
    assert settings.chat_model == "anthropic/claude-haiku-5.5"
    assert settings.embedding_model == "openai/text-embedding-3-small"


def test_env_values_override_defaults(monkeypatch: pytest.MonkeyPatch, api_key: None) -> None:
    monkeypatch.setenv("CHAT_MODEL", "anthropic/claude-sonnet")
    monkeypatch.setenv("EMBEDDING_MODEL", "openai/text-embedding-3-large")
    settings = get_settings()
    assert settings.chat_model == "anthropic/claude-sonnet"
    assert settings.embedding_model == "openai/text-embedding-3-large"


def test_chat_model_uses_settings(api_key: None) -> None:
    chat = get_chat_model()
    assert chat.model_name == "anthropic/claude-haiku-5.5"
    assert chat.openai_api_base == "https://openrouter.ai/api/v1"
    assert chat.temperature is None  # Claude Haiku 5.5 (the default) is not sent a temperature
    assert chat.max_tokens is None


def test_chat_model_override(api_key: None) -> None:
    chat = get_chat_model(model="other/model", temperature=0.1, max_tokens=256)
    assert chat.model_name == "other/model"
    assert chat.temperature == 0.1
    assert chat.max_tokens == 256


def test_embed_texts_keeps_input_order(fake_embeddings: FakeEmbeddings) -> None:
    vectors = embed_texts(["a", "b", "c"])
    assert vectors == [[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]]
    assert fake_embeddings.calls[0]["model"] == "openai/text-embedding-3-small"


def test_embed_texts_batches_of_100(fake_embeddings: FakeEmbeddings) -> None:
    texts = [f"text {i}" for i in range(250)]
    vectors = embed_texts(texts)

    assert [len(call["input"]) for call in fake_embeddings.calls] == [100, 100, 50]
    assert fake_embeddings.calls[1]["input"][0] == "text 100"
    assert len(vectors) == 250
    # Second batch, first item
    assert vectors[100] == [2.0, 0.0]
    assert vectors[-1] == [3.0, 49.0]


def test_embed_texts_empty_input(fake_embeddings: FakeEmbeddings) -> None:
    assert embed_texts([]) == []
    assert fake_embeddings.calls == []


# ---------------------------------------------------------------- provider errors (blocked models)


@pytest.mark.parametrize(
    "text",
    ["Model blocked by guardrail", "No endpoints found matching your data policy (Free model training)"],
)
def test_blocked_model_gets_a_clear_message(text: str) -> None:
    from helpers import provider_error

    exc = provider_error(404, text)
    assert llm.is_model_blocked(exc)
    message = llm.provider_error_message(exc, "google/gemini-2.5-pro")
    assert message is not None
    assert message.startswith("The model `google/gemini-2.5-pro` is blocked by the provider for this API key")
    assert "Choose another model" in message and text[:20] in message


@pytest.mark.parametrize(
    ("status", "text", "expected"),
    [
        (404, "No such model", "was not found at the provider"),
        (401, "Invalid key", "rejected the API key"),
        (402, "Insufficient credits", "no credits left"),
        (403, "Forbidden", "is blocked by the provider"),
        (429, "Rate limit", "rate-limiting"),
        (500, "Internal error", "returned an error"),
    ],
)
def test_provider_errors_get_clear_messages(status: int, text: str, expected: str) -> None:
    from helpers import provider_error

    message = llm.provider_error_message(provider_error(status, text), "a/model")
    assert message is not None and expected in message
    assert llm.is_model_blocked(provider_error(status, text)) is (status == 403)


def test_non_provider_errors_get_no_provider_message() -> None:
    import httpx2
    import openai

    assert llm.provider_error_message(ValueError("x")) is None
    assert not llm.is_model_blocked(ValueError("x"))
    request = httpx2.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    connection = llm.provider_error_message(openai.APIConnectionError(request=request))
    assert connection is not None and "Cannot reach the model provider" in connection
    assert "the selected model" in str(llm.provider_error_message(openai.APIStatusError(
        "boom", response=httpx2.Response(500, request=request), body=None)))


# ---------------------------------------------------------------- where to pick another model


@pytest.mark.parametrize(
    ("status", "text"),
    [(403, "Forbidden"), (404, "Model blocked by guardrail"), (404, "No such model")],
)
def test_a_refused_or_unknown_model_points_to_the_developer_settings(status: int, text: str) -> None:
    from helpers import provider_error

    message = llm.provider_error_message(provider_error(status, text), "a/model")
    assert message is not None and str(status) in message
    assert "another model in Developer settings (DEV_MODE=true)" in message and "CHAT_MODEL" in message


def test_other_provider_errors_do_not_mention_the_model_picker() -> None:
    from helpers import provider_error

    for status in (401, 402, 429, 500):
        message = llm.provider_error_message(provider_error(status, "x"), "a/model")
        assert message is not None and "Developer settings" not in message


def test_the_evaluation_wording_has_no_developer_settings() -> None:
    from helpers import provider_error

    message = llm.provider_error_message(provider_error(403, "Forbidden"), "a/judge", choose_hint=False)
    assert message is not None and "Developer settings" not in message and "Choose another model" in message
    assert "Developer settings" not in (llm.provider_error_message(provider_error(404, "No such"), "a/judge", choose_hint=False) or "")


def test_a_chat_model_that_differs_from_the_default_is_logged_once(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(llm, "_warned_override", False)
    monkeypatch.setenv("CHAT_MODEL", "openai/gpt-4.1-mini")
    with caplog.at_level("WARNING", logger=llm.logger.name):
        assert llm.default_chat_model() == "openai/gpt-4.1-mini"
        llm.default_chat_model()
    warnings = [r for r in caplog.records if "overrides the default model" in r.getMessage()]
    assert len(warnings) == 1 and llm.DEFAULT_CHAT_MODEL in warnings[0].getMessage()

    monkeypatch.setattr(llm, "_warned_override", False)
    monkeypatch.setenv("CHAT_MODEL", llm.DEFAULT_CHAT_MODEL)
    caplog.clear()
    with caplog.at_level("WARNING", logger=llm.logger.name):
        llm.default_chat_model()
    assert not caplog.records
