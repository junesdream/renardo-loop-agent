"""Shared access to chat models and embeddings via OpenRouter (OpenAI-compatible API)."""

from __future__ import annotations

import logging
import os
import re

import openai
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from renardo_loop_agent.core import observability
from renardo_loop_agent.core import settings as app_settings

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_CHAT_MODEL = app_settings.DEFAULT_MODEL  # The model list and prices live in settings.py
DEFAULT_EMBEDDING_MODEL = "openai/text-embedding-3-small"
EMBED_BATCH_SIZE = 100


# OpenRouter answers 404 (or 403) when a model is blocked for this key: guardrails, the account's
# data policy ("No endpoints found matching your data policy") or provider restrictions
BLOCKED_PATTERN = re.compile(r"guardrail|blocked|data policy|not allowed|forbidden|moderation", re.IGNORECASE)
PROVIDER_TEXT_CHARS = 200


class LLMConfigError(RuntimeError):
    """Raised when the LLM configuration is missing or invalid."""


class Settings(BaseModel):
    """OpenRouter settings read from the environment."""

    openrouter_api_key: str
    openrouter_base_url: str = DEFAULT_BASE_URL
    chat_model: str = DEFAULT_CHAT_MODEL
    embedding_model: str = DEFAULT_EMBEDDING_MODEL


def get_settings() -> Settings:
    """Load settings from .env and the environment; the API key is required."""
    load_dotenv()

    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise LLMConfigError(
            "OPENROUTER_API_KEY is not set. Copy .env.example to .env and add your key."
        )

    return Settings(
        openrouter_api_key=api_key,
        openrouter_base_url=_env_or_default("OPENROUTER_BASE_URL", DEFAULT_BASE_URL),
        chat_model=_env_or_default("CHAT_MODEL", DEFAULT_CHAT_MODEL),
        embedding_model=_env_or_default("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
    )


_warned_override = False


def default_chat_model() -> str:
    """CHAT_MODEL from .env / the environment, or the default; needs no API key. A CHAT_MODEL that
    differs from the default wins over it, so a stale line in .env keeps an old model alive: that is
    logged once (a changed default is otherwise silently ignored)."""
    global _warned_override
    load_dotenv()
    model = _env_or_default("CHAT_MODEL", DEFAULT_CHAT_MODEL)
    if model != DEFAULT_CHAT_MODEL and not _warned_override:
        _warned_override = True
        logger.warning(
            "CHAT_MODEL=%s (.env or environment) overrides the default model %s. Remove or change the "
            "CHAT_MODEL line to use the default.", model, DEFAULT_CHAT_MODEL,
        )
    return model


def get_chat_model(
    model: str | None = None,
    temperature: float = 0.7,
    max_tokens: int | None = None,
) -> ChatOpenAI:
    """Return a LangChain chat model; `model` overrides CHAT_MODEL. max_tokens caps each answer
    (None: the provider's default). temperature is not sent to models that reject it
    (settings.ModelChoice.supports_temperature)."""
    settings = get_settings()
    name = model or settings.chat_model
    return ChatOpenAI(
        model=name,
        api_key=settings.openrouter_api_key,
        base_url=settings.openrouter_base_url,
        temperature=app_settings.temperature_for(name, temperature),
        max_tokens=max_tokens,
    )


def get_openai_client() -> openai.OpenAI:
    """Return an OpenAI SDK client pointed at OpenRouter (used for embeddings). With LangSmith
    tracing on it is wrapped, so embedding calls show up in the traces too."""
    settings = get_settings()
    client = openai.OpenAI(
        api_key=settings.openrouter_api_key,
        base_url=settings.openrouter_base_url,
    )
    return observability.wrap_openai_client(client)


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed texts with EMBEDDING_MODEL in batches; output order matches input order."""
    if not texts:
        return []

    settings = get_settings()
    client = get_openai_client()
    vectors: list[list[float]] = []

    for start in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = texts[start : start + EMBED_BATCH_SIZE]
        response = client.embeddings.create(model=settings.embedding_model, input=batch)
        # The API returns an index per item; sort by it to keep the input order
        items = sorted(response.data, key=lambda item: item.index)
        vectors.extend(list(item.embedding) for item in items)

    logger.info("Embedded %d texts with %s", len(texts), settings.embedding_model)
    return vectors


def _env_or_default(name: str, default: str) -> str:
    """Return the env var value, or the default if it is unset or empty."""
    value = os.getenv(name, "").strip()
    return value or default


def _provider_text(exc: BaseException) -> str:
    text = " ".join(str(getattr(exc, "message", "") or exc).split())
    return text if len(text) <= PROVIDER_TEXT_CHARS else text[: PROVIDER_TEXT_CHARS - 1] + "…"


def is_model_blocked(exc: BaseException) -> bool:
    """True if the provider refuses the model for this API key (not a temporary error)."""
    if not isinstance(exc, openai.APIStatusError):
        return False
    return exc.status_code == 403 or (exc.status_code == 404 and bool(BLOCKED_PATTERN.search(_provider_text(exc))))


CHOOSE_MODEL = "Choose another model in Developer settings (DEV_MODE=true) or set CHAT_MODEL in .env"


def provider_error_message(exc: BaseException, model: str | None = None, choose_hint: bool = True) -> str | None:
    """A clear message for an error of the model provider (OpenRouter), or None if `exc` is not
    one (the caller then shows its own text). Never a traceback. For a refused or unknown model
    (403 / 404) the message says where to pick another one (`choose_hint`: the app's wording, off
    for the evaluation, which has no Developer settings)."""
    subject = f"The model `{model}`" if model else "The selected model"  # Starts a sentence
    name = f"`{model}`" if model else "the selected model"  # Inside a sentence
    if isinstance(exc, openai.APIConnectionError):  # Includes timeouts
        return "Cannot reach the model provider (network or timeout). Check the connection and try again."
    if not isinstance(exc, openai.APIStatusError):
        return None
    status, text = exc.status_code, _provider_text(exc)
    if is_model_blocked(exc):
        pick = f"{CHOOSE_MODEL}, " if choose_hint else "Choose another model, "
        return (
            f"{subject} is blocked by the provider for this API key ({status}: {text}). {pick}"
            "or allow it in your OpenRouter settings (guardrails / data policy)."
        )
    if status == 404:
        pick = f" {CHOOSE_MODEL}." if choose_hint else ""
        return f"{subject} was not found at the provider (404: {text}). Check the model ID.{pick}"
    if status == 401:
        return "The provider rejected the API key (401). Check OPENROUTER_API_KEY in .env."
    if status == 402:
        return f"The provider account has no credits left for {name} (402). Top up your OpenRouter credits."
    if status == 429:
        return f"The provider is rate-limiting {name} (429). Wait a moment and try again."
    return f"The model provider returned an error for {name} ({status}: {text})."

