"""Shared access to chat models and embeddings via OpenRouter (OpenAI-compatible API)."""

from __future__ import annotations

import logging
import os

import openai
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from renardo_loop_agent import observability
from renardo_loop_agent import settings as app_settings

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_CHAT_MODEL = app_settings.DEFAULT_MODEL  # The model list and prices live in settings.py
DEFAULT_EMBEDDING_MODEL = "openai/text-embedding-3-small"
EMBED_BATCH_SIZE = 100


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


def default_chat_model() -> str:
    """CHAT_MODEL from .env / the environment, or the default; needs no API key."""
    load_dotenv()
    return _env_or_default("CHAT_MODEL", DEFAULT_CHAT_MODEL)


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
