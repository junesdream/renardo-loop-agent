"""LLM observability with LangSmith.

LangChain and LangGraph trace by themselves once LANGSMITH_TRACING=true and LANGSMITH_API_KEY
are set (read from .env: the package __init__ loads it before any LangChain import, because
langsmith caches the variables on first read). This module adds what tracing alone lacks:
- run_config(): run name, tags and metadata (thread, mode, model, tone, explanation level) for
  every graph run and help call, so traces can be filtered per session and setting;
- wrap_openai_client(): the raw OpenAI client of the embeddings is traced too.
With tracing off nothing changes: the config only carries names and tags, and the client stays
unwrapped.
"""

from __future__ import annotations

import os
from typing import Any

TRACING_ENV = "LANGSMITH_TRACING"
API_KEY_ENV = "LANGSMITH_API_KEY"
PROJECT_ENV = "LANGSMITH_PROJECT"
DEFAULT_PROJECT = "renardo-loop-agent"
APP_TAG = "renardo-loop-agent"
TRUE_VALUES = {"1", "true", "yes", "on"}


def tracing_enabled() -> bool:
    """True if LANGSMITH_TRACING is true and LANGSMITH_API_KEY is set."""
    flag = os.getenv(TRACING_ENV, "").strip().lower() in TRUE_VALUES
    return flag and bool(os.getenv(API_KEY_ENV, "").strip())


def project_name() -> str:
    return os.getenv(PROJECT_ENV, "").strip() or DEFAULT_PROJECT


def status_line() -> str:
    """'Tracing: on · project renardo-loop-agent' for the developer settings."""
    return f"Tracing: {'on' if tracing_enabled() else 'off'} · project {project_name()}"


def run_config(
    thread_id: str,
    mode: str,
    model: str,
    user_id: str | None = None,
    tone: str | None = None,
    explanation: str | None = None,
    run_name: str | None = None,
) -> dict[str, Any]:
    """Run name, tags and metadata for one graph run or LLM call (merge with merge_config)."""
    metadata: dict[str, Any] = {
        "thread_id": thread_id,
        "mode": mode,
        "model": model,
        "tone": tone,
        "explanation_level": explanation,
    }
    if user_id is not None:
        metadata["user_id"] = user_id
    return {
        "run_name": run_name or f"renardo-{mode}",
        "tags": [mode, model, APP_TAG],
        "metadata": metadata,
    }


def merge_config(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    """`base` (thread_id in configurable, recursion_limit, ...) plus run name, tags and metadata
    of `extra`. configurable always comes from base, so the checkpointer finds the thread."""
    merged = {**base, **{k: v for k, v in extra.items() if k not in ("tags", "metadata", "configurable")}}
    tags = [*(base.get("tags") or []), *(extra.get("tags") or [])]
    merged["tags"] = list(dict.fromkeys(tag for tag in tags if tag))  # No duplicates, no empty tags
    merged["metadata"] = {**(base.get("metadata") or {}), **(extra.get("metadata") or {})}
    if "configurable" in base:
        merged["configurable"] = base["configurable"]
    return merged


def wrap_openai_client(client: Any) -> Any:
    """The client wrapped with langsmith.wrappers.wrap_openai when tracing is on, else unchanged."""
    if not tracing_enabled():
        return client
    from langsmith.wrappers import wrap_openai  # Only needed with tracing

    return wrap_openai(client)
