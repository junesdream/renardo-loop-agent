"""Turn sessions into the response schemas (kept out of the router so it stays thin)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from renardo_loop_agent.agent import session as agent
from renardo_loop_agent.api.schemas.sessions import (
    ChatMessage,
    PluginActionOut,
    SessionDetail,
    SessionSettings,
    SessionSummary,
    UsageOut,
)
from renardo_loop_agent.api.session_settings import effective_settings
from renardo_loop_agent.core import settings as core_settings
from renardo_loop_agent.core.usage import UsageTracker
from renardo_loop_agent.memory.sessions import SessionInfo


def mode_of(values: dict[str, Any]) -> str | None:
    """'arrange' or 'loop' from the saved graph state; None while nothing has run."""
    if values.get("mode") == "arrange":
        return "arrange"
    return "loop" if values else None


def summary_of(info: SessionInfo, values: dict[str, Any]) -> SessionSummary:
    """The list entry; `values` is the saved graph state (agent.session_values)."""
    mode = mode_of(values)
    return SessionSummary(
        id=info.thread_id,
        title=info.title,
        custom_title=info.custom_title,
        favorite=info.favorite,
        mode=mode,
        stage=agent.arrangement_stage(values) if mode == "arrange" else None,
        created_at=info.created_at,
        updated_at=info.updated_at,
    )


def detail_of(info: SessionInfo, session: agent.Session) -> SessionDetail:
    """History, pending interrupt, status, settings and usage of an open agent session."""
    restored = agent.restore_session(session)
    summary = summary_of(info, agent.arrangement_values(session))
    usage = agent.session_usage(session)
    return SessionDetail(
        **summary.model_dump(),
        settings=SessionSettings(**effective_settings(info.settings)),
        messages=[ChatMessage.model_validate(message) for message in restored.messages],
        payload=restored.payload,
        status=restored.status,
        last_error=restored.last_error,
        arrangement=restored.arrangement,
        plugin_actions=[
            PluginActionOut(name=name, label=action.label, message=action.message, help=action.help)
            for name, action in agent.plugin_actions(session)
        ],
        usage=UsageOut(**usage) if usage is not None else None,
    )


def loop_tempo_of(values: dict[str, Any]) -> dict[str, Any] | None:
    """The loop tempo of a saved loop session (state["loop_bpm"]); None in arrangement mode."""
    value = values.get("loop_bpm")
    return value if isinstance(value, dict) else None


def usage_of(info: SessionInfo, values: dict[str, Any]) -> UsageOut:
    """Tokens, cost and budget of a session from its last checkpoint, without building the graph
    (so it needs no API key). The same numbers create_session restores."""
    saved = values.get("usage")
    tracker = UsageTracker(
        effective_settings(info.settings)["model"],
        core_settings.max_session_cost_usd(),
        saved=saved if isinstance(saved, dict) else None,
    )
    usage = agent.session_usage(SimpleNamespace(usage=tracker))
    assert usage is not None
    return UsageOut(**usage)
