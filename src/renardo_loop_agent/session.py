"""Front-end independent session logic for the co-composer agent (used by the CLI and the UI).

No print() and no input() here: callers render Events and collect user answers themselves.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from renardo_loop_agent import llm
from renardo_loop_agent.graph import (
    DECISIONS,
    REPLY_TOOL_NAME,
    build_graph,
    initial_state,
)
from renardo_loop_agent.prompts import ExplanationLevel
from renardo_loop_agent.tools import TOOL_REGISTRY, runner_provider
from renardo_loop_agent.tools import is_code_error as _is_code_error
from renardo_loop_agent.tools import is_error as _is_error

RECURSION_LIMIT = 50  # Upper bound for search/agent loops in one turn
ARGS_CHARS = 120
RESULT_CHARS = 200
DONE_WORDS = {"done"}
ERROR_NODES = {"validate", "play", "remind"}

EventKind = Literal["tool_call", "tool_result", "reply", "error"]


@dataclass
class Event:
    """One displayable thing that happened in a graph step."""

    node: str
    kind: EventKind
    text: str


@dataclass
class Session:
    """A compiled graph plus the config (thread_id, recursion_limit) of one conversation."""

    graph: Any
    config: dict[str, Any]


def shorten(text: str, limit: int) -> str:
    """One line, at most `limit` characters."""
    flat = " ".join(str(text).split())
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


def format_events(node: str, update: dict[str, Any] | None) -> list[Event]:
    """Tool calls, tool results, the reply and errors from one graph step."""
    if not update:
        return []
    events: list[Event] = []
    for message in update.get("messages", []):
        if isinstance(message, AIMessage):
            for call in message.tool_calls:
                if call["name"] == REPLY_TOOL_NAME:
                    continue  # The reply itself is its own event
                args = json.dumps(call["args"], ensure_ascii=False)
                events.append(Event(node, "tool_call", f"{call['name']}({shorten(args, ARGS_CHARS)})"))
        elif isinstance(message, ToolMessage) and node == "tools":
            events.append(Event(node, "tool_result", shorten(str(message.content), RESULT_CHARS)))
    if node == "reply" and update.get("reply"):
        events.append(Event(node, "reply", str(update["reply"])))
    if update.get("last_error") and node in ERROR_NODES:
        events.append(Event(node, "error", shorten(update["last_error"], RESULT_CHARS)))
    return events


def create_session(
    play_enabled: bool = True,
    model: str | None = None,
    temperature: float = 0.7,
    enabled_tools: set[str] | None = None,
    explanation: ExplanationLevel = "short",
) -> Session:
    """Build a graph with its own in-memory checkpointer and a fresh thread_id.

    Raises llm.LLMConfigError when the API key is missing.
    """
    if not play_enabled:
        base = set(TOOL_REGISTRY) if enabled_tools is None else set(enabled_tools)
        enabled_tools = base - {"play_code"}
    chat_model = llm.get_chat_model(model=model, temperature=temperature)
    graph = build_graph(
        enabled_tools=enabled_tools,
        chat_model=chat_model,
        checkpointer=InMemorySaver(),
        explanation=explanation,
    )
    config = {"configurable": {"thread_id": str(uuid.uuid4())}, "recursion_limit": RECURSION_LIMIT}
    return Session(graph=graph, config=config)


def start_input(text: str, play_enabled: bool = True) -> dict[str, Any]:
    """Graph input for the first message of a session."""
    return initial_state(text, play_enabled=play_enabled)


def run_until_interrupt(
    session: Session,
    graph_input: Any,
    on_event: Callable[[Event], None] | None = None,
) -> tuple[list[Event], dict[str, Any] | None]:
    """Stream the graph until it pauses or ends.

    Returns all events and the interrupt payload (None when the graph has ended).
    `on_event` is called for each event as soon as it happens (for live output).
    """
    events: list[Event] = []
    for chunk in session.graph.stream(graph_input, session.config, stream_mode="updates"):
        for node, update in chunk.items():
            if node == "__interrupt__":
                return events, update[0].value
            for event in format_events(node, update):
                events.append(event)
                if on_event is not None:
                    on_event(event)
    return events, None


def confirm_value(decision: str, comment: str | None = None) -> dict[str, Any]:
    """Resume value for the confirm interrupt (play / copy / keep / reject with comment)."""
    if decision not in DECISIONS:
        raise ValueError(f"Invalid decision {decision!r}; expected one of {', '.join(DECISIONS)}")
    if decision == "reject":
        return {"decision": "reject", "comment": (comment or "").strip()}
    return {"decision": decision}


def feedback_value(text: str) -> dict[str, Any]:
    """Resume value for the feedback interrupt; 'done' ends the session."""
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("Feedback text must not be empty")
    if cleaned.lower() in DONE_WORDS:
        return {"done": True}
    return {"feedback": cleaned}


def confirm_resume(decision: str, comment: str | None = None) -> Command:
    """Command that resumes the confirm interrupt."""
    return Command(resume=confirm_value(decision, comment))


def feedback_resume(text: str) -> Command:
    """Command that resumes the feedback interrupt."""
    return Command(resume=feedback_value(text))


def final_state(session: Session) -> dict[str, Any]:
    """Status, last error, current code and next idea of the session."""
    values = session.graph.get_state(session.config).values
    return {
        "status": values.get("status", "unknown"),
        "last_error": values.get("last_error"),
        "code": values.get("code", ""),
        "next_idea": values.get("next_idea", ""),
    }


def play_code(code: str) -> str:
    """Play code directly (UI preview / play again).

    Returns 'OK: ...', 'ERROR [code]: ...' (code error) or 'ERROR: ...' (environment error).
    """
    return str(TOOL_REGISTRY["play_code"].invoke({"code": code}))


def is_error(result: str) -> bool:
    """True if a tool result (play_code, save_code, ...) is an error of either kind."""
    return _is_error(result)


def is_code_error(result: str) -> bool:
    """True if a play_code result is a code error the agent can fix (Renardo error, guard
    rejection); False for OK results and environment errors (SuperCollider not running,
    runtime not ready, timeout)."""
    return _is_code_error(result)


def runtime_running() -> bool:
    """True if a Renardo runtime already runs (never creates one)."""
    runner = runner_provider.peek()
    return runner is not None and bool(runner.is_running)


def stop_playback() -> str:
    """Silence all players but keep the Renardo runtime alive."""
    return str(TOOL_REGISTRY["stop_playback"].invoke({}))


def save_code(code: str, name: str) -> str:
    """Save code with the save_track tool (outputs/<name>.py); returns 'OK: ...' or 'ERROR: ...'."""
    return str(TOOL_REGISTRY["save_track"].invoke({"code": code, "name": name}))


def shutdown() -> None:
    """Stop the shared Renardo runner if it is running."""
    runner = runner_provider.peek()
    if runner is not None and runner.is_running:
        runner.stop()
