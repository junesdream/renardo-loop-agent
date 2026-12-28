"""Front-end independent session logic for the co-composer agent (used by the CLI and the UI).

No print() and no input() here: callers render Events and collect user answers themselves.
"""

from __future__ import annotations

import json
import logging
import random
import re
import sqlite3
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.types import Command

from renardo_loop_agent.agent import player_notes, prompts, variation
from renardo_loop_agent.agent import tools as tools_module
from renardo_loop_agent.agent.graph import (
    build_graph,
    initial_arrange_state,
    initial_state,
)
from renardo_loop_agent.agent.language import AUTO_LANGUAGE
from renardo_loop_agent.agent.nodes.arrangement import section_comments_of
from renardo_loop_agent.agent.nodes.hitl import loop_turn_update
from renardo_loop_agent.agent.nodes.planner import validate_plan
from renardo_loop_agent.agent.prompts import ExplanationLevel, Tone
from renardo_loop_agent.agent.state import (
    APP_NOTICE_NAME,
    ARRANGEMENT_DONE,
    AWAITING_PLAN,
    DECISIONS,
    KICK_RESTORED_NOTE,
    PLAN_ACTIONS,
    PLAYERS_RESTORED_NOTE,
    REPLY_TOOL_NAME,
    SECTION_FAILED,
    SUBMIT_OK_TEXT,
    SUBMIT_TOOL_NAME,
    is_arrange,
)
from renardo_loop_agent.agent.tools import (
    TOOL_REGISTRY,
    default_tool_names,
    runner_provider,
)
from renardo_loop_agent.agent.tools import is_code_error as _is_code_error
from renardo_loop_agent.agent.tools import is_error as _is_error
from renardo_loop_agent.core import llm, observability, rate_limit, settings
from renardo_loop_agent.core.usage import UsageTracker
from renardo_loop_agent.memory import context as memory_context
from renardo_loop_agent.memory import db as memory_db
from renardo_loop_agent.memory import sessions as session_index
from renardo_loop_agent.memory.db import DEFAULT_USER, check_user_id
from renardo_loop_agent.memory.sessions import SessionInfo
from renardo_loop_agent.memory.taste import TasteProfile
from renardo_loop_agent.music import playback
from renardo_loop_agent.music.arrangement import (
    DEFAULT_BLOCK_BARS,
    DEFAULT_FORM,
    ArrangementPlan,
    section_timing,
)
from renardo_loop_agent.music.tempo import plan_tempo, tempo_bpm, with_tempo
from renardo_loop_agent.security.code_guard import KickRule

RECURSION_LIMIT = 50  # Upper bound for search/agent loops in one turn
ARGS_CHARS = 120
RESULT_CHARS = 200
HELP_QUESTION_CHARS = 500  # Longer help questions are cut
SAVE_TRACK_OFF = "ERROR: saving is switched off (tool save_track) for this session."
SESSION_NOT_FOUND = "ERROR: session not found."
LOOP_NOT_KEPT = "ERROR: could not store the rating (the loop is not in your kept loops)."


class SessionAccessError(PermissionError):
    """The session belongs to another user."""
DONE_WORDS = {"done"}
ERROR_NODES = {"validate", "play", "remind", "plan_check", "plan_retry"}
TOOL_RESULT_NODES = {"tools", "plan_tools"}

# info: a status note for the user, e.g. "arrangement finished" (front ends may ignore it)
# notice: an info line the app adds to the chat, e.g. "No new variation found ..." (Step 59)
EventKind = Literal["tool_call", "tool_result", "reply", "error", "info", "notice"]

logger = logging.getLogger(__name__)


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
    db_path: Path | None = None  # Memory DB (None: RENARDO_MEMORY_DB or the default)
    usage: UsageTracker | None = None  # Tokens, cost and budget of this session
    enabled_tools: frozenset[str] | None = None  # None = all tools
    model: str = ""  # Resolved chat model (for the help guide and prices)
    temperature: float = settings.DEFAULT_TEMPERATURE
    max_tokens: int | None = None  # Cap per LLM answer (None: provider default)
    tone: str = prompts.DEFAULT_TONE  # For trace metadata
    explanation: str = "short"  # Explanation level, for trace metadata
    language: str = AUTO_LANGUAGE  # Step 74: the Language setting ("auto" = detected)
    user_id: str = DEFAULT_USER  # The logged-in user; also in config["configurable"]

    @property
    def thread_id(self) -> str:
        return str(self.config["configurable"]["thread_id"])


@dataclass
class RestoredSession:
    """What a front end needs to show a reopened session."""

    messages: list[dict[str, Any]] = field(default_factory=list)  # {"role", "text", "code"?}
    payload: dict[str, Any] | None = None  # Pending interrupt (code card, feedback or plan)
    status: str | None = None
    last_error: str | None = None
    arrangement: dict[str, Any] | None = None  # arrangement_progress(); None in loop mode


def shorten(text: str, limit: int) -> str:
    """One line, at most `limit` characters."""
    flat = " ".join(str(text).split())
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


def format_events(node: str, update: dict[str, Any] | None) -> list[Event]:
    """Tool calls, tool results, the reply and errors from one graph step."""
    if not update:
        return []
    events: list[Event] = []
    # The planner writes into its own channel (plan_messages), the loop agent into messages
    for message in [*(update.get("messages") or []), *(update.get("plan_messages") or [])]:
        if isinstance(message, AIMessage) and message.name == APP_NOTICE_NAME:
            events.append(Event(node, "notice", str(message.content)))
        elif isinstance(message, AIMessage):
            for call in message.tool_calls:
                if call["name"] == REPLY_TOOL_NAME:
                    continue  # The reply itself is its own event
                args = json.dumps(call["args"], ensure_ascii=False)
                events.append(Event(node, "tool_call", f"{call['name']}({shorten(args, ARGS_CHARS)})"))
        elif isinstance(message, ToolMessage) and node in TOOL_RESULT_NODES:
            events.append(Event(node, "tool_result", shorten(str(message.content), RESULT_CHARS)))
    if node == "reply" and update.get("reply"):
        events.append(Event(node, "reply", str(update["reply"])))
    if update.get("last_error") and node in ERROR_NODES:
        events.append(Event(node, "error", shorten(update["last_error"], RESULT_CHARS)))
    if node == "validate" and update.get("kick_restored"):
        events.append(Event(node, "info", KICK_RESTORED_NOTE))
    if node == "validate" and update.get("players_restored"):
        players = ", ".join(update["players_restored"])
        events.append(Event(node, "info", f"{PLAYERS_RESTORED_NOTE}: {players}"))
    if update.get("status") == ARRANGEMENT_DONE:
        events.append(Event(node, "info", "Arrangement finished: all sections are done."))
    return events


def create_session(
    play_enabled: bool = True,
    model: str | None = None,
    temperature: float = 0.7,
    enabled_tools: set[str] | None = None,
    explanation: ExplanationLevel = "short",
    thread_id: str | None = None,
    db_path: str | Path | None = None,
    max_tokens: int | None = None,
    tone: Tone = prompts.DEFAULT_TONE,
    budget_usd: float | None = None,
    user_id: str = DEFAULT_USER,
    language: str = AUTO_LANGUAGE,
) -> Session:
    """Build a graph on the persistent SQLite checkpointer.

    Without thread_id a new session (and its index entry) is created; with thread_id the
    existing conversation is reopened and keeps its saved token usage. max_tokens caps each LLM
    answer; budget_usd defaults to MAX_SESSION_COST_USD. user_id is the logged-in user: the
    session, its memory and its searches belong to them. language (Step 74): "auto" or a fixed
    reply language ("en", "de"). Raises llm.LLMConfigError when the API key is missing and
    SessionAccessError for another user's thread_id.
    """
    if not play_enabled:
        base = default_tool_names() if enabled_tools is None else set(enabled_tools)
        enabled_tools = base - {"play_code"}
    resolved_model = model or llm.default_chat_model()
    chat_model = llm.get_chat_model(model=model, temperature=temperature, max_tokens=max_tokens)
    user_id = check_user_id(user_id)
    if thread_id is not None:
        owner = session_index.get(thread_id, db_path=db_path)
        if owner is not None and owner.user_id != user_id:  # Never open another user's session
            raise SessionAccessError(f"Session {thread_id} belongs to another user.")
    saved_usage = session_values(thread_id, db_path).get("usage") if thread_id is not None else None
    tracker = UsageTracker(
        resolved_model,
        settings.max_session_cost_usd() if budget_usd is None else budget_usd,
        saved=saved_usage if isinstance(saved_usage, dict) else None,
    )
    graph = build_graph(
        enabled_tools=enabled_tools,
        chat_model=chat_model,
        checkpointer=memory_db.get_checkpointer(db_path),
        explanation=explanation,
        tone=tone,
        usage=tracker,
        user_id=user_id,
        language=language,
    )
    if thread_id is None:
        thread_id = str(uuid.uuid4())
        session_index.create(thread_id, db_path=db_path, user_id=user_id)
    # user_id in configurable: tools (search_sounds) read the user from the run config, never
    # from LLM arguments
    config = {"configurable": {"thread_id": thread_id, "user_id": user_id}, "recursion_limit": RECURSION_LIMIT}
    return Session(
        graph=graph,
        config=config,
        db_path=Path(db_path) if db_path is not None else None,
        usage=tracker,
        enabled_tools=frozenset(enabled_tools) if enabled_tools is not None else None,
        model=resolved_model,
        temperature=temperature,
        max_tokens=max_tokens,
        tone=tone,
        explanation=explanation,
        language=language,
        user_id=user_id,
    )


# ---------------------------------------------------------------- usage, help, rating


def session_usage(session: Any) -> dict[str, Any] | None:
    """Tokens and estimated cost of the session plus its budget; None without a tracker."""
    tracker = getattr(session, "usage", None)
    if not isinstance(tracker, UsageTracker):
        return None
    return {**tracker.snapshot(), "budget_usd": tracker.budget_usd, "exceeded": tracker.exceeded, "model": tracker.model}


def budget_exceeded(session: Any) -> bool:
    """True once the session's estimated cost reached its budget."""
    tracker = getattr(session, "usage", None)
    return isinstance(tracker, UsageTracker) and tracker.exceeded


def budget_message(session: Any) -> str:
    """The 'Cost limit reached ...' text of the session ('' without a tracker)."""
    tracker = getattr(session, "usage", None)
    return tracker.message() if isinstance(tracker, UsageTracker) else ""


def tool_enabled(session: Any, name: str) -> bool:
    """True if the tool switch `name` is on for this session (all tools without a list)."""
    tools = getattr(session, "enabled_tools", None)
    return tools is None or name in tools


def plugin_actions(session: Any) -> list[tuple[str, Any]]:
    """(name, PluginAction) of the plugins with a feedback-area button that are switched on for
    this session (e.g. mix_review's 🎚️ Mix, Step 48)."""
    return tools_module.plugin_actions(getattr(session, "enabled_tools", None))


def help_max_tokens(max_tokens: int | None) -> int:
    """Help answers are short: the session's max tokens, at most HELP_MAX_TOKENS."""
    return settings.HELP_MAX_TOKENS if max_tokens is None else min(max_tokens, settings.HELP_MAX_TOKENS)


def ask_help(session: Session, question: str) -> str:
    """Answer a question about using the app (HELP_PROMPT, no tools, short answer).

    Counts toward the session's tokens and budget. Raises ValueError for an empty question,
    BudgetExceededError when the budget is used up (no LLM call) and llm.LLMConfigError without
    an API key.
    """
    cleaned = " ".join(question.split())[:HELP_QUESTION_CHARS]
    if not cleaned:
        raise ValueError("The question must not be empty")
    if session.usage is not None:
        session.usage.check()
    model = llm.get_chat_model(
        model=session.model or None, temperature=session.temperature, max_tokens=help_max_tokens(session.max_tokens)
    )
    trace = observability.run_config(
        session.thread_id,
        "help",
        session.model,
        tone=session.tone,
        explanation=session.explanation,
        run_name="renardo-help",
        user_id=session.user_id,
    )
    response = model.invoke([SystemMessage(content=prompts.HELP_PROMPT), HumanMessage(content=cleaned)], config=trace)
    if session.usage is not None:
        session.usage.record(response)
    return str(response.content).strip()


def rate_loop(session: Any, code: str, stars: int) -> str:
    """Store 1-5 stars with a kept loop of this session; 'OK: ...' or 'ERROR: ...'."""
    thread_id = str(session.config["configurable"]["thread_id"])
    try:
        stored = memory_context.rate_kept_loop(thread_id, code, stars, user_id=getattr(session, "user_id", DEFAULT_USER))
    except ValueError as exc:
        return f"ERROR: {exc}"
    if not stored:
        return LOOP_NOT_KEPT
    return f"OK: rated {stars} star{'s' if stars != 1 else ''}."


def set_seed(seed: int | None) -> None:
    """Make the randomness reproducible (tests, evaluation): the variation picks and the sample
    of search_sounds hits ('3 of the top 6'). None = fresh randomness."""
    variation.set_seed(seed)
    tools_module.sound_rng = random.Random(seed)


def start_input(text: str, play_enabled: bool = True) -> dict[str, Any]:
    """Graph input for the first message of a session."""
    return initial_state(text, play_enabled=play_enabled)


def continue_input(session: Session, text: str) -> dict[str, Any] | None:
    """Graph input for a chat message in a loop session that already has a conversation but no
    pending feedback question (its graph ended: a failed turn, Done, or an error in the app).
    The message continues the same thread like a feedback turn: history, code, Keep state and
    modification policy stay (Step 45). None if the thread has no conversation yet (use
    start_input) or is an arrangement."""
    try:
        values = dict(session.graph.get_state(session.config).values or {})
    except Exception:  # No readable checkpoint: treat it as a fresh thread
        logger.warning("Could not read the state of session %s", session.thread_id, exc_info=True)
        return None
    if not values.get("messages") or is_arrange(values):
        return None
    return loop_turn_update(values, text)


def run_mode(session: Session, graph_input: Any) -> str:
    """'loop' or 'arrange': from a start input, else from the saved state ('loop' if unknown)."""
    if isinstance(graph_input, dict) and graph_input.get("mode"):
        return str(graph_input["mode"])
    try:
        return str((session.graph.get_state(session.config).values or {}).get("mode") or "loop")
    except (AttributeError, KeyError, TypeError, ValueError):  # Only trace metadata: never break a run
        return "loop"


def traced_config(session: Session, graph_input: Any) -> dict[str, Any]:
    """session.config (thread_id, recursion_limit) plus LangSmith run name, tags and metadata."""
    trace = observability.run_config(
        session.thread_id,
        run_mode(session, graph_input),
        session.model or llm.default_chat_model(),
        tone=session.tone,
        explanation=session.explanation,
        user_id=session.user_id,
    )
    return observability.merge_config(session.config, trace)


def is_user_turn(session: Session, graph_input: Any) -> bool:
    """True if `graph_input` is a user turn for the rate limit (Step 47): a new prompt (start or
    continue input), chat / section feedback, a Reject (with or without comment), a plan
    approve / edit / reject, a section retry, and in arrangement mode Keep / Copy (they start the
    next section). Play, loop-mode Keep / Copy and Done start no LLM call and are not counted."""
    if not isinstance(graph_input, Command):
        return graph_input is not None
    resume = graph_input.resume
    if not isinstance(resume, dict):
        return True
    if resume.get("done"):
        return False
    decision = resume.get("decision")
    if decision is None:
        return True  # feedback, plan action, section retry
    if decision == "reject":
        return True
    if decision in ("keep", "copy"):
        return run_mode(session, graph_input) == "arrange"
    return False  # play


def run_until_interrupt(
    session: Session,
    graph_input: Any,
    on_event: Callable[[Event], None] | None = None,
) -> tuple[list[Event], dict[str, Any] | None]:
    """Stream the graph until it pauses or ends.

    A user turn is checked against the per-user rate limit first (core/rate_limit.py): over the
    limit, RateLimitExceededError is raised before the graph runs, so nothing reaches the LLM
    and the session state stays as it was.

    Returns all events and the interrupt payload (None when the graph has ended).
    `on_event` is called for each event as soon as it happens (for live output).

    The stream is always consumed until it ends by itself (it ends right after an interrupt).
    No break or return inside the loop: closing the generator early raises GeneratorExit inside
    the traced run, and LangSmith then marks the run as failed. The first interrupt payload is
    kept; chunks after it (none in practice) are read but ignored, as before.
    """
    if is_user_turn(session, graph_input):
        rate_limit.check_turn(getattr(session, "user_id", DEFAULT_USER))
    events: list[Event] = []
    payload: dict[str, Any] | None = None
    interrupted = False
    config = traced_config(session, graph_input)
    try:
        for chunk in session.graph.stream(graph_input, config, stream_mode="updates"):
            if interrupted:
                continue  # Drain to the natural end, never close the stream early
            for node, update in chunk.items():
                if node == "__interrupt__":
                    payload, interrupted = update[0].value, True
                    break  # Leaves only this chunk's dict loop, not the stream
                for event in format_events(node, update):
                    events.append(event)
                    if on_event is not None:
                        on_event(event)
        return events, payload
    finally:
        _remember(session, graph_input)


def _first_user_text(graph_input: Any) -> str | None:
    """The user's prompt if graph_input starts a turn (initial_state or initial_arrange_state),
    else None."""
    if not isinstance(graph_input, dict):
        return None
    for message in [*(graph_input.get("messages") or []), *(graph_input.get("plan_messages") or [])]:
        if isinstance(message, HumanMessage):
            return str(message.content)
    return None


def _remember(session: Session, graph_input: Any) -> None:
    """Update the session index: last used now, title from the first prompt.

    The index is only a list for the UI: a DB problem is logged, never raised.
    """
    try:
        session_index.touch(
            session.thread_id, title=_first_user_text(graph_input), db_path=session.db_path, user_id=session.user_id
        )
    except sqlite3.Error:
        logger.warning("Could not update the session index for %s", session.thread_id, exc_info=True)


def taste_profile(user_id: str = DEFAULT_USER) -> TasteProfile:
    """What the user likes, counted from their kept loops; empty if nothing is kept or readable."""
    return memory_context.load_taste(user_id=user_id)


def clear_memory(user_id: str = DEFAULT_USER) -> str:
    """Delete the kept loops, recent proposals, openings and user_loops entries of `user_id`;
    sessions and other users' memory stay.

    Returns 'OK: ...' or 'ERROR: ...' for the UI.
    """
    try:
        kept, proposals = memory_context.clear_memory(user_id=user_id)
    except Exception as exc:  # UI action: report instead of crashing the page
        logger.exception("Clearing the long-term memory failed")
        return f"ERROR: could not clear memory: {exc}"
    return f"OK: memory cleared ({kept} kept loops, {proposals} recent proposals)."


def list_sessions(
    limit: int = session_index.DEFAULT_LIMIT, user_id: str = DEFAULT_USER, favorites_first: bool = False
) -> list[SessionInfo]:
    """Saved sessions of `user_id`, most recently used first (favorites first with the flag)."""
    return session_index.list_sessions(limit=limit, user_id=user_id, favorites_first=favorites_first)


LABEL_TITLE_CHARS = 40


def session_values(thread_id: str, db_path: Path | None = None) -> dict[str, Any]:
    """The saved graph state of a session, read from its last checkpoint (no graph, no LLM);
    {} if there is none or it cannot be read."""
    try:
        saved = memory_db.get_checkpointer(db_path).get_tuple(
            {"configurable": {"thread_id": thread_id, "checkpoint_ns": ""}}
        )
    except Exception:  # A list entry must never break the page
        logger.warning("Could not read the checkpoint of session %s", thread_id, exc_info=True)
        return {}
    if saved is None:
        return {}
    return dict(saved.checkpoint.get("channel_values") or {})


def _day(iso: str) -> str:
    """'2026-11-17T09:30:00+00:00' -> '17.11.' in local time; '' if unparsable."""
    try:
        return datetime.fromisoformat(iso).astimezone().strftime("%d.%m.")
    except ValueError:
        return ""


def arrangement_stage(values: dict[str, Any]) -> str:
    """'plan', 'section 3/6', 'section 3/6 failed' or 'done' for a saved arrangement state."""
    status = values.get("status")
    if status == ARRANGEMENT_DONE:
        return "done"
    sections = (values.get("plan") or {}).get("sections") or []
    if not sections or status == AWAITING_PLAN:
        return "plan"
    number = min(int(values.get("section_index", 0)) + 1, len(sections))
    stage = f"section {number}/{len(sections)}"
    return f"{stage} failed" if status == SECTION_FAILED else stage


# Characters Streamlit renders as Markdown in a button label (bold, italics, code, links,
# colored text [..], strikethrough, LaTeX, HTML): escaped, so a title shows as plain text
_LABEL_MARKDOWN_RE = re.compile(r"([\\`*_\[\]~$<>#|])")


def escape_label(text: str) -> str:
    """`text` with Markdown characters escaped for a button label."""
    return _LABEL_MARKDOWN_RE.sub(r"\\\1", text)


def session_label(info: SessionInfo, values: dict[str, Any] | None = None) -> str:
    """List label with mode and state, e.g. '🎼 hypnotic · 3 min · section 3/6 · 17.11.' or
    '🔁 Make a raw techno kick · 18.11.'. A custom title (rename) replaces the first prompt of a
    loop session and the style / length of an arrangement; the icon, the arrangement stage and
    the date stay. Titles are Markdown-escaped. `values` default to the saved state."""
    if values is None:
        values = session_values(info.thread_id)
    day = _day(info.updated_at)
    custom = escape_label(info.custom_title) if info.custom_title else None
    if values.get("mode") == "arrange":
        source = values.get("plan") or values.get("arrange_request") or {}
        if custom:
            parts = [f"🎼 {custom}"]
        else:
            parts = [f"🎼 {source.get('style') or 'arrangement'}"]
            if source.get("minutes"):
                parts.append(f"{float(source['minutes']):g} min")
        parts.append(arrangement_stage(values))
    elif custom:
        parts = [f"🔁 {custom}"]
    else:
        title = escape_label(shorten(info.title, LABEL_TITLE_CHARS)) if info.title else "New session"
        parts = [f"🔁 {title}"]
    if day:
        parts.append(day)
    return " · ".join(parts)


def rename_session(thread_id: str, title: str | None, user_id: str = DEFAULT_USER) -> str:
    """Give a saved session of `user_id` a custom title (stripped, at most 80 characters); an
    empty title resets it to the default label. Thread, history and list order stay. Another
    user's session is not renamed (SESSION_NOT_FOUND).

    Returns 'OK: ...' or 'ERROR: ...' for the UI.
    """
    try:
        renamed = session_index.rename(thread_id, title, user_id=user_id)
    except sqlite3.Error as exc:
        logger.exception("Renaming session %s failed", thread_id)
        return f"ERROR: could not rename session: {exc}"
    if not renamed:
        return SESSION_NOT_FOUND
    return "OK: session renamed." if session_index.clean_custom_title(title) else "OK: session name reset."


def set_favorite(thread_id: str, favorite: bool, user_id: str = DEFAULT_USER) -> str:
    """Mark or unmark a saved session of `user_id` as favorite; the list order within a group and
    updated_at stay. Another user's session is not changed (SESSION_NOT_FOUND).

    Returns 'OK: ...' or 'ERROR: ...' for the UI.
    """
    try:
        changed = session_index.set_favorite(thread_id, favorite, user_id=user_id)
    except sqlite3.Error as exc:
        logger.exception("Marking session %s as favorite failed", thread_id)
        return f"ERROR: could not change the favorite flag: {exc}"
    if not changed:
        return SESSION_NOT_FOUND
    return "OK: session marked as favorite." if favorite else "OK: favorite removed."


def delete_session(thread_id: str, user_id: str = DEFAULT_USER) -> str:
    """Delete a saved session of `user_id` (checkpoints + index entry); kept loops and taste stay.
    Another user's session is not deleted (SESSION_NOT_FOUND).

    Returns 'OK: ...' or 'ERROR: ...' for the UI.
    """
    try:
        deleted = session_index.delete_session(thread_id, user_id=user_id)
    except sqlite3.Error as exc:
        logger.exception("Deleting session %s failed", thread_id)
        return f"ERROR: could not delete session: {exc}"
    return "OK: session deleted." if deleted else SESSION_NOT_FOUND


# HumanMessages the graph adds itself; they are not part of the visible chat
_PLAY_ERROR_START = prompts.PLAY_ERROR_TEMPLATE.split("{error}")[0]


def _is_internal(message: HumanMessage) -> bool:
    text = str(message.content)
    return text == prompts.REMINDER or text.startswith(_PLAY_ERROR_START)


def _proposal_text(args: dict[str, Any]) -> str:
    """Same text the UI writes for a decided proposal: the explanation, the per-player bullets
    (Step 54; only notes built by validate, so older checkpoints show the explanation alone)."""
    text = player_notes.proposal_markdown(str(args.get("explanation") or ""), args.get("player_notes"))
    if args.get("next_idea"):
        text += f"\n\n*Next idea: {args['next_idea']}*"
    return text.strip()


def history_from_messages(
    messages: Sequence[AnyMessage], pending_confirm: bool = False
) -> list[dict[str, Any]]:
    """Rebuild the chat history from the stored graph messages.

    Shows user prompts and feedback, Reject comments, reply_only answers and every proposal
    that passed validation (with its code). Tool calls, tool results, failed submissions and
    internal retry messages are left out. With pending_confirm the newest proposal is left out,
    because the code card shows it.
    """
    passed = {
        m.tool_call_id for m in messages if isinstance(m, ToolMessage) and str(m.content).startswith(SUBMIT_OK_TEXT)
    }
    history: list[dict[str, Any]] = []
    proposals: list[int] = []  # Indexes of proposals in history
    for message in messages:
        if isinstance(message, HumanMessage):
            if _is_internal(message):
                continue
            text = str(message.content)
            shown = {prompts.REJECT_WITHOUT_COMMENT: "Reject", prompts.SECTION_RETRY_WITHOUT_COMMENT: "Retry"}
            history.append({"role": "user", "text": shown.get(text, text)})
        elif isinstance(message, AIMessage) and message.name == APP_NOTICE_NAME:
            history.append({"role": "assistant", "text": str(message.content), "info": True})  # Step 59
        elif isinstance(message, AIMessage):
            for call in message.tool_calls:
                if call["name"] == SUBMIT_TOOL_NAME and call["id"] in passed:
                    proposals.append(len(history))
                    # Step 58: the code with the tempo it had (stored by validate; none before Step 58)
                    code = with_tempo(str(call["args"].get("code", "")), call["args"].get("tempo"))
                    entry = {"role": "assistant", "text": _proposal_text(call["args"]), "code": code}
                    note = "\n".join(player_notes.status_lines(call["args"]))
                    if note:  # Steps 55-56: the 🔒 / 🔧 lines, one per text line, shown small
                        entry["note"] = note
                    history.append(entry)
                elif call["name"] == REPLY_TOOL_NAME:
                    history.append({"role": "assistant", "text": str(call["args"].get("message", "")).strip()})
    if pending_confirm and proposals:
        del history[proposals[-1]]
    return history


def _arrangement_history(values: dict[str, Any]) -> list[dict[str, Any]]:
    """The arrangement request and, once approved, the plan explanation (arrangement mode only)."""
    history: list[dict[str, Any]] = []
    for message in values.get("plan_messages") or []:
        if isinstance(message, HumanMessage):
            history.append({"role": "user", "text": str(message.content)})
            break
    # The loop agent only gets messages once the plan is approved and section 1 is being built
    if values.get("plan") and values.get("plan_explanation") and values.get("messages"):
        history.append({"role": "assistant", "text": str(values["plan_explanation"])})
    return history


def restore_session(session: Session) -> RestoredSession:
    """Chat history, pending interrupt, status and arrangement progress of a (re)opened session
    from its checkpoint (also in the middle of an arrangement, e.g. after a page reload)."""
    snapshot = session.graph.get_state(session.config)
    payload = snapshot.interrupts[0].value if snapshot.interrupts else None
    values = snapshot.values or {}
    pending_confirm = isinstance(payload, dict) and payload.get("type") == "confirm"
    messages = history_from_messages(values.get("messages", []), pending_confirm=pending_confirm)
    arrangement = arrangement_progress(values)
    if arrangement is not None:
        messages = _arrangement_history(values) + messages
    if isinstance(payload, dict) and payload.get("type") == SECTION_FAILED:
        # A failed section waits for retry: same status and error as when it failed
        return RestoredSession(
            messages=messages,
            payload=payload,
            status=SECTION_FAILED,
            last_error=values.get("last_error") or payload.get("error"),
            arrangement=arrangement,
        )
    if isinstance(payload, dict):
        return RestoredSession(
            messages=messages,
            payload=payload,
            status=f"awaiting_{payload.get('type')}",
            arrangement=arrangement,
        )
    return RestoredSession(
        messages=messages,
        payload=None,
        status=values.get("status"),
        last_error=values.get("last_error"),
        arrangement=arrangement,
    )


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


# ---------------------------------------------------------------- arrangements


def start_arrangement(
    session: Session,
    style: str,
    minutes: float,
    bpm: int | None = None,
    message: str = "",
    play_enabled: bool = True,
    on_event: Callable[[Event], None] | None = None,
    block_bars: int = DEFAULT_BLOCK_BARS,
    form: str = DEFAULT_FORM,
) -> tuple[list[Event], dict[str, Any] | None]:
    """Start an arrangement in the session: the planner runs until the plan interrupt.

    Raises pydantic.ValidationError for an unknown style or minutes / bpm out of range.
    """
    graph_input = arrange_input(
        style, minutes, bpm=bpm, message=message, play_enabled=play_enabled, block_bars=block_bars, form=form
    )
    return run_until_interrupt(session, graph_input, on_event=on_event)


def arrange_input(
    style: str,
    minutes: float,
    bpm: int | None = None,
    message: str = "",
    play_enabled: bool = True,
    block_bars: int = DEFAULT_BLOCK_BARS,
    form: str = DEFAULT_FORM,
) -> dict[str, Any]:
    """Graph input that starts an arrangement (like start_input for a loop). block_bars (Step 73):
    the planner keeps every section a multiple of it (8, 16 or 32); form (Step 76): the template
    form the planner starts from.

    Raises pydantic.ValidationError for an unknown style, minutes / bpm out of range or another
    block size.
    """
    return initial_arrange_state(
        style,
        minutes,
        bpm=bpm,
        user_message=message,
        play_enabled=play_enabled,
        block_bars=block_bars,
        form=form,
    )


def arrangement_values(session: Session) -> dict[str, Any]:
    """The graph state values of the session (for arrangement_progress and the export)."""
    return dict(session.graph.get_state(session.config).values or {})


def check_plan_edit(plan: dict[str, Any]) -> list[str]:
    """Problems of a plan edited by the user (field rules and check_plan); [] when valid.
    The graph checks the edit again, this is for showing errors before sending it."""
    return validate_plan(plan)[1]


def section_feedback(text: str) -> Command:
    """Command that answers the feedback interrupt in an arrangement: any text (also 'done') is a
    comment for the current section; ending is the front end's job."""
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("Feedback text must not be empty")
    return Command(resume={"feedback": cleaned})


def plan_value(action: str, plan: dict[str, Any] | None = None, comment: str | None = None) -> dict[str, Any]:
    """Resume value for the plan interrupt (approve / edit with a plan / reject with comment)."""
    if action not in PLAN_ACTIONS:
        raise ValueError(f"Invalid plan action {action!r}; expected one of {', '.join(PLAN_ACTIONS)}")
    if action == "edit":
        if not isinstance(plan, dict):
            raise ValueError("An edit needs the edited plan as a dict")
        return {"action": "edit", "plan": plan}
    if action == "reject":
        return {"action": "reject", "comment": (comment or "").strip()}
    return {"action": "approve"}


def plan_approve() -> Command:
    """Command that approves the plan; the first section is built next."""
    return Command(resume=plan_value("approve"))


def plan_edit(plan: dict[str, Any]) -> Command:
    """Command with the user's edited plan; it is checked without an LLM call."""
    return Command(resume=plan_value("edit", plan=plan))


def plan_reject(comment: str = "") -> Command:
    """Command that rejects the plan; the comment goes to the planner."""
    return Command(resume=plan_value("reject", comment=comment))


def section_retry_value(comment: str | None = None) -> dict[str, Any]:
    """Resume value for the section_failed interrupt: retry the section."""
    return {"action": "retry", "comment": (comment or "").strip()}


def retry_section(comment: str | None = None) -> Command:
    """Command that generates the failed section again with a fresh attempt budget; the
    comment is treated like a reject comment (collected for the section). Run it with
    run_until_interrupt like the other resume commands."""
    return Command(resume=section_retry_value(comment))


def arrangement_progress(state: dict[str, Any] | None) -> dict[str, Any] | None:
    """Plan, timing and section progress of an arrangement; None in loop mode.

    `state` are the graph state values. While the planner works there is no plan yet: plan is
    None, timing empty and current None. After the last section, current is None and done True.
    """
    if not state or state.get("mode", "loop") != "arrange":
        return None
    progress: dict[str, Any] = {
        "mode": "arrange",
        "status": state.get("status"),
        "plan": state.get("plan"),
        "explanation": state.get("plan_explanation", ""),
        "timing": [],
        "current": None,
        "section_codes": list(state.get("section_codes") or []),
        "section_stops": list(state.get("section_stops") or []),
        "section_comments": section_comments_of(state),  # type: ignore[arg-type]
        "done": state.get("status") == ARRANGEMENT_DONE,
    }
    if not state.get("plan"):
        return progress
    plan = ArrangementPlan.model_validate(state["plan"])
    timing = section_timing(plan)
    progress["timing"] = [t.model_dump() for t in timing]
    index = state.get("section_index", 0)
    if 0 <= index < len(plan.sections):
        section, slot = plan.sections[index], timing[index]
        progress["current"] = {
            "index": index,
            "number": index + 1,
            "total": len(plan.sections),
            "name": section.name,
            "bars": section.bars,
            "start_bar": slot.start_bar,
            "end_bar": slot.end_bar,
            "start_s": slot.start_s,
            "end_s": slot.start_s + slot.duration_s,
            "layers": list(section.layers),
            "kick_rule": section.kick_rule,
            "notes": section.notes,
        }
    else:
        progress["done"] = True
    return progress


def last_played_code() -> str:
    """The code played last with play_code / play_section; '' after stop_playback."""
    return playback.last_played_code()


def play_section(session: Session, index: int) -> str:
    """Play an accepted section with its kick_rule; first stop the players of the code that is
    playing now and that the section does not set (e.g. when jumping from section 1 to 3).

    Returns 'OK: ...' or 'ERROR: ...' like play_code.
    """
    values = session.graph.get_state(session.config).values or {}
    codes = values.get("section_codes") or []
    sections = (values.get("plan") or {}).get("sections") or []
    if not 0 <= index < len(codes) or index >= len(sections):
        return f"ERROR: section {index + 1} has no accepted code yet."
    code = codes[index]
    kick_rule: KickRule = sections[index].get("kick_rule", "four_on_floor")
    # Step 58: the plan's tempo first, so Renardo plays what the section timing assumes
    return playback.play(code, kick_rule, stop_previous=True, bpm=tempo_bpm(plan_tempo(values)))


def final_state(session: Session) -> dict[str, Any]:
    """Status, last error, current code and next idea of the session."""
    values = session.graph.get_state(session.config).values
    return {
        "status": values.get("status", "unknown"),
        "last_error": values.get("last_error"),
        "code": values.get("code", ""),
        "next_idea": values.get("next_idea", ""),
    }


def loop_tempo(session: Session) -> dict[str, Any] | None:
    """The loop tempo of a loop-mode session (state["loop_bpm"], Step 58); None in arrangement
    mode or for sessions from before Step 58. final_state() leaves it out on purpose (it is the
    status summary); the app's ▶ Play and Play again need it to send the tempo."""
    value = (session.graph.get_state(session.config).values or {}).get("loop_bpm")
    return value if isinstance(value, dict) else None


def play_code(code: str, kick_rule: KickRule = "four_on_floor", bpm: int | None = None) -> str:
    """Play code directly (UI preview / play again); kick_rule of the section in arrangement mode;
    bpm: the loop tempo, sent before the code (Step 58).

    Returns 'OK: ...', 'ERROR [code]: ...' (code error) or 'ERROR: ...' (environment error).
    """
    return playback.play(code, kick_rule, bpm=bpm)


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
    return playback.stop()


def save_code(code: str, name: str, session: Any = None) -> str:
    """Save code with the save_track tool (outputs/<name>.py); returns 'OK: ...' or 'ERROR: ...'.
    With a session whose save_track switch is off, nothing is saved."""
    if session is not None and not tool_enabled(session, "save_track"):
        return SAVE_TRACK_OFF
    return str(TOOL_REGISTRY["save_track"].invoke({"code": code, "name": name}))


def shutdown() -> None:
    """Stop the shared Renardo runner if it is running."""
    playback.shutdown()
