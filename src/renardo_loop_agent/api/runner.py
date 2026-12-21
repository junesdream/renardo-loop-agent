"""Runs of the agent graph for the API (docs/v2/api.md, sections 2 and 6).

Every run endpoint goes through here: take the session's run lock (409 `session_busy` if a run is
active), open the saved session with its stored settings, decide from its pending interrupt what
the request means, run the graph until it pauses, and turn the outcome into a RunOut.

Like the Streamlit app, a run that fails is not an HTTP error: the state is saved and the session
stays usable, so the answer is 200 with status `failed` (or `budget_exceeded`) and `last_error`.
Only a turn refused before the graph ran (rate limit) is an error: RateLimitExceededError goes to
the 429 handler. The result strings of session.py are translated in results.py.
"""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.messages import HumanMessage
from langgraph.errors import GraphRecursionError

from renardo_loop_agent.agent import session as agent
from renardo_loop_agent.api import session_settings
from renardo_loop_agent.api.errors import ApiError
from renardo_loop_agent.api.locks import session_locks
from renardo_loop_agent.api.schemas.agent import EventOut, RunOut
from renardo_loop_agent.api.schemas.sessions import ChatMessage, UsageOut
from renardo_loop_agent.core import rate_limit
from renardo_loop_agent.core.llm import provider_error_message
from renardo_loop_agent.core.rate_limit import RateLimitExceededError
from renardo_loop_agent.core.usage import BudgetExceededError
from renardo_loop_agent.memory.sessions import SessionInfo

logger = logging.getLogger(__name__)

FAILED = "failed"
BUDGET_EXCEEDED = "budget_exceeded"
RECURSION_ERROR = "too many steps without a result"  # Same text as the Streamlit app

# What to do about a pending interrupt that /messages cannot answer
PENDING_HINTS = {
    "confirm": "A proposal is waiting for your decision: use POST /sessions/{id}/decision.",
    "plan": "The arrangement plan is waiting for your answer: use POST /sessions/{id}/plan.",
    "section_failed": "A section failed and waits for a retry: use POST /sessions/{id}/sections/retry.",
}
ARRANGEMENT_HINT = "This is an arrangement session: it has no free chat. Answer through its plan and section endpoints."


def open_session(info: SessionInfo, user_id: str) -> agent.Session:
    """The saved session with the settings stored for it (rebuilt on every request)."""
    return session_settings.build_session(session_settings.effective_settings(info.settings), user_id, info.thread_id)


def usage_out(session: agent.Session) -> UsageOut | None:
    usage = agent.session_usage(session)
    return UsageOut(**usage) if usage is not None else None


def run(session: agent.Session, graph_input: Any) -> RunOut:
    """Run the graph until it pauses or ends and describe the result (the caller holds the lock)."""
    events: list[agent.Event] = []
    payload: dict[str, Any] | None = None
    error: str | None = None
    over_budget = False
    try:
        events, payload = agent.run_until_interrupt(session, graph_input)
    except RateLimitExceededError:
        raise  # Refused before the graph ran: nothing was sent, the state is as it was
    except GraphRecursionError:
        error = RECURSION_ERROR
    except BudgetExceededError as exc:  # Raised before the LLM call: nothing was sent
        error, over_budget = str(exc), True
    except Exception as exc:  # The API boundary of a run: log it, report it, keep the session usable
        logger.exception("Agent run failed for session %s", session.thread_id)
        error = provider_error_message(exc, session.model) or f"{type(exc).__name__}: {exc}"

    restored = agent.restore_session(session)  # History, arrangement progress, and the state to report
    if error is None:
        status, last_error, payload = restored.status, restored.last_error, restored.payload
    else:
        status = BUDGET_EXCEEDED if over_budget or agent.budget_exceeded(session) else FAILED
        last_error, payload = error, None
    return RunOut(
        session_id=session.thread_id,
        status=status,
        last_error=last_error,
        payload=payload,
        events=[EventOut(node=e.node, kind=e.kind, text=e.text) for e in events],
        infos=[e.text for e in events if e.kind == "info"],
        messages=[ChatMessage.model_validate(m) for m in restored.messages],
        arrangement=restored.arrangement,
        usage=usage_out(session),
    )


def _cut_off_turn(session: agent.Session, text: str) -> bool:
    """True if the last run of this session was cut off while handling exactly this text: the graph
    saved the user message, then failed (provider error, budget) before it reached its next stop,
    so its next node is still pending. The same text sent again is a retry of that turn."""
    try:
        snapshot = session.graph.get_state(session.config)
    except Exception:  # No readable checkpoint: treat it as a fresh thread
        logger.warning("Could not read the state of session %s", session.thread_id, exc_info=True)
        return False
    if not snapshot.next or snapshot.interrupts:
        return False
    messages = (snapshot.values or {}).get("messages", [])
    last_user = next((m for m in reversed(messages) if isinstance(m, HumanMessage)), None)
    return last_user is not None and str(last_user.content).strip() == text.strip()


def _message_input(session: agent.Session, restored: agent.RestoredSession, text: str) -> Any:
    """The graph input for a chat message, from what the session is waiting for.

    A retry of a cut-off turn returns None: the graph then continues from its checkpoint, so the
    message is in the history once (a new input would append the same text a second time)."""
    kind = restored.payload.get("type") if isinstance(restored.payload, dict) else None
    arrangement = restored.arrangement is not None
    if kind == "feedback":  # The agent asked for feedback ("done" ends a loop session)
        return agent.section_feedback(text) if arrangement else agent.feedback_resume(text)
    if kind is not None:
        raise ApiError(409, "action_pending", PENDING_HINTS.get(str(kind), "Another answer is pending."))
    if arrangement:
        raise ApiError(409, "wrong_mode", ARRANGEMENT_HINT)
    if _cut_off_turn(session, text):
        rate_limit.check_turn(session.user_id)  # A retry is a turn again; run_until_interrupt counts only inputs
        return None
    graph_input = agent.continue_input(session, text)  # The thread already has a conversation
    if graph_input is None:  # The first message of the session
        graph_input = agent.start_input(text, play_enabled=agent.tool_enabled(session, "play_code"))
    return graph_input


def send_message(info: SessionInfo, user_id: str, text: str) -> RunOut:
    """A chat message: a new prompt, feedback on the proposal, or "done"."""
    with session_locks.hold(info.thread_id):
        session = open_session(info, user_id)
        graph_input = _message_input(session, agent.restore_session(session), text)
        return run(session, graph_input)


def decide(info: SessionInfo, user_id: str, decision: str, comment: str | None) -> RunOut:
    """play / copy / keep / reject for the pending proposal."""
    with session_locks.hold(info.thread_id):
        session = open_session(info, user_id)
        restored = agent.restore_session(session)
        if not isinstance(restored.payload, dict) or restored.payload.get("type") != "confirm":
            raise ApiError(409, "no_decision_pending", "No proposal is waiting for a decision.")
        if decision == "play" and restored.arrangement is None:
            # In a loop session the preview does not resume the graph: it is a playback call
            raise ApiError(422, "use_playback_play", "In a loop session, preview with POST /playback/play, then keep or reject.")
        return run(session, agent.confirm_resume(decision, comment))
