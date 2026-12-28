"""Arrangement actions for the API (step 1.6b): the runs (start, plan answer, retry) and the
reads from the saved state (section play, auto-play, export).

Runs take the per-session lock and go through runner.run, like messages and decisions. Everything
else reads the last checkpoint with session_values (no graph, so no LLM key is needed) and never
takes code from the client: what plays or is exported is what the session accepted.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from pydantic import ValidationError

from renardo_loop_agent.agent import session as agent
from renardo_loop_agent.agent.state import SECTION_FAILED
from renardo_loop_agent.api import runner, session_settings
from renardo_loop_agent.api.errors import ApiError
from renardo_loop_agent.api.locks import session_locks
from renardo_loop_agent.api.schemas.agent import RunOut
from renardo_loop_agent.api.schemas.arrangement import ArrangementStartIn, PlanActionIn
from renardo_loop_agent.memory.sessions import SessionInfo
from renardo_loop_agent.music import autoplay

NOT_EMPTY = "Arrangements start in a new, empty session: create a session for it."
NO_PLAN_PENDING = "No plan is waiting for an answer."
NO_FAILED_SECTION = "No failed section is waiting for a retry."
NOT_READY = "Section {number} has no accepted code yet: keep its proposal first."
NO_ARRANGEMENT = "This session has no arrangement plan yet."
BUSY = "Auto-play or a recording is running. Stop it first (POST /playback/stop)."


def _pending_type(session: agent.Session) -> str | None:
    payload = agent.restore_session(session).payload
    return str(payload.get("type")) if isinstance(payload, dict) else None


def start(info: SessionInfo, user_id: str, body: ArrangementStartIn) -> RunOut:
    """Start the planner in an empty session (409 `session_not_empty` otherwise)."""
    play_enabled = "play_code" in session_settings.effective_settings(info.settings)["tools"]
    try:
        graph_input = agent.arrange_input(
            body.style,
            body.minutes,
            bpm=body.bpm,
            message=body.message,
            play_enabled=play_enabled,
            block_bars=body.block_bars,
            form=body.form,
        )
    except ValidationError as exc:  # The schema checks the same ranges: a guard against drift
        first = exc.errors()[0]
        raise ApiError(422, "validation_error", str(first["msg"]), {"fields": [{"loc": list(first["loc"])}]}) from exc
    with session_locks.hold(info.thread_id):
        values = agent.session_values(info.thread_id)
        if values.get("mode") or values.get("messages") or values.get("plan"):
            raise ApiError(409, "session_not_empty", NOT_EMPTY)
        return runner.run(runner.open_session(info, user_id), graph_input)


def answer_plan(info: SessionInfo, user_id: str, body: PlanActionIn) -> RunOut:
    """Approve, edit or reject the pending plan. An edit is checked first, with no LLM call: the
    problems come back as 422 `invalid_plan` and nothing is sent to the graph."""
    with session_locks.hold(info.thread_id):
        session = runner.open_session(info, user_id)
        if _pending_type(session) != "plan":
            raise ApiError(409, "no_plan_pending", NO_PLAN_PENDING)
        if body.action == "approve":
            return runner.run(session, agent.plan_approve())
        if body.action == "reject":
            return runner.run(session, agent.plan_reject(body.comment or ""))
        assert body.plan is not None  # PlanActionIn guarantees it for an edit
        errors = agent.check_plan_edit(body.plan)
        if errors:
            raise ApiError(422, "invalid_plan", errors[0], {"errors": errors})
        return runner.run(session, agent.plan_edit(body.plan))


def retry_section(info: SessionInfo, user_id: str, comment: str | None) -> RunOut:
    """Generate the failed section again (a fresh attempt budget); the comment goes to the agent."""
    with session_locks.hold(info.thread_id):
        session = runner.open_session(info, user_id)
        if _pending_type(session) != SECTION_FAILED:
            raise ApiError(409, "no_failed_section", NO_FAILED_SECTION)
        return runner.run(session, agent.retry_section(comment or None))


# ---------------------------------------------------------------- reads from the saved state


def saved_state(info: SessionInfo) -> dict[str, Any]:
    """The last checkpoint of the session."""
    return agent.session_values(info.thread_id)


def play_section(info: SessionInfo, index: int) -> str:
    """Play an accepted section (its own code, kick rule and the plan's tempo); 409
    `section_not_ready` for a section that was not accepted yet. Returns the result string."""
    values = saved_state(info)
    codes = values.get("section_codes") or []
    if not 0 <= index < len(codes) or not codes[index]:
        raise ApiError(409, "section_not_ready", NOT_READY.format(number=index + 1))
    # agent.play_section only reads the state: hand it the saved one instead of building a graph
    state = SimpleNamespace(values=values)
    saved = SimpleNamespace(graph=SimpleNamespace(get_state=lambda config: state), config={})
    return agent.play_section(saved, index)  # type: ignore[arg-type]


def start_autoplay(info: SessionInfo) -> tuple[str | None, list[str]]:
    """Start auto-play of the finished sections: (error text or None, notes about skipped sections)."""
    values = saved_state(info)
    return autoplay.player.start(autoplay.build_cues(values)), autoplay.skipped_sections(values)
