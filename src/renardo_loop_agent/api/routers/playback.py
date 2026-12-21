"""Playback, track and usage endpoints (step 1.6a).

Playback is process-global (one Renardo runtime). The code that plays or is saved is always the
session's own current code, read from its last checkpoint; the client never sends code. That also
means these routes need no LLM key: they read the saved state, not the graph.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from fastapi import APIRouter, Query, Response

from renardo_loop_agent.agent import session as agent
from renardo_loop_agent.agent.tools import sanitize_track_name
from renardo_loop_agent.api import playback_ops, session_settings
from renardo_loop_agent.api.deps import CurrentUser, OwnedSession, owned_info
from renardo_loop_agent.api.errors import ApiError, ErrorResponse
from renardo_loop_agent.api.results import play_result_or_raise, save_result_or_raise
from renardo_loop_agent.api.schemas.agent import MessageOut
from renardo_loop_agent.api.schemas.playback import PlaybackStatusOut, PlayIn, TrackIn
from renardo_loop_agent.api.schemas.sessions import UsageOut
from renardo_loop_agent.api.session_views import loop_tempo_of, usage_of
from renardo_loop_agent.memory.sessions import SessionInfo
from renardo_loop_agent.music import tempo

router = APIRouter(tags=["playback"])

ERRORS = {code: {"model": ErrorResponse} for code in (403, 404, 409, 422, 503)}
NO_CODE = "This session has no code yet: ask the agent for a loop first."
WRONG_MODE = "This is an arrangement session: play its sections with POST /sessions/{id}/sections/{index}/play."


def tool_on(info: SessionInfo, name: str) -> bool:
    return name in session_settings.effective_settings(info.settings)["tools"]


def current_code(info: SessionInfo) -> tuple[str, dict[str, Any] | None]:
    """The session's code and its loop tempo from the last checkpoint; ApiError 409 without code."""
    values = agent.session_values(info.thread_id)
    if values.get("mode") == "arrange":
        raise ApiError(409, "wrong_mode", WRONG_MODE)
    code = str(values.get("code") or "")
    if not code:
        raise ApiError(409, "no_code", NO_CODE)
    return code, loop_tempo_of(values)


@router.post("/playback/play", response_model=MessageOut, responses=ERRORS)
def play(body: PlayIn, user_id: CurrentUser) -> MessageOut:
    """Play the session's current loop (with its tempo), as the Streamlit ▶ Play does."""
    info = owned_info(body.session_id, user_id)
    if not tool_on(info, "play_code"):
        raise ApiError(403, "play_disabled", "Playing is switched off for this session (tool play_code).")
    code, loop_tempo = current_code(info)
    return MessageOut(message=play_result_or_raise(agent.play_code(code, bpm=tempo.tempo_bpm(loop_tempo))))


@router.post("/playback/stop", response_model=MessageOut, responses={503: {"model": ErrorResponse}})
def stop(_user: CurrentUser) -> MessageOut:
    """Stop auto-play, a running recording and all players (for everybody: one runtime)."""
    return MessageOut(message=play_result_or_raise(playback_ops.stop_all()))


@router.get("/playback/status", response_model=PlaybackStatusOut)
def playback_status(_user: CurrentUser) -> PlaybackStatusOut:
    """What plays in this process: the runtime, the last played code, auto-play and the newest recording."""
    return playback_ops.status()


@router.post("/tracks", status_code=201, response_model=MessageOut, responses=ERRORS)
def save_track(body: TrackIn, user_id: CurrentUser) -> MessageOut:
    """Save the session's current loop (tempo line on top) to outputs/<name>.py; never overwrites."""
    info = owned_info(body.session_id, user_id)
    code, loop_tempo = current_code(info)
    gate = SimpleNamespace(enabled_tools=frozenset(session_settings.effective_settings(info.settings)["tools"]))
    return MessageOut(message=save_result_or_raise(agent.save_code(tempo.with_tempo(code, loop_tempo), body.name, session=gate)))


@router.get("/sessions/{session_id}/track", responses={404: {"model": ErrorResponse}, 409: {"model": ErrorResponse}})
def download_track(info: OwnedSession, name: str = Query(default="loop", min_length=1, max_length=100)) -> Response:
    """The session's current loop as a .py download (tempo line on top), like Streamlit's Download."""
    code, loop_tempo = current_code(info)
    filename = f"{sanitize_track_name(name)}.py"
    return Response(
        content=tempo.with_tempo(code, loop_tempo),
        media_type="text/x-python",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.get("/sessions/{session_id}/usage", response_model=UsageOut, responses={404: {"model": ErrorResponse}})
def get_usage(info: OwnedSession) -> UsageOut:
    """Tokens, estimated cost and budget of the session."""
    return usage_of(info, agent.session_values(info.thread_id))
