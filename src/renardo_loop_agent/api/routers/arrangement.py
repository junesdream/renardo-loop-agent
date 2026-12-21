"""Arrangement endpoints (step 1.6b): start, plan, plan check, retry, section play, auto-play, export.

Mode rules Streamlit keeps in its UI hold here too: an arrangement starts only in an empty
session, a plan is answered only while it is pending, a retry needs a failed section, only
accepted sections play, auto-play needs a finished section and an idle runtime. Stop auto-play
with POST /playback/stop (it is process-wide, like the runtime).
"""

from __future__ import annotations

import json
from typing import Literal

from fastapi import APIRouter, Query, Response

from renardo_loop_agent.agent import session as agent
from renardo_loop_agent.api import arrangement_ops as ops
from renardo_loop_agent.api import playback_ops
from renardo_loop_agent.api.deps import CurrentUser, OwnedSession
from renardo_loop_agent.api.errors import ApiError, ErrorResponse
from renardo_loop_agent.api.results import play_result_or_raise
from renardo_loop_agent.api.schemas.agent import MessageOut, RunOut
from renardo_loop_agent.api.schemas.arrangement import (
    ArrangementStartIn,
    AutoplayOut,
    PlanActionIn,
    PlanValidateIn,
    PlanValidateOut,
    RetryIn,
)
from renardo_loop_agent.music import autoplay
from renardo_loop_agent.music.export import (
    build_export_json,
    build_export_py,
    default_name,
)

router = APIRouter(prefix="/sessions", tags=["arrangement"])

ERRORS = {code: {"model": ErrorResponse} for code in (404, 409, 422, 429, 503)}


@router.post("/{session_id}/arrangement", response_model=RunOut, responses=ERRORS)
def start_arrangement(body: ArrangementStartIn, info: OwnedSession, user_id: CurrentUser) -> RunOut:
    """Plan a track: the planner runs until the plan waits for your answer (POST .../plan)."""
    return ops.start(info, user_id, body)


@router.post("/{session_id}/plan", response_model=RunOut, responses=ERRORS)
def answer_plan(body: PlanActionIn, info: OwnedSession, user_id: CurrentUser) -> RunOut:
    """approve (builds the first section), edit (the whole plan, checked first) or reject (with a comment)."""
    return ops.answer_plan(info, user_id, body)


@router.post("/{session_id}/plan/validate", response_model=PlanValidateOut, responses={404: {"model": ErrorResponse}})
def validate_plan(body: PlanValidateIn, _info: OwnedSession) -> PlanValidateOut:
    """Check a plan without sending it (no LLM call, no run lock): the editor's live check."""
    errors = agent.check_plan_edit(body.plan)
    return PlanValidateOut(valid=not errors, errors=errors)


@router.post("/{session_id}/sections/retry", response_model=RunOut, responses=ERRORS)
def retry_section(info: OwnedSession, user_id: CurrentUser, body: RetryIn | None = None) -> RunOut:
    """Generate the failed section again, optionally with a comment."""
    return ops.retry_section(info, user_id, body.comment if body else None)


@router.post("/{session_id}/sections/{index}/play", response_model=MessageOut, responses=ERRORS)
def play_section(info: OwnedSession, index: int, _user: CurrentUser) -> MessageOut:
    """Play an accepted section (index is 0-based); never code from the client."""
    return MessageOut(message=play_result_or_raise(ops.play_section(info, index)))


@router.post("/{session_id}/autoplay", status_code=202, response_model=AutoplayOut, responses=ERRORS)
def start_autoplay(info: OwnedSession, _user: CurrentUser) -> AutoplayOut:
    """Perform the finished sections at their start times. Stop it with POST /playback/stop."""
    if playback_ops.busy():
        raise ApiError(409, "busy", ops.BUSY)
    error, notes = ops.start_autoplay(info)
    if error == autoplay.NOTHING_TO_PLAY:
        raise ApiError(409, "nothing_to_play", error)
    if error == autoplay.ALREADY_RUNNING:  # Started by someone between the check and the start
        raise ApiError(409, "busy", ops.BUSY)
    if error is not None:
        raise ApiError(503, "audio_unavailable", error)
    return AutoplayOut(**playback_ops.status().model_dump(), notes=notes)


@router.get(
    "/{session_id}/arrangement/export",
    responses={200: {"content": {"application/json": {}, "text/x-python": {}}}, **ERRORS},
)
def export_arrangement(info: OwnedSession, format: Literal["json", "py"] = Query(default="json")) -> Response:
    """Download the arrangement as JSON or as a Renardo script; unfinished sections are marked."""
    values = ops.saved_state(info)
    if not values.get("plan"):
        raise ApiError(409, "no_arrangement", ops.NO_ARRANGEMENT)
    name = default_name(values)
    if format == "py":
        content, media_type = build_export_py(values), "text/x-python"
    else:
        content, media_type = json.dumps(build_export_json(values), indent=2, ensure_ascii=False), "application/json"
    return Response(
        content=content,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{name}.{format}"'},
    )
