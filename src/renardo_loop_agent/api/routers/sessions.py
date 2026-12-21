"""Session endpoints (step 1.5): list, create, read, change (title / favorite / settings), delete.

Every route needs the login cookie; routes with a session id also check ownership (404 for a
session of another user, api/deps.py). The settings are stored with the session when it is
created and used for every later request (api/session_settings.py).
"""

from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext

from fastapi import APIRouter, Query, Response

from renardo_loop_agent.agent import session as agent
from renardo_loop_agent.api import session_settings
from renardo_loop_agent.api.deps import CurrentUser, OwnedSession
from renardo_loop_agent.api.errors import ApiError, ErrorResponse, ok_or_raise
from renardo_loop_agent.api.locks import session_locks
from renardo_loop_agent.api.schemas.sessions import (
    SessionCreateIn,
    SessionDetail,
    SessionPatchIn,
    SessionSummary,
)
from renardo_loop_agent.api.session_views import detail_of, summary_of
from renardo_loop_agent.memory import sessions as session_index

router = APIRouter(prefix="/sessions", tags=["sessions"])

NOT_FOUND = {404: {"model": ErrorResponse}}
NOTHING_TO_CHANGE = "Send at least one of: title, favorite, settings."


@router.get("", response_model=list[SessionSummary])
def list_sessions(user_id: CurrentUser, limit: int = Query(default=50, ge=1, le=200)) -> list[SessionSummary]:
    """Own sessions, favorites first, then most recently used. Sessions without a first prompt
    are hidden (a new empty session, the hidden help session), like the Streamlit list."""
    entries = agent.list_sessions(limit=limit, user_id=user_id, favorites_first=True)
    return [summary_of(info, agent.session_values(info.thread_id)) for info in entries if info.title]


@router.post(
    "", status_code=201, response_model=SessionDetail, responses={422: {"model": ErrorResponse}, 503: {"model": ErrorResponse}}
)
def create_session(body: SessionCreateIn, user_id: CurrentUser) -> SessionDetail:
    """Create a session with these settings (missing fields use the defaults) and store them."""
    changes = body.settings.model_dump(exclude_none=True) if body.settings else {}
    settings = session_settings.resolve_settings(changes)
    session = session_settings.build_session(settings, user_id)
    session_index.set_settings(session.thread_id, settings, user_id=user_id)
    info = session_index.get(session.thread_id)
    assert info is not None
    return detail_of(info, session)


@router.get("/{session_id}", response_model=SessionDetail, responses={**NOT_FOUND, 503: {"model": ErrorResponse}})
def get_session(info: OwnedSession, user_id: CurrentUser) -> SessionDetail:
    """History, pending interrupt, status, settings and usage of a session."""
    session = session_settings.build_session(session_settings.effective_settings(info.settings), user_id, info.thread_id)
    return detail_of(info, session)


@router.patch(
    "/{session_id}",
    response_model=SessionSummary,
    responses={**NOT_FOUND, 409: {"model": ErrorResponse}, 422: {"model": ErrorResponse}},
)
def patch_session(body: SessionPatchIn, info: OwnedSession, user_id: CurrentUser) -> SessionSummary:
    """Rename, mark as favorite and / or change the settings. Nothing is changed unless everything
    is valid; changing the settings needs the session lock (409 while a run is active)."""
    if body.title is None and body.favorite is None and body.settings is None:
        raise ApiError(422, "validation_error", NOTHING_TO_CHANGE)
    new_settings = None
    lock: AbstractContextManager[None] = nullcontext()
    if body.settings is not None:
        new_settings = session_settings.resolve_settings(body.settings.model_dump(exclude_none=True), info.settings)
        lock = session_locks.hold(info.thread_id)
    with lock:
        if body.title is not None:
            ok_or_raise(agent.rename_session(info.thread_id, body.title, user_id=user_id))
        if body.favorite is not None:
            ok_or_raise(agent.set_favorite(info.thread_id, body.favorite, user_id=user_id))
        if new_settings is not None:
            session_index.set_settings(info.thread_id, new_settings, user_id=user_id)
    changed = session_index.get(info.thread_id)
    if changed is None:  # Deleted by another request in between
        raise ApiError(404, "session_not_found", "Session not found.")
    return summary_of(changed, agent.session_values(info.thread_id))


@router.delete(
    "/{session_id}", status_code=204, responses={**NOT_FOUND, 409: {"model": ErrorResponse}}
)
def delete_session(info: OwnedSession, user_id: CurrentUser) -> Response:
    """Delete the session (checkpoints and list entry). Kept loops and the taste stay."""
    with session_locks.hold(info.thread_id):
        ok_or_raise(agent.delete_session(info.thread_id, user_id=user_id))
    return Response(status_code=204)
