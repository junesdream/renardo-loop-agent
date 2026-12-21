"""FastAPI dependencies shared by the routers (docs/v2/api.md, section 4).

get_current_user (step 1.4): the user from the login cookie.
get_owned_session (step 1.5): the session of the path, if it belongs to that user;
owned_info is the same check for a session id from the request body.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Request

from renardo_loop_agent.api import auth as jwt_auth
from renardo_loop_agent.api.errors import SESSION_NOT_FOUND_MESSAGE, ApiError
from renardo_loop_agent.memory import sessions as session_index
from renardo_loop_agent.memory.sessions import SessionInfo

NOT_AUTHENTICATED = "Not logged in, or the login has expired."


def get_current_user(request: Request) -> str:
    """The user_id from the login cookie. 401 `not_authenticated` (the shared error format) for a
    missing, forged or expired token."""
    token = request.cookies.get(jwt_auth.COOKIE_NAME)
    user_id = jwt_auth.decode_token(token) if token else None
    if user_id is None:
        raise ApiError(401, "not_authenticated", NOT_AUTHENTICATED)
    return user_id


CurrentUser = Annotated[str, Depends(get_current_user)]


def owned_info(session_id: str, user_id: str) -> SessionInfo:
    """The index entry of `session_id` if it belongs to `user_id`. An unknown id and another
    user's session both give 404 `session_not_found` (the API never says which). For routes whose
    session id is in the body (playback, tracks), not the path."""
    info = session_index.get(session_id)
    if info is None or info.user_id != user_id:
        raise ApiError(404, "session_not_found", SESSION_NOT_FOUND_MESSAGE)
    return info


def get_owned_session(session_id: str, user_id: CurrentUser) -> SessionInfo:
    """The session of the path, if it belongs to the logged-in user (see owned_info)."""
    return owned_info(session_id, user_id)


OwnedSession = Annotated[SessionInfo, Depends(get_owned_session)]
