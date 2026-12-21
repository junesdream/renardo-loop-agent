"""Auth endpoints (step 1.4): register, login, logout, me.

Password hashing and the users table stay in core/auth.py. A successful register or login sets
the JWT cookie (api/auth.py); logout clears it. Failed logins are counted per user name
(api/auth.py: login_limiter): after 5 in 5 minutes the name gets 429 until the oldest one expires.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, Request, Response

from renardo_loop_agent.api import auth as jwt_auth
from renardo_loop_agent.api import playback_ops
from renardo_loop_agent.api.deps import CurrentUser
from renardo_loop_agent.api.errors import ApiError, ErrorResponse
from renardo_loop_agent.api.schemas.auth import LoginIn, RegisterIn, UserOut
from renardo_loop_agent.core import auth as core_auth

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/auth", tags=["auth"])

LOGIN_FAILED = "Unknown user name or wrong password."
LOGIN_RATE_LIMITED = "Too many failed logins for this user name. Try again later."


def register_error(exc: core_auth.AuthError) -> ApiError:
    """409 for a taken name, 422 (with the field) for an invalid name or password."""
    message = str(exc)
    if message == core_auth.TAKEN:
        return ApiError(409, "username_taken", message)
    field = "username" if message == core_auth.INVALID_NAME else "password"
    return ApiError(422, "validation_error", message, {"field": field})


@router.post(
    "/register",
    status_code=201,
    response_model=UserOut,
    responses={409: {"model": ErrorResponse}, 422: {"model": ErrorResponse}},
)
def register(body: RegisterIn, response: Response) -> UserOut:
    """Create an account and log in."""
    try:
        user_id = core_auth.register(body.username, body.password)
    except core_auth.AuthError as exc:
        raise register_error(exc) from None
    jwt_auth.set_auth_cookie(response, jwt_auth.create_token(user_id))
    return UserOut(user_id=user_id)


@router.post(
    "/login",
    response_model=UserOut,
    responses={401: {"model": ErrorResponse}, 429: {"model": ErrorResponse}},
)
def login(body: LoginIn, response: Response) -> UserOut:
    """Check the password and log in. An unknown name and a wrong password give the same 401."""
    wait = jwt_auth.login_limiter.retry_after(body.username)
    if wait is not None:  # Checked before the (slow) password hash
        raise ApiError(
            429, "login_rate_limited", LOGIN_RATE_LIMITED, {"retry_after": wait}, headers={"Retry-After": str(wait)}
        )
    user_id = core_auth.verify(body.username, body.password)
    if user_id is None:
        jwt_auth.login_limiter.record_failure(body.username)
        raise ApiError(401, "invalid_credentials", LOGIN_FAILED)
    jwt_auth.login_limiter.reset(body.username)
    jwt_auth.set_auth_cookie(response, jwt_auth.create_token(user_id))
    return UserOut(user_id=user_id)


@router.post("/logout", status_code=204)
def logout(request: Request) -> Response:
    """Clear the login cookie (also without one). The token itself stays valid until it expires.
    A logged-in user's logout also stops playback, as the Streamlit logout does; without a valid
    cookie it does not, so nobody else can silence the music."""
    token = request.cookies.get(jwt_auth.COOKIE_NAME)
    if token and jwt_auth.decode_token(token) is not None:
        try:
            playback_ops.stop_all()
        except Exception:  # Best effort: logging out must always work
            logger.exception("Stopping playback at logout failed")
    response = Response(status_code=204)
    jwt_auth.clear_auth_cookie(response)
    return response


@router.get("/me", response_model=UserOut, responses={401: {"model": ErrorResponse}})
def me(user_id: CurrentUser) -> UserOut:
    """The logged-in user (401 without a valid cookie)."""
    return UserOut(user_id=user_id)
