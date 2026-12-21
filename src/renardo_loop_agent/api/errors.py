"""One JSON shape for every API error (docs/v2/api.md, section 6).

    {"error": {"code": "session_busy", "message": "...", "details": null}}

Routers raise ApiError; FastAPI's own errors (validation, unknown path, wrong method) and any
unhandled exception are converted to the same shape by the handlers registered in
register_error_handlers(). Unexpected exceptions are logged with their traceback and answered with
a generic 500: the exception text is never sent to the client.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from http import HTTPStatus
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from starlette.exceptions import HTTPException as StarletteHTTPException

from renardo_loop_agent.agent.session import SESSION_NOT_FOUND, SessionAccessError
from renardo_loop_agent.core.llm import LLMConfigError
from renardo_loop_agent.core.rate_limit import RateLimitExceededError

logger = logging.getLogger(__name__)

VALIDATION_ERROR = "validation_error"
INTERNAL_ERROR = "internal_error"
INTERNAL_MESSAGE = "Internal server error."
SESSION_NOT_FOUND_MESSAGE = "Session not found."
OK_PREFIX = "OK:"

# Codes for errors FastAPI raises itself (unknown path, wrong method, ...)
HTTP_CODES = {
    401: "not_authenticated",
    403: "forbidden",
    404: "not_found",
    405: "method_not_allowed",
}


class ErrorBody(BaseModel):
    code: str
    message: str
    details: Any = None


class ErrorResponse(BaseModel):
    error: ErrorBody


class ApiError(Exception):
    """An error the API reports on purpose: HTTP status, stable `code`, readable `message`."""

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        details: Any = None,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.details = details
        self.headers = dict(headers) if headers else None


def error_response(
    status_code: int, code: str, message: str, details: Any = None, headers: Mapping[str, str] | None = None
) -> JSONResponse:
    body = ErrorResponse(error=ErrorBody(code=code, message=message, details=details))
    return JSONResponse(status_code=status_code, content=body.model_dump(), headers=dict(headers) if headers else None)


def ok_or_raise(result: str) -> str:
    """Translate an agent/session.py result string: the text after "OK:" for success;
    SESSION_NOT_FOUND becomes 404 `session_not_found`; any other "ERROR: ..." is logged and becomes
    a generic 500 (its text can hold a database message)."""
    if result.startswith(OK_PREFIX):
        return result.removeprefix(OK_PREFIX).strip()
    if result == SESSION_NOT_FOUND:
        raise ApiError(404, "session_not_found", SESSION_NOT_FOUND_MESSAGE)
    logger.error("Operation failed: %s", result)
    raise ApiError(500, INTERNAL_ERROR, INTERNAL_MESSAGE)


async def handle_api_error(_: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, ApiError)
    return error_response(exc.status_code, exc.code, exc.message, exc.details, exc.headers)


async def handle_validation_error(_: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, RequestValidationError)
    # Only loc / msg / type: pydantic's `ctx` can hold exception objects that are not JSON
    fields = [{"loc": list(e["loc"]), "msg": e["msg"], "type": e["type"]} for e in exc.errors()]
    return error_response(422, VALIDATION_ERROR, "The request is invalid.", {"fields": fields})


async def handle_http_exception(_: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, StarletteHTTPException)
    code = HTTP_CODES.get(exc.status_code) or f"http_{exc.status_code}"
    message = exc.detail if isinstance(exc.detail, str) else HTTPStatus(exc.status_code).phrase
    return error_response(exc.status_code, code, message, headers=exc.headers)


async def handle_llm_config_error(_: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, LLMConfigError)
    return error_response(503, "llm_not_configured", str(exc))


async def handle_session_access_error(_: Request, exc: Exception) -> JSONResponse:
    """Another user's session: the same 404 as an unknown id (never reveal that it exists)."""
    assert isinstance(exc, SessionAccessError)
    return error_response(404, "session_not_found", SESSION_NOT_FOUND_MESSAGE)


async def handle_rate_limit_error(_: Request, exc: Exception) -> JSONResponse:
    """A turn refused before the graph ran (nothing reached the LLM): 429 with Retry-After."""
    assert isinstance(exc, RateLimitExceededError)
    return error_response(
        429, "rate_limited", str(exc), {"retry_after": exc.wait_seconds}, headers={"Retry-After": str(exc.wait_seconds)}
    )


async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
    logger.error("Unhandled error in %s %s", request.method, request.url.path, exc_info=exc)
    return error_response(500, INTERNAL_ERROR, INTERNAL_MESSAGE)


def register_error_handlers(app: FastAPI) -> None:
    """Route every error of the app through the single error shape."""
    app.add_exception_handler(ApiError, handle_api_error)
    app.add_exception_handler(RequestValidationError, handle_validation_error)
    app.add_exception_handler(StarletteHTTPException, handle_http_exception)
    app.add_exception_handler(LLMConfigError, handle_llm_config_error)
    app.add_exception_handler(SessionAccessError, handle_session_access_error)
    app.add_exception_handler(RateLimitExceededError, handle_rate_limit_error)
    app.add_exception_handler(Exception, handle_unexpected_error)
