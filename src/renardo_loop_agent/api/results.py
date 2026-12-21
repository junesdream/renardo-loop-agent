"""Translate the result strings of agent/session.py into HTTP answers (docs/v2/api.md, section 6).

The session layer reports "OK: ...", "ERROR [code]: ..." (a Renardo or code-guard error the agent
could fix) and "ERROR: ..." (the environment: SuperCollider not running, runtime not ready). Each
function returns the text after "OK:" or raises an ApiError.
"""

from __future__ import annotations

import re

from renardo_loop_agent.agent import session as agent
from renardo_loop_agent.api.errors import OK_PREFIX, ApiError

_ERROR_PREFIX = re.compile(r"^ERROR(?: \[code\])?:\s*")


def _text(result: str) -> str:
    return _ERROR_PREFIX.sub("", result, count=1).strip()


def play_result_or_raise(result: str) -> str:
    """play_code, play_section and stop_playback: 422 `code_error` for an error in the code,
    503 `audio_unavailable` for an environment error."""
    if result.startswith(OK_PREFIX):
        return result.removeprefix(OK_PREFIX).strip()
    if agent.is_code_error(result):
        raise ApiError(422, "code_error", _text(result))
    raise ApiError(503, "audio_unavailable", _text(result))


def rating_result_or_raise(result: str) -> str:
    """rate_loop: 404 `loop_not_kept` if the code is not one of the user's kept loops."""
    if result.startswith(OK_PREFIX):
        return result.removeprefix(OK_PREFIX).strip()
    if result == agent.LOOP_NOT_KEPT:
        raise ApiError(404, "loop_not_kept", "This loop is not in your kept loops: keep it first, then rate it.")
    raise ApiError(422, "validation_error", _text(result))


def save_result_or_raise(result: str) -> str:
    """save_code: 403 `tool_disabled` if the save_track switch is off, else 422 `save_failed`."""
    if result.startswith(OK_PREFIX):
        return result.removeprefix(OK_PREFIX).strip()
    if result == agent.SAVE_TRACK_OFF:
        raise ApiError(403, "tool_disabled", _text(result))
    raise ApiError(422, "save_failed", _text(result))
