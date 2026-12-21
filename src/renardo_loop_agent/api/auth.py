"""Login cookie (JWT) and the login rate limit of the API (docs/v2/api.md, sections 1 and 4).

The password check itself stays in core/auth.py (PBKDF2, users table). This module only turns a
verified user_id into a signed token in an httpOnly cookie and back:

- HS256, secret from the environment variable JWT_SECRET (at least 32 characters). create_app()
  calls require_jwt_secret(), so the app does not start without it.
- Lifetime 7 days, no refresh. A token cannot be revoked: logout only clears the cookie.
- Cookie "rla_token": HttpOnly, SameSite=Lax, path /, Secure only with COOKIE_SECURE=true
  (off for http://localhost).

LoginLimiter: at most 5 failed logins per user name in 5 minutes, in memory only (reset by a
restart, single process like the rest of the API).
"""

from __future__ import annotations

import os
import threading
import time
from collections import deque
from collections.abc import Callable
from datetime import UTC, datetime, timedelta

import jwt
from fastapi import Response

from renardo_loop_agent.core import auth as core_auth
from renardo_loop_agent.core.settings import TRUE_VALUES
from renardo_loop_agent.memory import db

JWT_SECRET_ENV = "JWT_SECRET"
COOKIE_SECURE_ENV = "COOKIE_SECURE"
MIN_SECRET_CHARS = 32
ALGORITHM = "HS256"
TOKEN_LIFETIME = timedelta(days=7)
COOKIE_NAME = "rla_token"
COOKIE_PATH = "/"
COOKIE_SAMESITE = "lax"

MAX_FAILURES = 5
FAILURE_WINDOW_S = 5 * 60.0
MAX_TRACKED_NAMES = 10_000  # Bounds the memory: anybody can send any user name
NAME_KEY_CHARS = 64  # Longer names share the key of their first 64 characters

GENERATE_HINT = 'python -c "import secrets; print(secrets.token_urlsafe(48))"'


class ApiConfigError(RuntimeError):
    """The API is not configured (JWT_SECRET missing or too short); raised at startup."""


def require_jwt_secret() -> str:
    """The signing secret, or ApiConfigError with a hint how to create one."""
    secret = os.getenv(JWT_SECRET_ENV, "").strip()
    if not secret:
        raise ApiConfigError(f"{JWT_SECRET_ENV} is not set. Add it to .env; generate one with: {GENERATE_HINT}")
    if len(secret) < MIN_SECRET_CHARS:
        raise ApiConfigError(f"{JWT_SECRET_ENV} must have at least {MIN_SECRET_CHARS} characters. Generate one with: {GENERATE_HINT}")
    return secret


def create_token(user_id: str, now: datetime | None = None) -> str:
    """A signed token for `user_id` that expires after TOKEN_LIFETIME (`now` is for tests)."""
    issued = now or datetime.now(UTC)
    claims = {"sub": db.check_user_id(user_id), "iat": issued, "exp": issued + TOKEN_LIFETIME}
    return jwt.encode(claims, require_jwt_secret(), algorithm=ALGORITHM)


def decode_token(token: str) -> str | None:
    """The user_id of a valid, unexpired token; None for anything else (forged, expired, garbage)."""
    try:
        claims = jwt.decode(
            token, require_jwt_secret(), algorithms=[ALGORITHM], options={"require": ["exp", "iat", "sub"]}
        )
    except jwt.PyJWTError:
        return None
    subject = claims.get("sub")
    if isinstance(subject, str) and db.USER_ID_PATTERN.fullmatch(subject):
        return subject
    return None


def cookie_secure() -> bool:
    """COOKIE_SECURE=true marks the cookie Secure (HTTPS only); default off for localhost."""
    return os.getenv(COOKIE_SECURE_ENV, "").strip().lower() in TRUE_VALUES


def set_auth_cookie(response: Response, token: str) -> None:
    response.set_cookie(
        COOKIE_NAME,
        token,
        max_age=int(TOKEN_LIFETIME.total_seconds()),
        path=COOKIE_PATH,
        httponly=True,
        samesite=COOKIE_SAMESITE,
        secure=cookie_secure(),
    )


def clear_auth_cookie(response: Response) -> None:
    response.delete_cookie(
        COOKIE_NAME, path=COOKIE_PATH, httponly=True, samesite=COOKIE_SAMESITE, secure=cookie_secure()
    )


class LoginLimiter:
    """Failed logins per user name in a sliding window. Thread-safe (endpoints run in a threadpool)."""

    def __init__(
        self,
        max_failures: int = MAX_FAILURES,
        window: float = FAILURE_WINDOW_S,
        clock: Callable[[], float] = time.monotonic,
        max_names: int = MAX_TRACKED_NAMES,
    ) -> None:
        self.max_failures = max_failures
        self.window = window
        self._clock = clock
        self._max_names = max_names
        self._failures: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _key(username: str) -> str:
        return core_auth.normalize_username(username)[:NAME_KEY_CHARS]

    def _recent(self, key: str, now: float) -> deque[float] | None:
        """The failures of `key` inside the window (expired ones are dropped); None if none."""
        failures = self._failures.get(key)
        if failures is None:
            return None
        while failures and now - failures[0] >= self.window:
            failures.popleft()
        if not failures:
            del self._failures[key]
            return None
        return failures

    def retry_after(self, username: str) -> int | None:
        """Seconds until the next attempt is allowed, or None if the user name is not blocked."""
        key, now = self._key(username), self._clock()
        with self._lock:
            failures = self._recent(key, now)
            if failures is None or len(failures) < self.max_failures:
                return None
            return max(1, int(failures[0] + self.window - now) + 1)

    def record_failure(self, username: str) -> None:
        key, now = self._key(username), self._clock()
        with self._lock:
            if key not in self._failures and len(self._failures) >= self._max_names:
                self._make_room(now)
            self._failures.setdefault(key, deque()).append(now)

    def _make_room(self, now: float) -> None:
        """Drop expired names; if all are still active, the one whose last failure is oldest."""
        for key in list(self._failures):
            self._recent(key, now)
        if len(self._failures) >= self._max_names:
            oldest = min(self._failures, key=lambda k: self._failures[k][-1])
            del self._failures[oldest]

    def reset(self, username: str | None = None) -> None:
        """Forget the failures of one user name (after a successful login) or of all (tests)."""
        with self._lock:
            if username is None:
                self._failures.clear()
            else:
                self._failures.pop(self._key(username), None)


login_limiter = LoginLimiter()  # The process's limiter; the router reads it from this module
