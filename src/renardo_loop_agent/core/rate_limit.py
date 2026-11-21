"""Server-side rate limit: at most N user turns per user and minute (Step 47).

A sliding window per user id: the timestamps of the user's turns in the last WINDOW_SECONDS. A
turn is something the user sends that makes the agent work (a new prompt, chat feedback, a
Reject comment, a plan approve / edit / reject, ...), not the tool rounds inside one turn. The
session layer (agent/session.py) checks it before the graph runs, so the Streamlit UI and the
CLI are both covered and a refused turn costs no LLM call. The evaluation runner streams the
graph directly and is not limited.

In memory only: the counts live in this process and start at zero after a restart. That fits the
local single-process app; a deployment with several processes would need a shared store (e.g.
Redis). Thread-safe: Streamlit runs one thread per browser session, so every access holds a lock.
"""

from __future__ import annotations

import logging
import math
import os
import threading
import time
from collections import deque
from collections.abc import Callable

from dotenv import load_dotenv

logger = logging.getLogger(__name__)

RATE_LIMIT_ENV_VAR = "RATE_LIMIT_PER_MINUTE"
DEFAULT_PER_MINUTE = 10
WINDOW_SECONDS = 60.0


class RateLimitExceededError(Exception):
    """The user sent too many turns in the last minute; nothing was sent to the LLM."""

    def __init__(self, limit: int, retry_after: float) -> None:
        self.limit = limit
        self.retry_after = retry_after  # Seconds until the next turn is allowed
        self.wait_seconds = max(1, math.ceil(retry_after))
        super().__init__(
            f"Rate limit reached: at most {limit} request{'s' if limit != 1 else ''} per minute. "
            f"Please wait {self.wait_seconds} s and try again."
        )


def limit_per_minute() -> int:
    """RATE_LIMIT_PER_MINUTE from the environment (default 10); 0 switches the limit off.
    Invalid or negative values -> the default."""
    load_dotenv()
    raw = os.getenv(RATE_LIMIT_ENV_VAR, "").strip()
    if not raw:
        return DEFAULT_PER_MINUTE
    try:
        value = int(raw)
    except ValueError:
        logger.warning("%s=%r is not a whole number, using %d", RATE_LIMIT_ENV_VAR, raw, DEFAULT_PER_MINUTE)
        return DEFAULT_PER_MINUTE
    if value < 0:
        logger.warning("%s must not be negative, using %d", RATE_LIMIT_ENV_VAR, DEFAULT_PER_MINUTE)
        return DEFAULT_PER_MINUTE
    return value


class RateLimiter:
    """Sliding-window counter per user. `limit` None reads RATE_LIMIT_PER_MINUTE on every check,
    so a changed setting applies without a restart."""

    def __init__(
        self,
        limit: int | None = None,
        window: float = WINDOW_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._limit = limit
        self.window = window
        self._clock = clock
        self._turns: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    @property
    def limit(self) -> int:
        return limit_per_minute() if self._limit is None else self._limit

    def check(self, user_id: str) -> None:
        """Count one turn of `user_id`, or raise RateLimitExceededError (the turn is not
        counted then). A limit of 0 never raises."""
        limit = self.limit
        if limit <= 0:
            return
        with self._lock:
            now = self._clock()
            turns = self._turns.setdefault(user_id, deque())
            while turns and now - turns[0] >= self.window:
                turns.popleft()
            if len(turns) >= limit:
                raise RateLimitExceededError(limit, self.window - (now - turns[0]))
            turns.append(now)

    def reset(self) -> None:
        """Forget all counts (tests)."""
        with self._lock:
            self._turns.clear()


# The process-wide limiter the session layer uses
limiter = RateLimiter()


def check_turn(user_id: str) -> None:
    """Count one user turn with the process-wide limiter (raises RateLimitExceededError)."""
    limiter.check(user_id)
