"""Per-session run lock (docs/v2/api.md, decision 7).

One graph run at a time per session: a second request that needs the same session gets 409
`session_busy` at once, it never waits. The locks are in this process (one uvicorn worker). The
run endpoints of step 1.6 hold the lock around `run_until_interrupt`; step 1.5 uses it for DELETE
and for changing the settings of a session. The set holds only the ids that are busy right now,
so it does not grow with the number of sessions.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager

from renardo_loop_agent.api.errors import ApiError

BUSY_MESSAGE = "A run is already active on this session. Try again when it has finished."


class SessionLocks:
    def __init__(self) -> None:
        self._busy: set[str] = set()
        self._guard = threading.Lock()

    def is_busy(self, thread_id: str) -> bool:
        with self._guard:
            return thread_id in self._busy

    @contextmanager
    def hold(self, thread_id: str) -> Iterator[None]:
        """Hold the lock of a session for the `with` block; ApiError 409 if it is already held."""
        with self._guard:
            if thread_id in self._busy:
                raise ApiError(409, "session_busy", BUSY_MESSAGE)
            self._busy.add(thread_id)
        try:
            yield
        finally:
            with self._guard:
                self._busy.discard(thread_id)


session_locks = SessionLocks()  # The process's locks; routers use session_locks.hold(thread_id)
