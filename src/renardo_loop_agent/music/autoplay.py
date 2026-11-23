"""Auto-play: perform the finished sections of an arrangement at their start times.

build_schedule() turns the graph state into cues (start time, code): the stop lines for the
players of the code playing before, plus the section code, at the section's start time from
section_timing(); the first cue starts with "Clock.update_tempo_now(<plan bpm>)" (Step 58); a final
Clock.clear() at the end of the last finished section. Sections that
are not built yet are skipped (the section before keeps playing through the gap).

AutoPlayer sends the cues from a background thread. Times are measured from one start point with
time.monotonic, so waits do not add up drift. Cues are app code (already validated section codes
plus generated stop lines) and go straight to the runner through playback.send_app_code, under
the playback lock. One instance per process (`player`), like the Renardo runtime.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from renardo_loop_agent.music import playback, sc_server, tempo
from renardo_loop_agent.music.arrangement import (
    ArrangementPlan,
    section_timing,
    stop_lines,
)
from renardo_loop_agent.security.code_guard import check_code

logger = logging.getLogger(__name__)

STOP_ALL = "Clock.clear()"
END_LABEL = "end"
ALREADY_RUNNING = "Auto-play is already running. Stop it first."
NOTHING_TO_PLAY = "No finished section to play yet."


@dataclass(frozen=True)
class Cue:
    """One scheduled send: offset in seconds from the start, the code, and what it is."""

    offset: float
    code: str
    label: str  # e.g. "Section 2/5: build", or END_LABEL for the final stop
    playing: str  # The section code that plays after this cue ('' after the final stop)


def plan_cues(state: dict[str, Any]) -> tuple[list[Cue], list[str]]:
    """Cues of an arrangement state (see the module docstring) and notes about skipped sections.

    Defense in depth: every section code is checked again with check_code() and the section's
    kick_rule before it is sent, because the runner gets it without the play_code tool. A section
    that no longer passes (e.g. an old code with loop() from before the guard blocked it) is
    skipped like a section that is not built yet, with a note.
    """
    plan_data = state.get("plan")
    if not plan_data:
        return [], []
    plan = ArrangementPlan.model_validate(plan_data)
    timing = section_timing(plan)
    codes = state.get("section_codes") or []
    cues: list[Cue] = []
    notes: list[str] = []
    previous = ""
    end = 0.0
    for index, (section, slot) in enumerate(zip(plan.sections, timing, strict=True)):
        code = codes[index] if index < len(codes) else ""
        if not code:
            continue  # Not built yet: the previous section keeps playing
        check = check_code(code, kick_rule=section.kick_rule)
        if not check.ok:
            reason = check.issues[0].message if check.issues else "rejected"
            notes.append(
                f"Section {slot.index}/{len(timing)} ({section.name}) was skipped: its code does not "
                f"pass the code guard ({reason})."
            )
            continue
        stops = stop_lines(previous, code)
        cues.append(
            Cue(slot.start_s, "\n".join([*stops, code]), f"Section {slot.index}/{len(timing)}: {section.name}", code)
        )
        previous = code
        end = slot.start_s + slot.duration_s
    if cues:
        # Step 58: the plan's tempo goes out with the first cue, before its code (one send, so
        # nothing plays at Renardo's default of 120 BPM in between)
        first = cues[0]
        cues[0] = Cue(first.offset, f"{tempo.runtime_tempo_code(plan.bpm)}\n{first.code}", first.label, first.playing)
        cues.append(Cue(end, STOP_ALL, END_LABEL, ""))
    return cues, notes


def build_cues(state: dict[str, Any]) -> list[Cue]:
    """The cues only (see plan_cues)."""
    return plan_cues(state)[0]


def skipped_sections(state: dict[str, Any]) -> list[str]:
    """Notes about finished sections that auto-play / recording skip (see plan_cues)."""
    return plan_cues(state)[1]


def build_schedule(state: dict[str, Any]) -> list[tuple[float, str]]:
    """(offset_seconds, code) per cue, in order."""
    return [(cue.offset, cue.code) for cue in build_cues(state)]


@dataclass
class Status:
    running: bool = False
    label: str = ""  # Current section ("" before the first cue)
    elapsed: float = 0.0
    total: float = 0.0  # Offset of the final stop
    error: str | None = None
    cancelled: bool = False


class AutoPlayer:
    """Plays cues in a background thread; cancel() at any time stops all players."""

    def __init__(
        self,
        send: Callable[[str, str | None], str] | None = None,
        clock: Callable[[], float] = time.monotonic,
        server_check: Callable[[], bool] | None = None,
        sleep: Callable[[float], object] | None = None,
    ) -> None:
        """send/clock/server_check/sleep are injectable for tests (sleep must return early when
        cancel() is called; the default waits on the cancel event)."""
        self._send_override = send
        self._clock = clock
        self._sleep = sleep
        self._server_check = server_check
        self._lock = threading.Lock()
        self._cancel = threading.Event()
        self._thread: threading.Thread | None = None
        self._start_time = 0.0
        self._status = Status()

    # ------------------------------------------------------------ control

    def start(self, cues: list[Cue], on_finish: Callable[[bool], None] | None = None) -> str | None:
        """Start playing; returns an error text instead of starting (already running, nothing to
        play, SuperCollider server not running). on_finish(cancelled) runs in the thread."""
        with self._lock:
            if self.running:
                return ALREADY_RUNNING
            if not cues:
                return NOTHING_TO_PLAY
            server_running = self._server_check() if self._server_check else sc_server.server_running()
            if not server_running:
                return sc_server.SERVER_NOT_RUNNING
            self._cancel.clear()
            self._start_time = self._clock()
            self._status = Status(running=True, total=cues[-1].offset)
            self._thread = threading.Thread(target=self._run, args=(cues, on_finish), daemon=True)
            self._thread.start()
        return None

    def cancel(self) -> None:
        """Stop at once (all players are silenced); the thread ends right after."""
        self._cancel.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=5)

    def wait(self, timeout: float | None = None) -> bool:
        """Wait until the run ends; True if it ended."""
        thread = self._thread
        if thread is None:
            return True
        thread.join(timeout)
        return not thread.is_alive()

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def status(self) -> Status:
        status = Status(**vars(self._status))
        if status.running:
            status.elapsed = max(0.0, self._clock() - self._start_time)
        return status

    # ------------------------------------------------------------ thread

    def _send(self, code: str, playing: str | None) -> str:
        """playback.send_app_code, looked up at call time (tests replace it)."""
        send = self._send_override or playback.send_app_code
        return send(code, playing)

    def _wait_until(self, offset: float) -> bool:
        """Wait until start + offset (measured from the start, so no drift); False if cancelled."""
        while not self._cancel.is_set():
            remaining = self._start_time + offset - self._clock()
            if remaining <= 0:
                return True
            step = min(remaining, 0.5)  # Short steps: status and cancel stay responsive
            if self._sleep is not None:
                self._sleep(step)
            else:
                self._cancel.wait(step)
        return False

    def _run(self, cues: list[Cue], on_finish: Callable[[bool], None] | None) -> None:
        """Send the cues; every exception is logged and becomes status.error, and on_finish runs
        in every case (a recording waits for it)."""
        cancelled = False
        try:
            for cue in cues:
                if not self._wait_until(cue.offset):
                    cancelled = True
                    break
                result = self._send(cue.code, cue.playing)
                if result.startswith("ERROR"):
                    self._status.error = result
                    logger.warning("Auto-play stopped: %s", result)
                    cancelled = True
                    break
                if cue.label != END_LABEL:
                    self._status.label = cue.label
        except Exception as exc:  # Background thread: never die silently
            logger.exception("Auto-play failed")
            self._status.error = f"Auto-play failed ({type(exc).__name__}: {exc}). Details are in the terminal."
            cancelled = True
        finally:
            if cancelled:
                try:
                    self._send(STOP_ALL, "")  # Leave nothing playing
                except Exception:
                    logger.exception("Auto-play could not stop the players")
            self._status.cancelled = cancelled
            self._status.elapsed = max(0.0, self._clock() - self._start_time)
            self._status.running = False
            if on_finish is not None:
                try:
                    on_finish(cancelled)
                except Exception:  # A failing callback must not kill the thread silently
                    logger.exception("Auto-play finish callback failed")


player = AutoPlayer()  # The one instance of this process (one Renardo runtime)
