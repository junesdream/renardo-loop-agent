"""Track from kept loops (Step 70): the loops kept in one loop-mode session, played one after the
other from top to bottom.

Pure logic, no Streamlit (ui/track.py draws it). The loops come from the long-term memory
(memory/loops.kept_loops_newest_first), filtered by the session's thread_id, so a reopened session
gets its track back. The user sets the length of each loop in bars, the order and one tempo.

Playing reuses auto-play (music/autoplay.py): plan_track() turns the track into Cues like
plan_cues() does for an arrangement. Each cue holds the stop lines for the players of the loop
before that the next loop does not set (music/arrangement.stop_lines), then the loop code; the
first cue also stops the players of the code playing now and sends the tempo first
(tempo.runtime_tempo_code), and a final Clock.clear() ends the track. Cues are sent at bar
boundaries (offsets in whole bars at the track tempo).

Defense in depth, as for auto-play: every loop code is checked again with check_code (kick_rule
"free": the code was validated on Keep; security, player and name checks run all the same). A loop
that fails is skipped with a note and takes no time in the track.

Step 71: each loop can be edited. A TrackLoop keeps the code as it was kept (`origin`) next to the
code it plays (`code`); sync and removal go by `origin`, so an edited loop is never appended a
second time when the kept loops are read again. Edits pass the code guard before they are saved,
and reset() goes back to `origin`.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from renardo_loop_agent.memory import loops
from renardo_loop_agent.music import tempo
from renardo_loop_agent.music.arrangement import (
    BAR_STEP,
    MIN_SECTION_BARS,
    seconds_per_bar,
    stop_lines,
)
from renardo_loop_agent.music.autoplay import END_LABEL, STOP_ALL, Cue
from renardo_loop_agent.music.export import clock
from renardo_loop_agent.security.code_guard import check_code

DEFAULT_BARS = 16
MIN_BARS = MIN_SECTION_BARS  # 4
# Step 75: one loop may fill a 10-minute track on its own, at any tempo (10 min at 200 BPM = 500
# bars); the track itself has no length or loop limit
MAX_BARS = 512
# Takes longer than this can be recorded but not mastered: music/mastering.MAX_SECONDS (not imported
# here: that would load numpy, scipy and pedalboard; tests/test_track.py keeps the two equal)
MASTERING_LIMIT_S = 15 * 60
TITLE_CHARS = 40  # Prompt shown as the loop's title, cut to this length


@dataclass(frozen=True)
class TrackLoop:
    """One loop of the track: the code as kept (`origin`), the code it plays (`code`, edited or
    the same), a title (the prompt) and its length in bars."""

    origin: str
    title: str = ""
    bars: int = DEFAULT_BARS
    code: str = field(default="")

    def __post_init__(self) -> None:
        if not self.code:  # Not edited: plays the kept code
            object.__setattr__(self, "code", self.origin)

    @property
    def key(self) -> str:
        """Stable id from `origin` (widget keys, removed loops): the same after a move or an edit."""
        return hashlib.sha256(self.origin.encode()).hexdigest()[:16]

    @property
    def edited(self) -> bool:
        return self.code != self.origin


def normalize_bars(bars: Any) -> int:
    """MIN_BARS to MAX_BARS, rounded down to a multiple of BAR_STEP; DEFAULT_BARS for no number."""
    try:
        value = int(bars)
    except (TypeError, ValueError):
        return DEFAULT_BARS
    return min(MAX_BARS, max(MIN_BARS, value - value % BAR_STEP))


def _title(loop: dict[str, Any]) -> str:
    text = " ".join(str(loop.get("prompt") or loop.get("latest_request") or "").split())
    if len(text) > TITLE_CHARS:
        text = text[: TITLE_CHARS - 1].rstrip() + "…"
    return text


def session_loops(
    thread_id: str, db_path: str | Path | None = None, *, user_id: str | None = None
) -> list[TrackLoop]:
    """The kept loops of `thread_id`, oldest first (the order of the track)."""
    kept = loops.kept_loops_newest_first(db_path, user_id=user_id or loops.DEFAULT_USER)
    return from_kept(kept, thread_id)


def from_kept(kept_newest_first: list[dict[str, Any]], thread_id: str) -> list[TrackLoop]:
    """TrackLoops of the loops kept in `thread_id`, oldest first; one per code."""
    result: list[TrackLoop] = []
    seen: set[str] = set()
    for loop in reversed(kept_newest_first):
        code = _clean(str(loop.get("code") or ""))
        if loop.get("thread_id") != thread_id or not code.strip() or code in seen:
            continue
        seen.add(code)
        result.append(TrackLoop(origin=code, title=_title(loop)))
    return result


def _clean(code: str) -> str:
    """The code without tempo lines (the track has one tempo) and blank lines around it."""
    return tempo.strip_tempo(code).strip("\n")


def sync(items: list[TrackLoop], kept: list[TrackLoop], removed: set[str]) -> list[TrackLoop]:
    """The track after the kept loops changed, matched by `origin`: the user's order, lengths and
    edits stay, loops that are no longer kept go, newly kept loops are appended; loops the user
    removed (their origins in `removed`) stay out."""
    kept_origins = {loop.origin for loop in kept}
    current = [item for item in items if item.origin in kept_origins]
    present = {item.origin for item in current}
    return current + [loop for loop in kept if loop.origin not in present and loop.origin not in removed]


def move(items: list[TrackLoop], index: int, delta: int) -> list[TrackLoop]:
    """A copy with items[index] moved by delta (-1 up, +1 down); unchanged at the edges."""
    target = index + delta
    if not (0 <= index < len(items) and 0 <= target < len(items)):
        return list(items)
    result = list(items)
    result[index], result[target] = result[target], result[index]
    return result


def remove(items: list[TrackLoop], index: int) -> list[TrackLoop]:
    """A copy without items[index]."""
    return [item for position, item in enumerate(items) if position != index]


def set_bars(items: list[TrackLoop], index: int, bars: Any) -> list[TrackLoop]:
    """A copy with the length of items[index] set (normalized)."""
    return [replace(item, bars=normalize_bars(bars)) if position == index else item for position, item in enumerate(items)]


def edit(items: list[TrackLoop], index: int, code: str) -> tuple[list[TrackLoop], str | None]:
    """A copy with the code of items[index] replaced, and None; or the unchanged items and why the
    code was not saved (empty, or it does not pass the code guard)."""
    code = _clean(code)
    if not code.strip():
        return list(items), "The code is empty."
    check = check_code(code, kick_rule="free")
    if not check.ok:
        return list(items), "; ".join(issue.message for issue in check.issues) or "rejected by the code guard"
    return [replace(item, code=code) if position == index else item for position, item in enumerate(items)], None


def reset(items: list[TrackLoop], index: int) -> list[TrackLoop]:
    """A copy with items[index] back at the code that was kept."""
    return [replace(item, code=item.origin) if position == index else item for position, item in enumerate(items)]


def index_of(items: list[TrackLoop], origin: str) -> int | None:
    """Position of the loop with `origin`, or None."""
    return next((position for position, item in enumerate(items) if item.origin == origin), None)


def _reason(code: str) -> str | None:
    """None if the code passes the guard, else the first reason."""
    check = check_code(code, kick_rule="free")
    if check.ok:
        return None
    return check.issues[0].message if check.issues else "rejected"


def _label(position: int, total: int, loop: TrackLoop) -> str:
    return f"Loop {position}/{total}" + (f": {loop.title}" if loop.title else "")


def plan_track(items: list[TrackLoop], bpm: int, previous: str = "") -> tuple[list[Cue], list[str]]:
    """Cues of the track at `bpm` (see the module docstring) and notes about skipped loops.
    `previous`: the code playing now (playback.last_played_code()), stopped by the first cue."""
    bar_s = seconds_per_bar(bpm)
    cues: list[Cue] = []
    notes: list[str] = []
    bars_done = 0
    total = len(items)
    for position, loop in enumerate(items, start=1):
        reason = _reason(loop.code)
        if reason is not None:
            notes.append(f"{_label(position, total, loop)} was skipped: its code does not pass the code guard ({reason}).")
            continue
        stops = stop_lines(previous, loop.code)
        cues.append(Cue(bars_done * bar_s, "\n".join([*stops, loop.code]), _label(position, total, loop), loop.code))
        previous = loop.code
        bars_done += normalize_bars(loop.bars)
    if cues:
        # The tempo goes out with the first cue, before its code (one send, as in plan_cues)
        first = cues[0]
        cues[0] = replace(first, code=f"{tempo.runtime_tempo_code(bpm)}\n{first.code}")
        cues.append(Cue(bars_done * bar_s, STOP_ALL, END_LABEL, ""))
    return cues, notes


def track_cues(items: list[TrackLoop], bpm: int, previous: str = "") -> list[Cue]:
    """The cues only (see plan_track)."""
    return plan_track(items, bpm, previous)[0]


def skipped_loops(items: list[TrackLoop]) -> list[str]:
    """Notes about loops that play and record skip (the guard does not depend on the tempo)."""
    return plan_track(items, tempo.DEFAULT_BPM)[1]


def total_bars(items: list[TrackLoop]) -> int:
    """Bars of the loops that play (skipped loops take no time)."""
    return sum(normalize_bars(loop.bars) for loop in items if _reason(loop.code) is None)


def track_seconds(items: list[TrackLoop], bpm: int) -> float:
    """Length of the track at `bpm` (without the reverb tail of a recording)."""
    return total_bars(items) * seconds_per_bar(bpm)


def length_note(items: list[TrackLoop], bpm: int) -> str | None:
    """A note if a recording of the track would be too long to master; None otherwise."""
    if track_seconds(items, bpm) <= MASTERING_LIMIT_S:
        return None
    return (
        f"The track is longer than {MASTERING_LIMIT_S // 60} minutes: you can play and record it, "
        "but the take cannot be mastered."
    )


def build_track_py(items: list[TrackLoop], bpm: int) -> str:
    """The track as a Renardo script: a header, Clock.bpm, one commented block per loop with its
    stop lines and code, and Clock.clear() at the end. Skipped loops are left out."""
    bar_s = seconds_per_bar(bpm)
    bars = total_bars(items)
    lines = [
        f"# Renardo track: {bpm} BPM, {bars} bars ({clock(bars * bar_s)})",
        "# Perform it in the Renardo editor: run each loop block at its start time, one after the",
        "# other (the stop lines first end the players of the loop before).",
        "",
        tempo.clock_line(bpm),
    ]
    previous = ""
    start = 0
    total = len(items)
    for position, loop in enumerate(items, start=1):
        if _reason(loop.code) is not None:
            continue
        length = normalize_bars(loop.bars)
        lines += [
            "",
            (f"# --- {_label(position, total, loop)} | bars {start + 1}-{start + length} | "
             f"{clock(start * bar_s)}-{clock((start + length) * bar_s)}"),
            *stop_lines(previous, loop.code),
            loop.code.rstrip("\n"),
        ]
        previous = loop.code
        start += length
    lines += ["", f"# --- End | {clock(start * bar_s)}", STOP_ALL]
    return "\n".join(lines) + "\n"
