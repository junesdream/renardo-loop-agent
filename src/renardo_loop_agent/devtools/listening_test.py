"""Play the loops of docs/listening_test.md one after another, for the human listening test.

Usage:
    uv run python -m renardo_loop_agent.devtools.listening_test [--seconds 40] [--start L01]

Every "### Lxx · <case>" heading with its prompt and python code block is one loop. Per loop:
Clock.clear(), Clock.bpm = 130 if the loop does not set the tempo itself, the code guard
(check_code, security checks on, kick rule "free"; a loop that fails is skipped with the reason),
then the loop plays in the Renardo runtime (RenardoRunner, like the audition tool). It stops by
itself after --seconds (0: plays until you answer); [Enter] next, [r] replay, [q] quit at any
time. Clock.clear() at the end and on Ctrl+C. Ratings go into the markdown file by hand.

The loops are evaluation output (LLM code): they are played only through check_code, like
everything else the app plays. The key (which model wrote which loop) is printed nowhere.
"""

from __future__ import annotations

import argparse
import logging
import re
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from renardo_loop_agent.music import sc_server
from renardo_loop_agent.music.renardo_runner import RenardoRunner
from renardo_loop_agent.security.code_guard import check_code

logger = logging.getLogger(__name__)

DEFAULT_FILE = Path(__file__).resolve().parents[3] / "docs" / "listening_test.md"
DEFAULT_SECONDS = 40.0
DEFAULT_BPM = 130
STOP_CODE = "Clock.clear()"
KEYS_PROMPT = "[Enter] next / [r] replay / [q] quit: "

_HEADING = re.compile(r"^###\s+(L\d+)\s*·\s*`?([^`\n]+?)`?\s*$", re.MULTILINE)
_PROMPT = re.compile(r"^\*\*Prompt:\*\*\s*(.+?)\s*$", re.MULTILINE)
_CODE = re.compile(r"^```python\s*\n(.*?)^```", re.MULTILINE | re.DOTALL)
_SETS_BPM = re.compile(r"^\s*Clock\.bpm\s*=", re.MULTILINE)


@dataclass(frozen=True)
class ListeningLoop:
    """One loop of the listening test."""

    id: str  # "L03"
    case: str  # "deep_pad_bass"
    prompt: str
    code: str


class QuitSession(Exception):
    """The user pressed q."""


def parse_loops(text: str) -> list[ListeningLoop]:
    """Every "### Lxx · <case>" section with its prompt and first python code block, in file
    order. A section ends at the next heading of level 2 or 3; one without code is left out."""
    loops: list[ListeningLoop] = []
    headings = list(_HEADING.finditer(text))
    for index, heading in enumerate(headings):
        end = headings[index + 1].start() if index + 1 < len(headings) else len(text)
        next_section = re.search(r"^##\s", text[heading.end() : end], re.MULTILINE)
        if next_section is not None:
            end = heading.end() + next_section.start()
        body = text[heading.end() : end]
        code = _CODE.search(body)
        if code is None:
            logger.warning("%s has no python code block, skipped", heading.group(1))
            continue
        prompt = _PROMPT.search(body)
        loops.append(
            ListeningLoop(
                id=heading.group(1),
                case=heading.group(2).strip(),
                prompt=prompt.group(1) if prompt else "",
                code=code.group(1).strip(),
            )
        )
    return loops


def with_bpm(code: str, bpm: int = DEFAULT_BPM) -> str:
    """The code with "Clock.bpm = <bpm>" in front, unless it sets Clock.bpm itself."""
    if _SETS_BPM.search(code):
        return code
    return f"Clock.bpm = {bpm}\n{code}"


def guard_error(loop: ListeningLoop) -> str | None:
    """Why the code guard rejects the loop (None: it may play). Security checks are always on;
    kick rule "free", because the listening test judges loops as they are."""
    result = check_code(loop.code, kick_rule="free")
    return None if result.ok else result.to_feedback()


def select_from(loops: list[ListeningLoop], start: str | None) -> list[ListeningLoop]:
    """The loops from `start` on (e.g. "L04"; case-insensitive). ValueError if it is unknown."""
    if not start:
        return loops
    ids = [loop.id.upper() for loop in loops]
    if start.upper() not in ids:
        raise ValueError(f"Unknown loop {start!r}; the file has {', '.join(ids)}")
    return loops[ids.index(start.upper()) :]


class Player:
    """Sends code to the runner from the main thread and from the auto-stop timer (one lock)."""

    def __init__(self, runner: Any, timer_factory: Callable[..., Any] = threading.Timer) -> None:
        self.runner = runner
        self._timer_factory = timer_factory
        self._lock = threading.Lock()
        self._timer: Any = None

    def send(self, code: str) -> Any:
        with self._lock:
            return self.runner.send(code)

    def stop(self) -> None:
        self.cancel_timer()
        self.send(STOP_CODE)

    def cancel_timer(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None

    def _auto_stop(self, seconds: float) -> None:
        self.send(STOP_CODE)
        print(f"\n  (stopped after {seconds:g} s) {KEYS_PROMPT}", end="", flush=True)

    def play(self, loop: ListeningLoop, seconds: float) -> str | None:
        """Clock.clear(), then the loop with its tempo; the auto-stop starts. Returns Renardo's
        error text, or None if it plays."""
        self.stop()
        result = self.send(with_bpm(loop.code))
        if not result.ok:
            self.send(STOP_CODE)
            return result.stderr.strip() or "Renardo reported an error"
        if seconds > 0:
            self._timer = self._timer_factory(seconds, self._auto_stop, args=(seconds,))
            self._timer.daemon = True
            self._timer.start()
        return None


def ask(read: Callable[[str], str] = input) -> str:
    """'next', 'replay' or 'quit' (EOF counts as quit)."""
    while True:
        try:
            answer = read(KEYS_PROMPT).strip().lower()
        except EOFError:
            return "quit"
        if answer == "":
            return "next"
        if answer == "r":
            return "replay"
        if answer == "q":
            return "quit"
        print("  please press Enter, r or q")


def run_session(
    loops: list[ListeningLoop],
    player: Player,
    seconds: float,
    read: Callable[[str], str] = input,
) -> dict[str, str]:
    """Play the loops in order; returns {loop id: "played" | "skipped: <reason>" | "error: ..."}.
    Raises QuitSession on q (the music is stopped first)."""
    outcome: dict[str, str] = {}
    for number, loop in enumerate(loops, start=1):
        print(f"\n=== {loop.id} · {loop.case} ({number}/{len(loops)}) ===")
        if loop.prompt:
            print(f"  Prompt: {loop.prompt}")
        reason = guard_error(loop)
        if reason is not None:
            print(f"  skipped: the code guard rejects it:\n  {reason}")
            outcome[loop.id] = f"skipped: {reason}"
            continue
        while True:
            error = player.play(loop, seconds)
            if error is not None:
                print(f"  Renardo error:\n  {error}")
                outcome[loop.id] = f"error: {error}"
            else:
                tempo = "" if _SETS_BPM.search(loop.code) else f", Clock.bpm = {DEFAULT_BPM}"
                until = f"for {seconds:g} s" if seconds > 0 else "until you answer"
                print(f"  playing {until}{tempo} ...")
                outcome[loop.id] = "played"
            answer = ask(read)
            player.stop()
            if answer == "quit":
                raise QuitSession
            if answer == "next":
                break
    return outcome


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Play the loops of the listening test one by one.")
    parser.add_argument(
        "--seconds",
        type=float,
        default=DEFAULT_SECONDS,
        help=f"stop each loop after N seconds (default {DEFAULT_SECONDS:g}; 0: play until you answer)",
    )
    parser.add_argument("--start", default=None, help="start at this loop, e.g. L04")
    parser.add_argument("--file", type=Path, default=DEFAULT_FILE, help="the listening test markdown file")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the listening test; returns the exit code."""
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    args = parse_args(argv)
    try:
        loops = select_from(parse_loops(args.file.read_text(encoding="utf-8")), args.start)
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}")
        return 2
    if not loops:
        print(f"No loops found in {args.file}.")
        return 2
    if not sc_server.server_running():
        print(sc_server.SERVER_NOT_RUNNING)
        return 1
    print(f"{len(loops)} loops from {args.file.name}. Same volume for every loop; rate them in the file.")

    try:
        with RenardoRunner() as runner:
            player = Player(runner)
            try:
                outcome = run_session(loops, player, args.seconds)
            except (QuitSession, KeyboardInterrupt):
                print("\nStopped.")
                outcome = {}
            finally:
                player.stop()  # Clock.clear() at the end, on q and on Ctrl+C
    except RuntimeError as exc:  # Runtime did not start (e.g. SuperCollider / Renardo.start missing)
        print(f"Renardo runtime problem: {exc}")
        return 1
    skipped = [loop_id for loop_id, text in outcome.items() if not text.startswith("played")]
    if skipped:
        print(f"Not played: {', '.join(skipped)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
