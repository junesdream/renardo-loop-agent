"""Terminal front end for the co-composer agent.

Run with: uv run python -m renardo_loop_agent.cli [--no-play] [--explanation {short,detailed}]
Arrangement: uv run python -m renardo_loop_agent.cli --arrange STYLE MINUTES [--bpm BPM] [--no-play]
"""

from __future__ import annotations

import argparse
import io
import logging
import select
import sys
import time
from collections.abc import Callable, Sequence
from typing import Any

from langgraph.errors import GraphRecursionError
from langgraph.types import Command
from pydantic import ValidationError

from renardo_loop_agent.agent.graph import initial_state
from renardo_loop_agent.agent.player_notes import notes_text, status_lines
from renardo_loop_agent.agent.prompts import EXPLANATION_LEVELS
from renardo_loop_agent.agent.session import (
    RECURSION_LIMIT,  # noqa: F401  (re-exported for backwards compatibility)
    Event,
    Session,
    arrangement_progress,
    confirm_value,
    create_session,
    feedback_value,
    final_state,
    plan_approve,
    plan_reject,
    retry_section,
    run_until_interrupt,
    set_seed,
    shorten,  # noqa: F401  (re-exported for backwards compatibility)
    shutdown,
    start_arrangement,
    stop_playback,
)
from renardo_loop_agent.agent.state import ARRANGEMENT_DONE, SECTION_FAILED
from renardo_loop_agent.core.auth import AuthError, validate_username
from renardo_loop_agent.core.llm import LLMConfigError
from renardo_loop_agent.core.rate_limit import RateLimitExceededError
from renardo_loop_agent.core.usage import BudgetExceededError
from renardo_loop_agent.memory.db import DEFAULT_USER
from renardo_loop_agent.music import autoplay, recording
from renardo_loop_agent.music.export import save_arrangement
from renardo_loop_agent.music.tempo import with_tempo
from renardo_loop_agent.rag.sound_library import STYLES


def user_name(value: str) -> str:
    """argparse type for --user: the auth.py rules (3-32 characters, a-z 0-9 _ -), lowercased."""
    try:
        return validate_username(value)
    except AuthError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Compose techno loops with Renardo and an LLM agent.")
    parser.add_argument(
        "--no-play",
        dest="play",
        action="store_false",
        help="copy-only mode: never send code to Renardo",
    )
    parser.add_argument(
        "--explanation",
        choices=EXPLANATION_LEVELS,
        default="short",
        help="how much the agent explains its code (default: short)",
    )
    parser.add_argument(
        "--arrange",
        nargs=2,
        metavar=("STYLE", "MINUTES"),
        help=f"plan and build a whole track section by section (styles: {', '.join(STYLES)}; 3-10 minutes)",
    )
    parser.add_argument("--bpm", type=int, help="tempo for --arrange (default: the style's tempo)")
    parser.add_argument("--seed", type=int, help="seed for the random choices (reproducible runs)")
    parser.add_argument(
        "--user",
        type=user_name,
        default=DEFAULT_USER,
        metavar="NAME",
        help=f"whose memory and sessions to use (default: {DEFAULT_USER}, the data from before login)",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="show log messages")
    args = parser.parse_args(argv)
    if args.bpm is not None and args.arrange is None:
        parser.error("--bpm needs --arrange")
    if args.arrange is not None:
        try:
            args.arrange = (args.arrange[0], float(args.arrange[1]))
        except ValueError:
            parser.error(f"MINUTES must be a number, got {args.arrange[1]!r}")
    return args


QUIT_KEY = "q"
COMMENT_PROMPT = "Short comment (q = quit): "


class QuitRequested(Exception):
    """The user typed q at a prompt: stop (in an arrangement after offering the export)."""


def read(prompt: str) -> str:
    """One answer; exactly 'q' quits (raises QuitRequested)."""
    answer = input(prompt).strip()
    if answer.lower() == QUIT_KEY:
        raise QuitRequested
    return answer


def choose(prompt: str, keys: Sequence[str]) -> str:
    """Ask until the first letter is one of `keys`; q always quits."""
    while True:
        key = input(prompt).strip().lower()[:1]
        if key == QUIT_KEY:
            raise QuitRequested
        if key in keys:
            return key


def ask(prompt: str) -> str:
    """Ask until the user types something non-empty; q quits."""
    while True:
        answer = read(prompt)
        if answer:
            return answer


def print_event(event: Event) -> None:
    """Print one event in the terminal format."""
    if event.kind == "tool_call":
        print(f"→ {event.text}")
    elif event.kind == "tool_result":
        print(f"  ← {event.text}")
    elif event.kind == "reply":
        print(f"\n{event.text}\n")
    elif event.kind == "error":
        print(f"  ✗ {event.node}: {event.text}")
    elif event.kind in ("info", "notice"):
        print(f"\n{event.text}")


def answer_confirm(payload: dict[str, Any], arrange: bool = False) -> dict[str, Any]:
    """Show the proposal and return the resume value for the confirm interrupt.

    In arrangement mode the choices are play / keep / reject (keep accepts the section); play is
    only a preview, so after it the same proposal comes back ("played") and only the choices are
    shown again.
    """
    if payload.get("played"):
        print("\nPlaying this section. Keep it, reject it or play it again.")
    else:
        print(f"\n{payload.get('explanation', '')}")
        notes = notes_text(payload.get("player_notes"))
        if notes:  # Step 54: one line per new or changed player, plus its code part
            print(notes)
        for line in status_lines(payload):  # Steps 55-56: own lines, not part of the explanation
            print(line)
        if payload.get("next_idea") and not arrange:  # Arrangement: the plan says what comes next
            print(f"Next idea: {payload['next_idea']}")
        print()
        print(with_tempo(str(payload.get("code", "")), payload.get("tempo")))  # Step 58: tempo on top
        print()
    if payload.get("play_error"):
        print(f"  ✗ {payload['play_error']}")
    accept_key, accept = ("k", "keep") if arrange else ("c", "copy")
    choices = {accept_key: accept, "r": "reject"}
    prompt = f"[{accept_key}]{accept[1:]} / [r]eject / [q]uit: "
    if payload.get("play_enabled"):
        choices["p"] = "play"
        prompt = f"[p]lay / {prompt}"

    decision = choices[choose(prompt, list(choices))]
    if decision == "reject":
        return confirm_value("reject", read(COMMENT_PROMPT))
    return confirm_value(decision)


def answer_feedback() -> dict[str, Any]:
    """Return the resume value for the feedback interrupt."""
    return feedback_value(ask("Feedback (or 'done', q = quit): "))


def answer(payload: dict[str, Any]) -> dict[str, Any]:
    """Ask the user and build the resume value for an interrupt payload."""
    if payload.get("type") == "confirm":
        return answer_confirm(payload)
    if payload.get("type") == "feedback":
        return answer_feedback()
    raise ValueError(f"Unknown interrupt type: {payload.get('type')!r}")


def print_result(state: dict[str, Any]) -> None:
    """Print the final status."""
    status = state.get("status", "unknown")
    if status == "failed":
        print(f"\nStatus: failed — {state.get('last_error') or 'unknown error'}")
    else:
        print(f"\nStatus: {status}")


# ---------------------------------------------------------------- arrangement


def clock(seconds: float) -> str:
    """92.3 -> '1:32'."""
    total = round(seconds)
    return f"{total // 60}:{total % 60:02d}"


def print_plan(payload: dict[str, Any]) -> None:
    """The plan as a table (section | bars | time | layers | kick_rule), then the explanation."""
    plan = payload.get("plan") or {}
    rows = [("Section", "Bars", "Time", "Layers", "kick_rule")]
    for section, timing in zip(plan.get("sections") or [], payload.get("timing") or [], strict=False):
        start, end = timing["start_s"], timing["start_s"] + timing["duration_s"]
        rows.append(
            (
                f"{timing['index']}. {section['name']}",
                f"{timing['start_bar']}-{timing['end_bar']}",
                f"{clock(start)}-{clock(end)}",
                ", ".join(section.get("layers") or []),
                str(section.get("kick_rule", "four_on_floor")),
            )
        )
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    print(f"\nPlan: {plan.get('style')}, {plan.get('minutes'):g} min, {plan.get('bpm')} BPM\n")
    for number, row in enumerate(rows):
        print("  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)).rstrip())
        if number == 0:
            print("  ".join("-" * width for width in widths))
    if payload.get("explanation"):
        print(f"\n{payload['explanation']}")
    for error in payload.get("errors") or []:
        print(f"  ✗ {error}")


def answer_plan(payload: dict[str, Any]) -> Command:
    """Show the plan; a = approve, r = reject with comment, q = quit. Edit is UI only."""
    print_plan(payload)
    if choose("\n[a]pprove / [r]eject / [q]uit: ", ("a", "r")) == "r":
        return plan_reject(read(COMMENT_PROMPT))
    return plan_approve()


def answer_section_feedback() -> dict[str, Any]:
    """Feedback prompt in an arrangement (after a reply without a proposal): any text, also
    'done', is a comment for the current section; q quits."""
    return {"feedback": ask("Feedback for this section (q = quit): ")}


def answer_section_failed(payload: dict[str, Any]) -> Command:
    """A section failed: show the error; r = retry (optional short comment), q = quit."""
    print(f"\nSection {payload.get('section', '?')} failed: {payload.get('error') or 'unknown error'}")
    choose("[r]etry / [q]uit: ", ("r",))
    return retry_section(read("Short comment (optional, q = quit): ") or None)


def section_header(current: dict[str, Any]) -> str:
    """'Section 2/6 – build – bars 25–56 – 0:44–1:43'."""
    return (
        f"Section {current['number']}/{current['total']} – {current['name']} – "
        f"bars {current['start_bar']}–{current['end_bar']} – "
        f"{clock(current['start_s'])}–{clock(current['end_s'])}"
    )


def print_summary(progress: dict[str, Any]) -> None:
    """All accepted sections with their timing and code."""
    plan = progress.get("plan") or {}
    sections = plan.get("sections") or []
    print(f"\n=== Arrangement: {plan.get('style')}, {plan.get('minutes'):g} min, {plan.get('bpm')} BPM ===")
    for timing, section, code in zip(progress.get("timing") or [], sections, progress.get("section_codes") or [], strict=False):
        start, end = timing["start_s"], timing["start_s"] + timing["duration_s"]
        print(
            f"\n# Section {timing['index']}/{len(sections)} – {section['name']} – "
            f"bars {timing['start_bar']}–{timing['end_bar']} – {clock(start)}–{clock(end)} – "
            f"kick: {section.get('kick_rule', 'four_on_floor')}"
        )
        print(code)


def run_turn(session: Session, graph_input: Any) -> tuple[list[Any], dict[str, Any] | None]:
    """run_until_interrupt with the rate limit (Step 47): over the limit, print the message,
    wait the given seconds (Ctrl+C stops) and send the same turn again. Nothing reaches the LLM
    while waiting."""
    while True:
        try:
            return run_until_interrupt(session, graph_input, on_event=print_event)
        except RateLimitExceededError as exc:
            print(f"\n{exc}")
            time.sleep(exc.retry_after)


def run_arrangement(session: Session, style: str, minutes: float, bpm: int | None, play: bool) -> int:
    """Plan (approve / reject / quit), then build section by section; 0 when all are done."""
    while True:
        try:
            _, payload = start_arrangement(session, style, minutes, bpm=bpm, play_enabled=play, on_event=print_event)
            break
        except ValidationError as exc:
            print(f"Invalid arrangement request: {exc.errors()[0]['msg']}", file=sys.stderr)
            return 2
        except RateLimitExceededError as exc:  # Same as run_turn: wait, then plan again
            print(f"\n{exc}")
            time.sleep(exc.retry_after)
    try:
        while payload is not None:
            graph_input: Any
            if payload.get("type") == "plan":
                graph_input = answer_plan(payload)
            elif payload.get("type") == "confirm":
                state = session.graph.get_state(session.config).values
                progress = arrangement_progress(state)
                if progress and progress["current"]:
                    print(f"\n=== {section_header(progress['current'])} ===")
                graph_input = Command(resume=answer_confirm(payload, arrange=True))
            elif payload.get("type") == SECTION_FAILED:
                graph_input = answer_section_failed(payload)
            elif payload.get("type") == "feedback":
                graph_input = Command(resume=answer_section_feedback())
            else:
                graph_input = Command(resume=answer(payload))
            _, payload = run_turn(session, graph_input)
    except QuitRequested:
        stop_playback()  # Silence first, the export prompt may wait
        state = session.graph.get_state(session.config).values
        if any(state.get("section_codes") or []):
            offer_export(state)  # At least one section is done
        print("\nArrangement cancelled.")
        return 0

    state = session.graph.get_state(session.config).values
    progress = arrangement_progress(state)
    done = state.get("status") == ARRANGEMENT_DONE
    if progress is not None and done:
        print_summary(progress)
    print_result(final_state(session))
    if done:
        offer_export(state)
    return 0 if done else 1


PERFORM_PROMPT = "\n[a]uto-play / [r]ecord / [e]xport / [q]uit: "


def offer_export(state: dict[str, Any]) -> None:
    """The menu after an arrangement (or before quitting one): auto-play, record, export, until
    q. Auto-play and recording stop with Ctrl+C or q + Enter."""
    while True:
        key = input(PERFORM_PROMPT).strip().lower()[:1]
        if key == "q":
            return
        if key == "a":
            auto_play(state)
        elif key == "r":
            record(state)
        elif key == "e":
            export(state)


def export(state: dict[str, Any]) -> None:
    """Write the arrangement as .json and .py (outputs/arrangements)."""
    try:
        json_path, py_path = save_arrangement(state)
    except (OSError, ValueError) as exc:
        print(f"Export failed: {exc}", file=sys.stderr)
        return
    print(f"Exported:\n  {json_path}\n  {py_path}")


def _quit_typed(timeout: float) -> bool:
    """True if 'q' + Enter was typed within `timeout` seconds; without a usable stdin it only waits."""
    try:
        ready, _, _ = select.select([sys.stdin], [], [], timeout)
    except (OSError, ValueError, io.UnsupportedOperation):  # e.g. stdin replaced in tests
        time.sleep(timeout)
        return False
    return bool(ready) and sys.stdin.readline().strip().lower() == QUIT_KEY


def wait_until_done(is_done: Callable[[], bool], cancel: Callable[[], None], poll: float = 0.5) -> None:
    """Wait for auto-play / a recording; Ctrl+C or q + Enter cancels it cleanly."""
    try:
        while not is_done():
            if _quit_typed(poll):
                cancel()
                return
    except KeyboardInterrupt:
        cancel()


def print_skipped(state: dict[str, Any]) -> None:
    for note in autoplay.skipped_sections(state):
        print(f"  ! {note}")


def auto_play(state: dict[str, Any]) -> None:
    """Play the finished sections at their start times."""
    print_skipped(state)
    player = autoplay.player
    error = player.start(autoplay.build_cues(state))
    if error is not None:
        print(error)
        return
    print("Auto-play running. Stop with Ctrl+C or q + Enter.")
    wait_until_done(lambda: not player.running, player.cancel)
    player.wait()
    status = player.status()
    print("Auto-play stopped." if status.cancelled else "Auto-play finished.")
    if status.error:
        print(f"  ✗ {status.error}")


def record(state: dict[str, Any]) -> None:
    """Record the arrangement while it auto-plays; prints the files (WAV + MP3 or M4A)."""
    print_skipped(state)
    try:
        rec = recording.record_arrangement(state)
    except recording.RecordingError as exc:
        print(f"Recording failed: {exc}")
        return
    print(f"Recording to {rec.path.parent}. Stop with Ctrl+C or q + Enter (the part so far is kept).")
    wait_until_done(rec.done.is_set, rec.cancel)
    result = rec.wait()
    if result is None:
        return
    for warning in result.warnings:
        print(f"  ! {warning}")
    if result.error:
        print(f"  ✗ {result.error}")
    if result.files:
        print("Recorded" + (" (stopped early)" if result.cancelled else "") + ":")
        for path in result.files:
            print(f"  {path}")


# ---------------------------------------------------------------- main


def main(argv: Sequence[str] | None = None) -> int:
    """Run one interactive composing session."""
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.ERROR)

    if args.seed is not None:
        set_seed(args.seed)
    try:
        session = create_session(play_enabled=args.play, explanation=args.explanation, user_id=args.user)
    except LLMConfigError as exc:
        print(exc, file=sys.stderr)
        return 1

    try:
        if args.arrange is not None:
            style, minutes = args.arrange
            return run_arrangement(session, style, minutes, args.bpm, args.play)
        try:
            graph_input: Any = initial_state(ask("What should we build? (q = quit) "), play_enabled=args.play)
            while True:
                _, payload = run_turn(session, graph_input)
                if payload is None:
                    break
                graph_input = Command(resume=answer(payload))
        except QuitRequested:
            stop_playback()
            print("\nQuit.")
            return 0
        state = final_state(session)
        print_result(state)
        return 0 if state.get("status") == "done" else 1
    except GraphRecursionError:
        print("\nStatus: failed — too many steps without a result", file=sys.stderr)
        return 1
    except BudgetExceededError as exc:  # MAX_SESSION_COST_USD reached: no further LLM calls
        stop_playback()
        print(f"\n{exc}", file=sys.stderr)
        return 1
    except (KeyboardInterrupt, EOFError):
        print("\nStopping …")
        print(stop_playback())
        return 130
    finally:
        shutdown()


if __name__ == "__main__":
    sys.exit(main())
