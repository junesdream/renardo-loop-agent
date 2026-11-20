"""Interactive CLI to listen to and rate snippets from the sound library.

Usage:
    uv run python -m renardo_loop_agent.devtools.audition [--style hypnotic] [--seconds 10]

Without --seconds a snippet plays until you answer (rate, drop, replay or quit); with
--seconds N it stops after N seconds (full_loop: 2 * N) and then waits for your answer.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

from renardo_loop_agent.music.renardo_runner import RenardoRunner
from renardo_loop_agent.rag.sound_library import STYLES, SoundSnippet, load_library

logger = logging.getLogger(__name__)

PROMPT = "[1-5] rate & keep / d drop / c comment / r replay / q quit: "
COMMENT_PROMPT = "Comment (optional, Enter to skip): "
FINAL_STATUSES = {"keep", "drop"}  # Errors are retried on the next run
STOP_CODE = "Clock.clear()"

Results = dict[str, dict[str, Any]]


class QuitSession(Exception):
    """Raised when the user asks to quit."""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Listen to and rate sound library snippets.")
    parser.add_argument("--style", choices=STYLES, help="only audition this style")
    parser.add_argument(
        "--seconds",
        type=float,
        default=None,
        help="stop each snippet after N seconds (full_loop gets double); default: play until you answer",
    )
    parser.add_argument("--file", type=Path, default=Path("data/sound_library.jsonl"))
    parser.add_argument("--results", type=Path, default=Path("data/audition_results.json"))
    return parser.parse_args(argv)


def load_results(path: Path) -> Results:
    """Load earlier results, or return an empty dict if there are none."""
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def save_results(path: Path, results: Results) -> None:
    """Write results to disk via a temp file so a crash cannot corrupt them."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def play(runner: RenardoRunner, snippet: SoundSnippet, seconds: float | None) -> dict[str, Any] | None:
    """Play a snippet; return an error result if Renardo rejected it.

    With `seconds` it stops after that time (full_loop: double). With None it keeps playing:
    audition() stops it once the user answers.
    """
    if snippet.bpm is not None:
        runner.send(f"Clock.bpm = {snippet.bpm}")

    result = runner.send(snippet.code)
    if not result.ok:
        logger.error("Snippet %s failed:\n%s", snippet.id, result.stderr)
        runner.send(STOP_CODE)
        return {"status": "error", "stderr": result.stderr}

    if seconds is None:
        print("  playing until you answer ...")
        return None
    duration = seconds * 2 if snippet.instrument == "full_loop" else seconds
    print(f"  playing for {duration:g} s ...")
    time.sleep(duration)
    runner.send(STOP_CODE)
    return None


def ask() -> str:
    """Ask for a rating or command until the answer is valid."""
    while True:
        try:
            answer = input(PROMPT).strip().lower()
        except EOFError:
            return "q"
        if answer in {"1", "2", "3", "4", "5", "d", "c", "r", "q"}:
            return answer
        print("  please enter 1-5, d, c, r or q")


def ask_comment() -> str:
    """Ask for an optional free-text comment; empty if skipped."""
    try:
        return input(COMMENT_PROMPT).strip()
    except EOFError:
        return ""


def audition(runner: RenardoRunner, snippet: SoundSnippet, seconds: float | None) -> dict[str, Any]:
    """Play one snippet until the user rates or drops it (r plays it again the same way)."""
    print(f"\n=== {snippet.id} ({snippet.instrument}, bpm {snippet.bpm}) ===")
    print(f"  {snippet.description}")
    comment = ""

    while True:
        error = play(runner, snippet, seconds)
        if error is not None:
            print("  -> error, recorded automatically")
            return error

        answer = ask()
        # "c" edits the comment and asks again without replaying
        while answer == "c":
            if comment:
                print(f"  current comment: {comment}")
            comment = ask_comment() or comment
            answer = ask()

        if seconds is None:
            runner.send(STOP_CODE)  # Unlimited: it played while you listened, stop it now

        if answer == "q":
            raise QuitSession
        if answer == "r":
            continue

        result: dict[str, Any] = (
            {"status": "drop"} if answer == "d" else {"status": "keep", "rating": int(answer)}
        )
        # A comment entered now replaces one given earlier via "c"
        comment = ask_comment() or comment
        if comment:
            result["comment"] = comment
        return result


def print_summary(results: Results, snippets: list[SoundSnippet]) -> None:
    """Print how many of the selected snippets were kept, dropped or failed."""
    statuses = [results[s.id]["status"] for s in snippets if s.id in results]
    print("\n--- Summary ---")
    print(f"kept:    {statuses.count('keep')}")
    print(f"dropped: {statuses.count('drop')}")
    print(f"errors:  {statuses.count('error')}")
    print(f"open:    {len(snippets) - len(statuses)}")


def main(argv: list[str] | None = None) -> None:
    """Run an audition session."""
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    args = parse_args(argv)

    snippets = load_library(args.file)
    if args.style:
        snippets = [s for s in snippets if s.style == args.style]

    results = load_results(args.results)
    todo = [s for s in snippets if results.get(s.id, {}).get("status") not in FINAL_STATUSES]
    print(f"{len(snippets)} snippets selected, {len(todo)} still to audition.")

    if todo:
        try:
            with RenardoRunner() as runner:
                for snippet in todo:
                    results[snippet.id] = audition(runner, snippet, args.seconds)
                    save_results(args.results, results)
        except (QuitSession, KeyboardInterrupt):
            print("\nQuitting, results saved.")
        except RuntimeError:
            logger.exception("Renardo runtime problem, results saved so far")

    print_summary(results, snippets)


if __name__ == "__main__":
    main()
