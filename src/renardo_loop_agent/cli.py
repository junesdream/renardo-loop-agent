"""Terminal front end for the co-composer agent.

Run with: uv run python -m renardo_loop_agent.cli [--no-play] [--explanation {short,detailed}]
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from typing import Any

from langgraph.errors import GraphRecursionError
from langgraph.types import Command

from renardo_loop_agent.graph import initial_state
from renardo_loop_agent.llm import LLMConfigError
from renardo_loop_agent.prompts import EXPLANATION_LEVELS
from renardo_loop_agent.session import (
    RECURSION_LIMIT,  # noqa: F401  (re-exported for backwards compatibility)
    Event,
    confirm_value,
    create_session,
    feedback_value,
    final_state,
    run_until_interrupt,
    shorten,  # noqa: F401  (re-exported for backwards compatibility)
    shutdown,
    stop_playback,
)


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
    parser.add_argument("-v", "--verbose", action="store_true", help="show log messages")
    return parser.parse_args(argv)


def ask(prompt: str) -> str:
    """Ask until the user types something non-empty."""
    while True:
        answer = input(prompt).strip()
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


def answer_confirm(payload: dict[str, Any]) -> dict[str, Any]:
    """Show the proposal and return the resume value for the confirm interrupt."""
    print(f"\n{payload.get('explanation', '')}")
    if payload.get("next_idea"):
        print(f"Next idea: {payload['next_idea']}")
    print()
    print(payload.get("code", ""))
    print()
    choices = {"c": "copy", "r": "reject"}
    prompt = "[c]opy / [r]eject: "
    if payload.get("play_enabled"):
        choices["p"] = "play"
        prompt = "[p]lay / [c]opy / [r]eject: "

    while (key := input(prompt).strip().lower()[:1]) not in choices:
        pass
    decision = choices[key]
    if decision == "reject":
        return confirm_value("reject", input("Short comment: "))
    return confirm_value(decision)


def answer_feedback() -> dict[str, Any]:
    """Return the resume value for the feedback interrupt."""
    return feedback_value(ask("Feedback (or 'done'): "))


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


def main(argv: Sequence[str] | None = None) -> int:
    """Run one interactive composing session."""
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.ERROR)

    try:
        session = create_session(play_enabled=args.play, explanation=args.explanation)
    except LLMConfigError as exc:
        print(exc, file=sys.stderr)
        return 1

    try:
        graph_input: Any = initial_state(ask("What should we build? "), play_enabled=args.play)
        while True:
            _, payload = run_until_interrupt(session, graph_input, on_event=print_event)
            if payload is None:
                break
            graph_input = Command(resume=answer(payload))
        state = final_state(session)
        print_result(state)
        return 0 if state.get("status") == "done" else 1
    except GraphRecursionError:
        print("\nStatus: failed — too many steps without a result", file=sys.stderr)
        return 1
    except (KeyboardInterrupt, EOFError):
        print("\nStopping …")
        print(stop_playback())
        return 130
    finally:
        shutdown()


if __name__ == "__main__":
    sys.exit(main())
