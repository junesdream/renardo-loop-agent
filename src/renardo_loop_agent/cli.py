"""Terminal front end for the co-composer agent.

Run with: uv run python -m renardo_loop_agent.cli [--no-play]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import uuid
from collections.abc import Sequence
from typing import Any

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError
from langgraph.types import Command

from renardo_loop_agent.graph import REPLY_TOOL_NAME, build_graph, initial_state
from renardo_loop_agent.llm import LLMConfigError
from renardo_loop_agent.tools import TOOL_REGISTRY, runner_provider

RECURSION_LIMIT = 50  # Upper bound for search/agent loops in one turn
ARGS_CHARS = 120
RESULT_CHARS = 200
DONE_WORDS = {"done"}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Compose techno loops with Renardo and an LLM agent.")
    parser.add_argument(
        "--no-play",
        dest="play",
        action="store_false",
        help="copy-only mode: never send code to Renardo",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="show log messages")
    return parser.parse_args(argv)


def shorten(text: str, limit: int) -> str:
    """One line, at most `limit` characters."""
    flat = " ".join(str(text).split())
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


def ask(prompt: str) -> str:
    """Ask until the user types something non-empty."""
    while True:
        answer = input(prompt).strip()
        if answer:
            return answer


def print_update(node: str, update: dict[str, Any] | None) -> None:
    """Print tool calls, tool results and errors from one graph step."""
    if not update:
        return
    for message in update.get("messages", []):
        if isinstance(message, AIMessage):
            for call in message.tool_calls:
                if call["name"] == REPLY_TOOL_NAME:
                    continue  # The reply itself is printed below
                args = json.dumps(call["args"], ensure_ascii=False)
                print(f"→ {call['name']}({shorten(args, ARGS_CHARS)})")
        elif isinstance(message, ToolMessage) and node == "tools":
            print(f"  ← {shorten(str(message.content), RESULT_CHARS)}")
    if node == "reply" and update.get("reply"):
        print(f"\n{update['reply']}\n")
    if update.get("last_error") and node in {"validate", "play", "remind"}:
        print(f"  ✗ {node}: {shorten(update['last_error'], RESULT_CHARS)}")


def run_until_interrupt(graph: Any, graph_input: Any, config: dict[str, Any]) -> dict[str, Any] | None:
    """Stream the graph; return the interrupt payload, or None when the graph has ended."""
    for chunk in graph.stream(graph_input, config, stream_mode="updates"):
        for node, update in chunk.items():
            if node == "__interrupt__":
                return update[0].value
            print_update(node, update)
    return None


def answer_confirm(payload: dict[str, Any]) -> dict[str, Any]:
    """Show the proposal and return the resume value for the confirm interrupt."""
    print(f"\n{payload.get('explanation', '')}\n")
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
        return {"decision": "reject", "comment": input("Short comment: ").strip()}
    return {"decision": decision}


def answer_feedback() -> dict[str, Any]:
    """Return the resume value for the feedback interrupt."""
    text = ask("Feedback (or 'done'): ")
    if text.lower() in DONE_WORDS:
        return {"done": True}
    return {"feedback": text}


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

    enabled = None if args.play else set(TOOL_REGISTRY) - {"play_code"}
    try:
        graph = build_graph(enabled_tools=enabled, checkpointer=InMemorySaver())
    except LLMConfigError as exc:
        print(exc, file=sys.stderr)
        return 1

    config = {"configurable": {"thread_id": str(uuid.uuid4())}, "recursion_limit": RECURSION_LIMIT}
    try:
        graph_input: Any = initial_state(ask("What should we build? "), play_enabled=args.play)
        while (payload := run_until_interrupt(graph, graph_input, config)) is not None:
            graph_input = Command(resume=answer(payload))
        state = graph.get_state(config).values
        print_result(state)
        return 0 if state.get("status") == "done" else 1
    except GraphRecursionError:
        print("\nStatus: failed — too many steps without a result", file=sys.stderr)
        return 1
    except (KeyboardInterrupt, EOFError):
        print("\nStopping …")
        print(TOOL_REGISTRY["stop_playback"].invoke({}))
        return 130
    finally:
        runner = runner_provider.peek()
        if runner is not None and runner.is_running:
            runner.stop()


if __name__ == "__main__":
    sys.exit(main())
