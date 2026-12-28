"""What part of the chat history goes along with an LLM call (Step 72).

Before, the agent node sent all of state["messages"] with every call, so each new loop of a
session cost more than the one before (30 loops: hundreds of messages, mostly old tool results).
limit_context() keeps the call small and the same size however long the session gets:

- the first request of the session (the first HumanMessage: what the user wants overall),
- the last `limit` messages (the current turn and the ones just before it).

The current code is not in the history at all: it is part of the system prompt
(prompts.effective_system_prompt), so it is always there. The state is not changed: the chat
history, the track, Keep and the long-term memory still see every message.

Tool calls stay whole. An AIMessage with tool_calls and its ToolMessages always follow each other
in the history, so the only way to cut a pair is to start the window on a ToolMessage; the window
then starts after those ToolMessages instead (one or two messages fewer, never an orphan result).
A tool call at the start of the window keeps its results, they come after it. Own function instead
of langchain's trim_messages: that one has no "keep the first request" and counts per call.

Used by the loop agent (loop and arrangement mode share it) and the planner (plan_messages).
"""

from __future__ import annotations

from collections.abc import Sequence

from langchain_core.messages import AnyMessage, HumanMessage, ToolMessage


def limit_context(messages: Sequence[AnyMessage], limit: int) -> list[AnyMessage]:
    """The first request plus the last `limit` messages of `messages`, without cutting a tool
    call from its results; all messages for limit <= 0 (no limit) or a short history."""
    history = list(messages)
    if limit <= 0 or len(history) <= limit:
        return history
    start = len(history) - limit
    while start < len(history) and isinstance(history[start], ToolMessage):
        start += 1  # Its tool call is outside the window: leave the results out too
    first = next((message for message in history[:start] if isinstance(message, HumanMessage)), None)
    return ([first] if first is not None else []) + history[start:]
