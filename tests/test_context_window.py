"""Tests for the LLM context limit (Step 72): constant size over a long session, tool-call pairs
kept whole, the first request kept, the state untouched; LOOP_CONTEXT_MESSAGES parsing; the agent
node sends the limited history."""

from __future__ import annotations

import pytest
from helpers import GOOD_CODE, ScriptedModel, ai, call, submit
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from renardo_loop_agent.agent.context_window import limit_context
from renardo_loop_agent.agent.nodes.common import build_context
from renardo_loop_agent.agent.nodes.loop import make_agent
from renardo_loop_agent.core import settings
from renardo_loop_agent.memory import context as memory_context

FIRST = "hypnotic techno loop at 130 bpm"


def loop_turn(index: int) -> list[AnyMessage]:
    """One loop of a session (7 messages): request, two parallel tool calls with their results,
    submit_code with its result, the agent's answer."""
    search, lookup, code = call("search_sounds", query="kick"), call("lookup_style_info", style="hypnotic"), call("submit_code")
    return [
        HumanMessage(content=FIRST if index == 0 else f"change {index}"),
        ai(search, lookup),
        ToolMessage(content="sounds", tool_call_id=search["id"]),
        ToolMessage(content="style", tool_call_id=lookup["id"]),
        ai(code),
        ToolMessage(content="OK", tool_call_id=code["id"]),
        AIMessage(content=f"Loop {index} kept."),
    ]


def session(loops: int) -> list[AnyMessage]:
    return [message for index in range(loops) for message in loop_turn(index)]


def assert_pairs_whole(messages: list[AnyMessage]) -> None:
    """Every tool call has its results in the list and every result its call, before it."""
    seen_calls: set[str] = set()
    results: set[str] = set()
    for message in messages:
        if isinstance(message, AIMessage):
            seen_calls |= {tool_call["id"] for tool_call in message.tool_calls}
        if isinstance(message, ToolMessage):
            assert message.tool_call_id in seen_calls, "a tool result without its call"
            results.add(message.tool_call_id)
    assert seen_calls == results, "a tool call without its result"


def test_context_size_stays_constant_over_30_loops() -> None:
    sizes = {loops: len(limit_context(session(loops), 12)) for loops in range(1, 31)}
    assert all(size <= 12 + 1 for size in sizes.values())
    assert len({sizes[loops] for loops in range(3, 31)}) == 1  # The same from loop 3 to loop 30
    assert len(session(30)) == 210  # Without the limit: 210 messages


@pytest.mark.parametrize("limit", range(1, 25))
def test_tool_call_pairs_stay_whole_for_every_cut(limit: int) -> None:
    for loops in (2, 5, 30):
        assert_pairs_whole(limit_context(session(loops), limit))


def test_first_request_stays_first_and_the_latest_messages_follow() -> None:
    history = session(30)
    result = limit_context(history, 12)
    assert result[0].content == FIRST
    assert result[-1] is history[-1]
    assert [m.content for m in result if isinstance(m, HumanMessage)][-1] == "change 29"


def test_state_is_not_changed() -> None:
    history = session(30)
    before = list(history)
    limit_context(history, 12)
    assert history == before


def test_short_history_and_no_limit_send_everything() -> None:
    short = session(1)  # 7 messages
    assert limit_context(short, 12) == short
    history = session(30)
    assert limit_context(history, 0) == history


def test_first_request_inside_the_window_is_not_sent_twice() -> None:
    history = session(2)  # 14 messages
    result = limit_context(history, 13)
    assert [m.content for m in result].count(FIRST) <= 1


# ---------------------------------------------------------------- LOOP_CONTEXT_MESSAGES


@pytest.mark.parametrize(
    ("raw", "expected"),
    [(None, settings.DEFAULT_CONTEXT_MESSAGES), ("20", 20), ("0", 0), ("-3", 12), ("many", 12), (" 8 ", 8)],
)
def test_context_messages_from_the_environment(monkeypatch: pytest.MonkeyPatch, raw: str | None, expected: int) -> None:
    monkeypatch.setattr(settings, "load_dotenv", lambda *args, **kwargs: None)  # Not the real .env
    if raw is None:
        monkeypatch.delenv(settings.CONTEXT_ENV_VAR, raising=False)
    else:
        monkeypatch.setenv(settings.CONTEXT_ENV_VAR, raw)
    assert settings.context_messages() == expected


# ---------------------------------------------------------------- agent node


def sent_history(monkeypatch: pytest.MonkeyPatch, loops: int) -> list[AnyMessage]:
    """What the agent node sends for a loop-mode state after `loops` loops, mid-turn (a tool
    result came back), without system prompt and transient messages."""
    monkeypatch.setenv(settings.CONTEXT_ENV_VAR, "12")
    model = ScriptedModel(responses=[submit()])
    ctx = build_context(chat_model=model, memory=memory_context.LongTermMemory(enabled=False))
    search = call("search_sounds", query="hat")
    history = [*session(loops), HumanMessage(content="more hats"), ai(search), ToolMessage(content="hats", tool_call_id=search["id"])]
    state = {"messages": history, "code": GOOD_CODE, "opening_done": True, "reply_language": "en", "mode": "loop"}
    make_agent(ctx)(state, {"configurable": {"thread_id": "t"}})
    sent = model.received[-1]
    assert isinstance(sent[0], SystemMessage) and GOOD_CODE in str(sent[0].content)  # The current code
    return [message for message in sent[1:] if any(message is m for m in history)]


def test_agent_node_sends_the_same_amount_after_10_and_30_loops(monkeypatch: pytest.MonkeyPatch) -> None:
    after_10, after_30 = sent_history(monkeypatch, 10), sent_history(monkeypatch, 30)
    assert len(after_10) == len(after_30) <= 13
    assert after_30[0].content == FIRST
    assert after_30[-1].content == "hats"
    assert_pairs_whole(after_30)
