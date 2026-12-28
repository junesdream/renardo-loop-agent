"""LangGraph co-composer agent: the map of the workflow (nodes, edges, routing).

Two modes, chosen at START by state["mode"]:
- loop: agent -> tools / validate -> hitl -> play -> feedback (one loop, improved by feedback).
- arrange (plan-and-execute): planner -> plan_check -> plan_hitl, then next_section builds
  the approved plan section by section with the same agent -> validate -> hitl loop.

The nodes live in agent/nodes/ (loop, validate, hitl, planner, arrangement), the state and its
constants in agent/state.py. Node names are part of every checkpoint and LangSmith run name:
never rename them.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode

from renardo_loop_agent.agent import prompts
from renardo_loop_agent.agent.language import AUTO_LANGUAGE
from renardo_loop_agent.agent.nodes.arrangement import next_section, section_failed
from renardo_loop_agent.agent.nodes.common import build_context, last_ai_message
from renardo_loop_agent.agent.nodes.hitl import feedback, make_hitl, play
from renardo_loop_agent.agent.nodes.loop import make_agent, remind, reply
from renardo_loop_agent.agent.nodes.planner import (
    last_plan_ai_message,
    make_planner,
    plan_check,
    plan_hitl,
    plan_retry,
    plan_rounds,
)
from renardo_loop_agent.agent.nodes.validate import make_validate
from renardo_loop_agent.agent.state import (
    ARRANGEMENT_DONE,
    AWAITING_PLAN,
    MAX_PLAN_TOOL_ROUNDS,
    PLAN_APPROVED,
    PLAN_TOOL_NAME,
    REPLY_TOOL_NAME,
    SECTION_FAILED,
    SUBMIT_TOOL_NAME,
    AgentState,
    initial_arrange_state,
    initial_state,
    is_arrange,
)
from renardo_loop_agent.core.usage import UsageTracker
from renardo_loop_agent.memory import context as memory_context
from renardo_loop_agent.memory.db import DEFAULT_USER

# initial_state / initial_arrange_state are re-exported: callers build a session from graph.py
__all__ = ["build_graph", "initial_arrange_state", "initial_state"]


# ---------------------------------------------------------------- routing
def route_after_agent(state: AgentState) -> str:
    message = last_ai_message(state)
    if message is None or not message.tool_calls:
        return "remind"
    names = {call["name"] for call in message.tool_calls}
    if SUBMIT_TOOL_NAME in names:
        return "validate"  # A code change wins over a plain reply
    if REPLY_TOOL_NAME in names:
        return "reply"
    return "tools"


def route_after_reply(state: AgentState) -> str:
    if state.get("last_error") and state.get("status") in ("running", "failed", SECTION_FAILED):
        return route_retry(state, "agent")  # Invalid reply_only arguments (Step 49): retry or stop
    return "hitl" if state.get("status") == "awaiting_confirmation" else "feedback"


def route_retry(state: AgentState, success: str) -> str:
    if state.get("status") == "failed":
        return END
    if state.get("status") == SECTION_FAILED:
        return "section_failed"  # Arrangement: wait for retry instead of ending
    if state.get("last_error"):
        return "agent"
    return success


def route_after_validate(state: AgentState) -> str:
    # Step 59: only duplicates in every attempt: back to the feedback state, no error
    if state.get("status") == "awaiting_feedback":
        return "feedback"
    return route_retry(state, "hitl")


def route_after_hitl(state: AgentState) -> str:
    decision = state.get("decision")
    if decision == "play":
        return "play"
    if decision == "reject":
        return "agent"  # New proposal (in arrangement mode: for the same section)
    if is_arrange(state):
        return "next_section"  # copy and keep: section accepted
    return "feedback"  # copy and keep: no (second) play


def route_after_play(state: AgentState) -> str:
    if state.get("status") == "awaiting_confirmation":
        return "hitl"  # Arrangement preview, or an environment error shown on the proposal
    return route_retry(state, "feedback")


def route_after_next_section(state: AgentState) -> str:
    return END if state.get("status") == ARRANGEMENT_DONE else "agent"


def route_after_feedback(state: AgentState) -> str:
    return END if state.get("status") == "done" else "agent"


def route_start(state: AgentState) -> str:
    # Checkpoints from before Step 29 have no mode: they are loop sessions
    return "planner" if state.get("mode", "loop") == "arrange" else "agent"


def route_after_planner(state: AgentState) -> str:
    message = last_plan_ai_message(state)
    if message is None or not message.tool_calls:
        return "plan_retry"
    if PLAN_TOOL_NAME in {call["name"] for call in message.tool_calls}:
        return "plan_check"
    if plan_rounds(state.get("plan_messages") or []) > MAX_PLAN_TOOL_ROUNDS:
        return "plan_retry"  # Answers the open calls and asks for submit_plan
    return "plan_tools"


def route_after_plan_check(state: AgentState) -> str:
    # Valid plan or template fallback: show it; otherwise a new planner round
    return "plan_hitl" if state.get("status") == AWAITING_PLAN else "planner"


def route_after_plan_hitl(state: AgentState) -> str:
    status = state.get("status")
    if status == PLAN_APPROVED:
        return "next_section"  # Build the approved plan section by section
    if status == AWAITING_PLAN:
        return "plan_hitl"  # Invalid edit: show the plan again with the errors
    return "planner"  # Reject


# ---------------------------------------------------------------- graph
def build_graph(
    chat_model: BaseChatModel | None = None,
    enabled_tools: set[str] | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    explanation: prompts.ExplanationLevel = "short",
    keep_loop: Callable[[dict[str, Any], str], Any] | None = None,
    memory: memory_context.LongTermMemory | None = None,
    tone: prompts.Tone = prompts.DEFAULT_TONE,
    usage: UsageTracker | None = None,
    user_id: str = DEFAULT_USER,
    language: str = AUTO_LANGUAGE,
) -> CompiledStateGraph:
    """Build and compile the agent graph (interrupts need a checkpointer; default in-memory).

    memory: long-term memory (default: memory_context.default_memory()). It stores kept loops
    and recent proposals, rejects exact repeats and adds recent loops / taste as LLM context.
    keep_loop(state, thread_id) replaces only the Keep hook (default: memory.remember_kept).
    The planner (mode "arrange") gets its own binding: search_sounds (if enabled) and submit_plan.
    tone: persona tone for agent and planner. usage: the session's UsageTracker; every LLM call
    checks the budget first (BudgetExceededError, no call) and records its tokens afterwards.
    user_id: the logged-in user; the default memory reads and writes only this user's data
    (search_sounds gets the user from the run config, see session.py). language (Step 74): the
    Language setting, "auto" or a fixed code ("en", "de") that replaces the detected reply language.
    """
    ctx = build_context(
        chat_model=chat_model,
        enabled_tools=enabled_tools,
        explanation=explanation,
        keep_loop=keep_loop,
        memory=memory,
        tone=tone,
        usage=usage,
        user_id=user_id,
        language=language,
    )

    builder = StateGraph(AgentState)
    builder.add_node("agent", make_agent(ctx))
    builder.add_node("tools", ToolNode(ctx.llm_tools))
    builder.add_node("remind", remind)
    builder.add_node("validate", make_validate(ctx))
    builder.add_node("reply", reply)
    builder.add_node("hitl", make_hitl(ctx))
    builder.add_node("play", play)
    builder.add_node("feedback", feedback)
    builder.add_node("planner", make_planner(ctx))
    builder.add_node("plan_tools", ToolNode(ctx.planner_tools, messages_key="plan_messages"))
    builder.add_node("plan_retry", plan_retry)
    builder.add_node("plan_check", plan_check)
    builder.add_node("plan_hitl", plan_hitl)
    builder.add_node("next_section", next_section)
    builder.add_node("section_failed", section_failed)

    builder.add_conditional_edges(START, route_start, ["agent", "planner"])
    builder.add_conditional_edges(
        "planner", route_after_planner, ["plan_tools", "plan_check", "plan_retry"]
    )
    builder.add_edge("plan_tools", "planner")
    builder.add_conditional_edges("plan_retry", route_after_plan_check, ["planner", "plan_hitl"])
    builder.add_conditional_edges("plan_check", route_after_plan_check, ["planner", "plan_hitl"])
    builder.add_conditional_edges("plan_hitl", route_after_plan_hitl, ["planner", "plan_hitl", "next_section"])
    builder.add_conditional_edges("next_section", route_after_next_section, ["agent", END])
    builder.add_conditional_edges(
        "agent", route_after_agent, ["tools", "validate", "reply", "remind"]
    )
    builder.add_conditional_edges("reply", route_after_reply, ["hitl", "feedback", "agent", "section_failed", END])
    builder.add_edge("tools", "agent")
    builder.add_conditional_edges(
        "remind", lambda s: route_retry(s, "agent"), ["agent", "section_failed", END]
    )
    builder.add_conditional_edges("validate", route_after_validate, ["agent", "hitl", "feedback", "section_failed", END])
    builder.add_edge("section_failed", "agent")
    builder.add_conditional_edges("hitl", route_after_hitl, ["play", "agent", "feedback", "next_section"])
    builder.add_conditional_edges("play", route_after_play, ["agent", "feedback", "hitl", "section_failed", END])
    builder.add_conditional_edges("feedback", route_after_feedback, ["agent", END])

    return builder.compile(checkpointer=checkpointer or InMemorySaver())
