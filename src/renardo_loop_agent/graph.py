"""LangGraph co-composer agent: search, write, validate, confirm, play, collect feedback."""

from __future__ import annotations

import logging
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import BaseTool, StructuredTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import interrupt
from pydantic import BaseModel, Field

from renardo_loop_agent import llm, prompts
from renardo_loop_agent.code_guard import check_code
from renardo_loop_agent.tools import TOOL_REGISTRY, get_tools

logger = logging.getLogger(__name__)

MAX_ATTEMPTS = 3
SUBMIT_TOOL_NAME = "submit_code"
# Tools the LLM may call directly; play_code is never among them
LLM_TOOL_NAMES = ("search_sounds", "search_docs", "validate_code")
DECISIONS = ("play", "copy", "reject")

Status = Literal["running", "awaiting_confirmation", "awaiting_feedback", "done", "failed"]


class AgentState(TypedDict):
    """State shared by all graph nodes."""

    messages: Annotated[list[AnyMessage], add_messages]
    code: str
    explanation: str
    attempts: int
    last_error: str | None
    decision: str | None
    feedback: str | None
    play_enabled: bool
    status: str


class SubmitCodeArgs(BaseModel):
    """Arguments of submit_code."""

    code: str = Field(description="The COMPLETE current Renardo loop (all layers so far).")
    explanation: str = Field(description="Short explanation of the change, in the user's language.")


def _submit_placeholder(code: str, explanation: str) -> str:
    """Never executed: the graph intercepts submit_code calls in the validate node."""
    return "submit_code is handled by the graph."


submit_code_tool = StructuredTool.from_function(
    func=_submit_placeholder,
    name=SUBMIT_TOOL_NAME,
    description=(
        "Submit the final code for this turn. The code must be the COMPLETE current loop "
        "(all layers so far). The user then decides to play, copy or reject it. "
        "Always finish your turn with this tool."
    ),
    args_schema=SubmitCodeArgs,
)


def initial_state(user_message: str, code: str = "", play_enabled: bool = True) -> dict[str, Any]:
    """Input for the first graph.invoke() of a session."""
    return {
        "messages": [HumanMessage(content=user_message)],
        "code": code,
        "explanation": "",
        "attempts": 0,
        "last_error": None,
        "decision": None,
        "feedback": None,
        "play_enabled": play_enabled,
        "status": "running",
    }


def _last_ai_message(state: AgentState) -> AIMessage | None:
    """Return the newest message if it is an AIMessage."""
    messages = state["messages"]
    if messages and isinstance(messages[-1], AIMessage):
        return messages[-1]
    return None


def _failed_or(state_update: dict[str, Any], attempts: int, next_status: str) -> dict[str, Any]:
    """Set status 'failed' once MAX_ATTEMPTS is reached, otherwise next_status."""
    state_update["attempts"] = attempts
    state_update["status"] = "failed" if attempts >= MAX_ATTEMPTS else next_status
    return state_update


def build_graph(
    chat_model: BaseChatModel | None = None,
    enabled_tools: set[str] | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
) -> CompiledStateGraph:
    """Build and compile the agent graph (interrupts need a checkpointer; default in-memory)."""
    model = chat_model if chat_model is not None else llm.get_chat_model()
    llm_tools: list[BaseTool] = [
        tool for tool in get_tools(enabled_tools) if tool.name in LLM_TOOL_NAMES
    ]
    bound_model = model.bind_tools([*llm_tools, submit_code_tool])
    play_tool = TOOL_REGISTRY["play_code"]

    # ------------------------------------------------------------ nodes

    def agent(state: AgentState) -> dict[str, Any]:
        """Ask the LLM for the next step, with the current code as context."""
        system = SystemMessage(
            content=f"{prompts.SYSTEM_PROMPT}\n{prompts.current_code_context(state.get('code', ''))}"
        )
        response = bound_model.invoke([system, *state["messages"]])
        return {"messages": [response], "status": "running"}

    def remind(state: AgentState) -> dict[str, Any]:
        """The LLM answered without a tool call: remind it to submit (counts as an attempt)."""
        attempts = state.get("attempts", 0) + 1
        update = {
            "messages": [HumanMessage(content=prompts.REMINDER)],
            "last_error": "no tool call",
        }
        return _failed_or(update, attempts, "running")

    def validate(state: AgentState) -> dict[str, Any]:
        """Run the code guard on the submitted code."""
        message = _last_ai_message(state)
        assert message is not None
        submits = [c for c in message.tool_calls if c["name"] == SUBMIT_TOOL_NAME]
        submit = submits[-1]
        code = str(submit["args"].get("code", ""))
        explanation = str(submit["args"].get("explanation", ""))
        result = check_code(code)

        # Every tool call needs an answer, or the next LLM request is invalid
        tool_messages: list[ToolMessage] = []
        for call in message.tool_calls:
            if call["id"] == submit["id"]:
                content = (
                    "Code passed validation. Waiting for the user's decision."
                    if result.ok
                    else result.to_feedback()
                )
            else:
                content = "Skipped: submit_code was called in the same turn."
            tool_messages.append(ToolMessage(content=content, tool_call_id=call["id"]))

        if result.ok:
            return {
                "messages": tool_messages,
                "code": code,
                "explanation": explanation,
                "last_error": None,
                "status": "awaiting_confirmation",
            }

        update = {"messages": tool_messages, "last_error": result.to_feedback()}
        return _failed_or(update, state.get("attempts", 0) + 1, "running")

    def hitl(state: AgentState) -> dict[str, Any]:
        """Ask the user to play, copy or reject the validated code."""
        answer = interrupt(
            {
                "type": "confirm",
                "code": state["code"],
                "explanation": state.get("explanation", ""),
                "play_enabled": state.get("play_enabled", False),
            }
        )
        decision = answer.get("decision") if isinstance(answer, dict) else None
        if decision not in DECISIONS:
            raise ValueError(f"Invalid decision {decision!r}; expected one of {', '.join(DECISIONS)}")
        if decision == "play" and not state.get("play_enabled", False):
            decision = "copy"  # Copy-only mode

        comment = str(answer.get("comment") or "").strip()
        update: dict[str, Any] = {"decision": decision, "feedback": comment or None}
        if decision == "reject":
            update["messages"] = [HumanMessage(content=comment or prompts.REJECT_WITHOUT_COMMENT)]
        return update

    def play(state: AgentState) -> dict[str, Any]:
        """Play the confirmed code through the play_code tool."""
        result = str(play_tool.invoke({"code": state["code"]}))
        if not result.startswith("ERROR"):
            return {"last_error": None, "status": "awaiting_feedback"}

        update = {
            "messages": [HumanMessage(content=prompts.PLAY_ERROR_TEMPLATE.format(error=result))],
            "last_error": result,
        }
        return _failed_or(update, state.get("attempts", 0) + 1, "running")

    def feedback(state: AgentState) -> dict[str, Any]:
        """Wait for the next user instruction, or end the session."""
        answer = interrupt({"type": "feedback"})
        if not isinstance(answer, dict):
            raise TypeError("Feedback resume value must be a dict")
        if answer.get("done"):
            return {"status": "done"}

        text = str(answer.get("feedback") or "").strip()
        if not text:
            raise ValueError("Feedback resume value needs 'feedback' text or 'done': true")
        return {
            "messages": [HumanMessage(content=text)],
            "feedback": text,
            "attempts": 0,
            "last_error": None,
            "decision": None,
            "status": "running",
        }

    # ------------------------------------------------------------ routing

    def route_after_agent(state: AgentState) -> str:
        message = _last_ai_message(state)
        if message is None or not message.tool_calls:
            return "remind"
        if any(call["name"] == SUBMIT_TOOL_NAME for call in message.tool_calls):
            return "validate"
        return "tools"

    def route_retry(state: AgentState, success: str) -> str:
        if state.get("status") == "failed":
            return END
        if state.get("last_error"):
            return "agent"
        return success

    def route_after_hitl(state: AgentState) -> str:
        return "play" if state.get("decision") == "play" else "feedback"

    def route_after_feedback(state: AgentState) -> str:
        return END if state.get("status") == "done" else "agent"

    # ------------------------------------------------------------ graph

    builder = StateGraph(AgentState)
    builder.add_node("agent", agent)
    builder.add_node("tools", ToolNode(llm_tools))
    builder.add_node("remind", remind)
    builder.add_node("validate", validate)
    builder.add_node("hitl", hitl)
    builder.add_node("play", play)
    builder.add_node("feedback", feedback)

    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", route_after_agent, ["tools", "validate", "remind"])
    builder.add_edge("tools", "agent")
    builder.add_conditional_edges(
        "remind", lambda s: route_retry(s, "agent"), ["agent", END]
    )
    builder.add_conditional_edges(
        "validate", lambda s: route_retry(s, "hitl"), ["agent", "hitl", END]
    )
    builder.add_conditional_edges("hitl", route_after_hitl, ["play", "feedback"])
    builder.add_conditional_edges(
        "play", lambda s: route_retry(s, "feedback"), ["agent", "feedback", END]
    )
    builder.add_conditional_edges("feedback", route_after_feedback, ["agent", END])

    return builder.compile(checkpointer=checkpointer or InMemorySaver())
