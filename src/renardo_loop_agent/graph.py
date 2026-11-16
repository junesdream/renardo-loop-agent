"""LangGraph co-composer agent: search, write, validate, confirm, play, collect feedback."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, StructuredTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import interrupt
from pydantic import BaseModel, Field, ValidationError, field_validator

from renardo_loop_agent import llm, prompts, variation
from renardo_loop_agent.code_guard import check_code
from renardo_loop_agent.language import (
    DEFAULT_LANGUAGE,
    detect_language,
    language_instruction,
)
from renardo_loop_agent.memory import context as memory_context
from renardo_loop_agent.tools import (
    TOOL_REGISTRY,
    get_tools,
    is_error,
    validation_error_text,
)

logger = logging.getLogger(__name__)

MAX_ATTEMPTS = 3
SUBMIT_TOOL_NAME = "submit_code"
REPLY_TOOL_NAME = "reply_only"
# Tool result for a submit_code call that passed validation (also marks valid proposals in history)
SUBMIT_OK_TEXT = "Code passed validation. Waiting for the user's decision."
# Tools the LLM may call directly; play_code is never among them
LLM_TOOL_NAMES = ("search_sounds", "search_docs", "validate_code")
# keep = accept code that was already previewed (played) in the UI; handled like copy
DECISIONS = ("play", "copy", "keep", "reject")

Status = Literal["running", "awaiting_confirmation", "awaiting_feedback", "done", "failed"]


class AgentState(TypedDict):
    """State shared by all graph nodes."""

    messages: Annotated[list[AnyMessage], add_messages]
    code: str
    explanation: str
    next_idea: str
    attempts: int
    last_error: str | None
    decision: str | None
    feedback: str | None
    play_enabled: bool
    status: str
    reply: str | None
    reply_language: str  # ISO 639-1 code, detected from the user's messages
    # Variation directives for the current proposal: picked once per new request, feedback or
    # Reject, unchanged during retries (validate errors, reminders, play errors)
    variations: list[str]


# No fixed length here: build_system_prompt() sets it per explanation level
EXPLANATION_FIELD_TEXT = (
    "Explanation of the change. Its length follows the explanation level in the system prompt."
)
NEXT_IDEA_FIELD_TEXT = "One concrete idea for the next variation of this loop, in one sentence."


class SubmitCodeArgs(BaseModel):
    """Arguments of submit_code."""

    code: str = Field(description="The COMPLETE current Renardo loop (all layers so far).")
    explanation: str = Field(description=f"{EXPLANATION_FIELD_TEXT} {prompts.FIELD_LANGUAGE_RULE}")
    next_idea: str = Field(description=f"{NEXT_IDEA_FIELD_TEXT} {prompts.FIELD_LANGUAGE_RULE}")

    @field_validator("next_idea")
    @classmethod
    def _next_idea_not_empty(cls, value: str) -> str:
        """A blank idea counts as missing."""
        value = value.strip()
        if not value:
            raise ValueError("next_idea must not be empty")
        return value


def _submit_placeholder(code: str, explanation: str, next_idea: str) -> str:
    """Never executed: the graph intercepts submit_code calls in the validate node."""
    return "submit_code is handled by the graph."


submit_code_tool = StructuredTool.from_function(
    func=_submit_placeholder,
    name=SUBMIT_TOOL_NAME,
    description=(
        "Submit the final code for this turn. The code must be the COMPLETE current loop "
        "(all layers so far). The user then decides to play, keep, copy or reject it. "
        "Always finish your turn with this tool."
    ),
    args_schema=SubmitCodeArgs,
)


class ReplyOnlyArgs(BaseModel):
    """Arguments of reply_only."""

    message: str = Field(
        description=(
            f"Short reply that suggests the next layer to add. {prompts.FIELD_LANGUAGE_RULE}"
        )
    )


def _reply_placeholder(message: str) -> str:
    """Never executed: the graph intercepts reply_only calls in the reply node."""
    return "reply_only is handled by the graph."


reply_only_tool = StructuredTool.from_function(
    func=_reply_placeholder,
    name=REPLY_TOOL_NAME,
    description=(
        "Reply to the user without changing the code, when their message needs no code change "
        "(praise, thanks, a question). Briefly suggest the next layer (e.g. bass or synth). "
        "Ends the turn; the current loop stays as it is."
    ),
    args_schema=ReplyOnlyArgs,
)


def initial_state(user_message: str, code: str = "", play_enabled: bool = True) -> dict[str, Any]:
    """Input for the first graph.invoke() of a session."""
    return {
        "messages": [HumanMessage(content=user_message)],
        "code": code,
        "explanation": "",
        "next_idea": "",
        "attempts": 0,
        "last_error": None,
        "decision": None,
        "feedback": None,
        "play_enabled": play_enabled,
        "status": "running",
        "reply": None,
        "reply_language": detect_language(user_message, previous=DEFAULT_LANGUAGE),
        "variations": variation.pick_variations(),
    }


def _last_ai_message(state: AgentState) -> AIMessage | None:
    """Return the newest message if it is an AIMessage."""
    messages = state["messages"]
    if messages and isinstance(messages[-1], AIMessage):
        return messages[-1]
    return None


def language_message(code: str) -> str:
    """The transient per-turn language message, with its marker prefix."""
    return f"{prompts.LANGUAGE_INSTRUCTION_PREFIX} {language_instruction(code)}"


def _next_language(state: AgentState, text: str) -> str:
    """Detected language of a new user message, keeping the current one if unclear."""
    return detect_language(text, previous=state.get("reply_language") or DEFAULT_LANGUAGE)


def _failed_or(state_update: dict[str, Any], attempts: int, next_status: str) -> dict[str, Any]:
    """Set status 'failed' once MAX_ATTEMPTS is reached, otherwise next_status."""
    state_update["attempts"] = attempts
    state_update["status"] = "failed" if attempts >= MAX_ATTEMPTS else next_status
    return state_update


def build_graph(
    chat_model: BaseChatModel | None = None,
    enabled_tools: set[str] | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    explanation: prompts.ExplanationLevel = "short",
    keep_loop: Callable[[dict[str, Any], str], Any] | None = None,
    memory: memory_context.LongTermMemory | None = None,
) -> CompiledStateGraph:
    """Build and compile the agent graph (interrupts need a checkpointer; default in-memory).

    memory: long-term memory (default: memory_context.default_memory()). It stores kept loops
    and recent proposals, rejects exact repeats and adds recent loops / taste as LLM context.
    keep_loop(state, thread_id) replaces only the Keep hook (default: memory.remember_kept).
    """
    mem = memory if memory is not None else memory_context.default_memory()
    remember = keep_loop if keep_loop is not None else mem.remember_kept
    system_prompt = prompts.build_system_prompt(explanation)  # Fails early on an unknown level
    model = chat_model if chat_model is not None else llm.get_chat_model()
    llm_tools: list[BaseTool] = [
        tool for tool in get_tools(enabled_tools) if tool.name in LLM_TOOL_NAMES
    ]
    bound_model = model.bind_tools([*llm_tools, submit_code_tool, reply_only_tool])
    play_tool = TOOL_REGISTRY["play_code"]

    # ------------------------------------------------------------ nodes

    def agent(state: AgentState) -> dict[str, Any]:
        """Ask the LLM for the next step, with the current code and reply language as context."""
        system = SystemMessage(
            content=f"{system_prompt}\n{prompts.current_code_context(state.get('code', ''))}"
        )
        # Transient and last, so it outweighs the English tool results; never stored in state.
        # A HumanMessage, because some providers only accept system text at the start.
        language = HumanMessage(content=language_message(state.get("reply_language") or DEFAULT_LANGUAGE))
        # Same mechanism for long-term memory (recent loops, taste) and the variations of this
        # proposal; read on every call, empty if the memory cannot be read
        transient = [HumanMessage(content=text) for text in mem.context_messages()]
        directives = state.get("variations") or []
        if directives:
            transient.append(HumanMessage(content=variation.variation_message(directives)))
        response = bound_model.invoke([system, *state["messages"], *transient, language])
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

        # Invalid arguments (e.g. missing next_idea) come back as ERROR text, like other tools
        args: SubmitCodeArgs | None = None
        error: str | None = None
        try:
            args = SubmitCodeArgs.model_validate(submit["args"])
        except ValidationError as exc:
            error = validation_error_text(exc)
        else:
            result = check_code(args.code)
            error = None if result.ok else result.to_feedback()
            if error is None and mem.is_recent_duplicate(args.code):
                error = memory_context.DUPLICATE_ERROR  # Exact repeat of a recent proposal

        # Every tool call needs an answer, or the next LLM request is invalid
        tool_messages: list[ToolMessage] = []
        for call in message.tool_calls:
            if call["id"] == submit["id"]:
                content = error or SUBMIT_OK_TEXT
            else:
                content = f"Skipped: {SUBMIT_TOOL_NAME} was called in the same turn."
            tool_messages.append(ToolMessage(content=content, tool_call_id=call["id"]))

        if args is not None and error is None:
            mem.record_proposal(args.code, state["messages"])
            return {
                "messages": tool_messages,
                "code": args.code,
                "explanation": args.explanation,
                "next_idea": args.next_idea,
                "last_error": None,
                "status": "awaiting_confirmation",
            }

        update = {"messages": tool_messages, "last_error": error}
        return _failed_or(update, state.get("attempts", 0) + 1, "running")

    def reply(state: AgentState) -> dict[str, Any]:
        """reply_only: show the message and wait for the next input; code and attempts unchanged."""
        message = _last_ai_message(state)
        assert message is not None
        replies = [c for c in message.tool_calls if c["name"] == REPLY_TOOL_NAME]
        chosen = replies[-1]
        tool_messages = [
            ToolMessage(
                content=(
                    "Reply shown to the user."
                    if call["id"] == chosen["id"]
                    else f"Skipped: {REPLY_TOOL_NAME} was called in the same turn."
                ),
                tool_call_id=call["id"],
            )
            for call in message.tool_calls
        ]
        return {
            "messages": tool_messages,
            "reply": str(chosen["args"].get("message", "")).strip(),
            "last_error": None,
            "status": "awaiting_feedback",
        }

    def hitl(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        """Ask the user to play, copy, keep or reject the validated code."""
        answer = interrupt(
            {
                "type": "confirm",
                "code": state["code"],
                "explanation": state.get("explanation", ""),
                "next_idea": state.get("next_idea", ""),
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
        if decision == "keep":
            # Long-term memory: the agent learns from loops the user liked. state["code"] is
            # only set after validation, so only safe code gets here. Never blocks Keep.
            thread_id = str((config.get("configurable") or {}).get("thread_id", ""))
            try:
                remember(dict(state), thread_id)
            except Exception:  # A custom keep_loop that raises must not break Keep either
                logger.exception("keep_loop failed for thread %s", thread_id)
        if decision == "reject":
            # Back to the agent for a new proposal, with a fresh attempt budget
            update["messages"] = [HumanMessage(content=comment or prompts.REJECT_WITHOUT_COMMENT)]
            update["attempts"] = 0
            update["last_error"] = None
            update["status"] = "running"
            update["variations"] = variation.pick_variations()  # New proposal, new variations
            if comment:  # The comment is also a user message
                update["reply_language"] = _next_language(state, comment)
        return update

    def play(state: AgentState) -> dict[str, Any]:
        """Play the confirmed code through the play_code tool."""
        result = str(play_tool.invoke({"code": state["code"]}))
        if not is_error(result):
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
            "reply": None,
            "reply_language": _next_language(state, text),
            "variations": variation.pick_variations(),  # New proposal, new variations
            "status": "running",
        }

    # ------------------------------------------------------------ routing

    def route_after_agent(state: AgentState) -> str:
        message = _last_ai_message(state)
        if message is None or not message.tool_calls:
            return "remind"
        names = {call["name"] for call in message.tool_calls}
        if SUBMIT_TOOL_NAME in names:
            return "validate"  # A code change wins over a plain reply
        if REPLY_TOOL_NAME in names:
            return "reply"
        return "tools"

    def route_retry(state: AgentState, success: str) -> str:
        if state.get("status") == "failed":
            return END
        if state.get("last_error"):
            return "agent"
        return success

    def route_after_hitl(state: AgentState) -> str:
        decision = state.get("decision")
        if decision == "play":
            return "play"
        if decision == "reject":
            return "agent"  # New proposal
        return "feedback"  # copy and keep: no (second) play

    def route_after_feedback(state: AgentState) -> str:
        return END if state.get("status") == "done" else "agent"

    # ------------------------------------------------------------ graph

    builder = StateGraph(AgentState)
    builder.add_node("agent", agent)
    builder.add_node("tools", ToolNode(llm_tools))
    builder.add_node("remind", remind)
    builder.add_node("validate", validate)
    builder.add_node("reply", reply)
    builder.add_node("hitl", hitl)
    builder.add_node("play", play)
    builder.add_node("feedback", feedback)

    builder.add_edge(START, "agent")
    builder.add_conditional_edges(
        "agent", route_after_agent, ["tools", "validate", "reply", "remind"]
    )
    builder.add_edge("reply", "feedback")
    builder.add_edge("tools", "agent")
    builder.add_conditional_edges(
        "remind", lambda s: route_retry(s, "agent"), ["agent", END]
    )
    builder.add_conditional_edges(
        "validate", lambda s: route_retry(s, "hitl"), ["agent", "hitl", END]
    )
    builder.add_conditional_edges("hitl", route_after_hitl, ["play", "agent", "feedback"])
    builder.add_conditional_edges(
        "play", lambda s: route_retry(s, "feedback"), ["agent", "feedback", END]
    )
    builder.add_conditional_edges("feedback", route_after_feedback, ["agent", END])

    return builder.compile(checkpointer=checkpointer or InMemorySaver())
