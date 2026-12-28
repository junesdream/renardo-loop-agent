"""Loop-agent nodes: agent (the LLM step; before it a plugin's direct answer, the unsupported
genre reply and the auto style lookup), remind (no tool call) and reply (reply_only). The LLM's
own tool calls run in the "tools" ToolNode (graph.py); submit_code goes to validate."""

from __future__ import annotations

import logging
import uuid
from collections.abc import Callable, Sequence
from typing import Any

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.runnables import RunnableConfig
from pydantic import ValidationError

from renardo_loop_agent.agent import genres, prompts, variation
from renardo_loop_agent.agent.context_window import limit_context
from renardo_loop_agent.agent.graph_tools import ReplyOnlyArgs
from renardo_loop_agent.agent.language import language_instruction
from renardo_loop_agent.agent.nodes.arrangement import (
    has_section_proposal,
    section_context_message,
)
from renardo_loop_agent.agent.nodes.common import (
    NodeContext,
    failed_or,
    is_opening,
    last_ai_message,
    opening_style,
)
from renardo_loop_agent.agent.state import (
    MAX_DIRECT_ANSWER_CHARS,
    MAX_PROMPT_HINT_CHARS,
    MAX_TURN_HINT_CHARS,
    PLUGIN_ANSWER_CALL_PREFIX,
    REPLY_TOOL_NAME,
    UNSUPPORTED_GENRE_CALL_PREFIX,
    AgentState,
    is_arrange,
)
from renardo_loop_agent.agent.tools import required_args_text, tool_args_error
from renardo_loop_agent.memory import context as memory_context
from renardo_loop_agent.memory.openings import request_style
from renardo_loop_agent.plugins import TurnPlan

logger = logging.getLogger(__name__)


def new_user_text(state: AgentState) -> str | None:
    """The user's message if the agent is about to answer a new user turn (first LLM call of the
    turn: the newest message is the user's), else None. Reminders and play errors are
    HumanMessages too, but come from the graph, not the user."""
    messages = state.get("messages") or []
    if not messages or not isinstance(messages[-1], HumanMessage):
        return None
    text = str(messages[-1].content)
    return None if is_graph_text(text) else text


def is_graph_text(text: str) -> bool:
    """True for the HumanMessages the graph writes itself (reminder, reject without comment,
    play error), which are no user input."""
    play_error_start = prompts.PLAY_ERROR_TEMPLATE.split("{", 1)[0]
    return text in (prompts.REMINDER, prompts.REJECT_WITHOUT_COMMENT) or text.startswith(play_error_start)


def latest_user_text(state: AgentState) -> str | None:
    """The newest message the user wrote in this session (also during tool rounds and retries of
    the turn), or None."""
    for message in reversed(state.get("messages") or []):
        if isinstance(message, HumanMessage) and not is_graph_text(str(message.content)):
            return str(message.content)
    return None


def plugin_hint_texts(text: str, hooks: Sequence[tuple[str, Callable[[str], str | None]]]) -> list[str]:
    """The prompt hints of the enabled plugins for a user message (plugins: prompt_hint). A hook
    that raises or returns something else than text is logged and skipped."""
    hints: list[str] = []
    for name, hook in hooks:
        try:
            hint = hook(text)
        except Exception:  # Plugin code must never break a turn
            logger.exception("prompt_hint of plugin %s failed; continuing without it", name)
            continue
        if hint is None:
            continue
        if not isinstance(hint, str) or not hint.strip():
            logger.error("prompt_hint of plugin %s returned %r, not text; ignored", name, type(hint).__name__)
            continue
        hints.append(hint.strip()[:MAX_PROMPT_HINT_CHARS])
    return hints


def is_first_request(state: AgentState) -> bool:
    """Loop mode: True while no loop exists in this session yet (no code, no accepted opening).
    A first message that comes with existing code is a comment on that loop, not a first request."""
    return not is_arrange(state) and not state.get("code") and not state.get("opening_done", True)


def graph_reply(prefix: str, message: str) -> AIMessage:
    """A reply_only call the graph makes itself (no LLM): routed like the LLM's reply_only, so no
    code proposal, no attempt, code and HITL state unchanged, the session waits for the next input."""
    call_id = f"{prefix}{uuid.uuid4().hex[:12]}"
    call = {"name": REPLY_TOOL_NAME, "args": {"message": message}, "id": call_id, "type": "tool_call"}
    return AIMessage(content="", tool_calls=[call])


def unsupported_genre_reply(text: str) -> AIMessage | None:
    """The graph's own reply_only call for a request in an unsupported genre (genres.py), or None."""
    genre = genres.unsupported_genre(text)
    if genre is None:
        return None
    return graph_reply(UNSUPPORTED_GENRE_CALL_PREFIX, genres.unsupported_genre_message(genre))


def plugin_direct_reply(
    text: str, hooks: Sequence[tuple[str, Callable[[str], str | None]]]
) -> AIMessage | None:
    """The first direct answer of an enabled plugin (plugins: direct_answer) as a graph reply, or
    None. A hook that raises or returns something else than text is logged and skipped."""
    for name, hook in hooks:
        try:
            answer = hook(text)
        except Exception:  # Plugin code must never break a turn
            logger.exception("direct_answer of plugin %s failed; the agent answers instead", name)
            continue
        if answer is None:
            continue
        if not isinstance(answer, str) or not answer.strip():
            logger.error("direct_answer of plugin %s returned %r, not text; ignored", name, type(answer).__name__)
            continue
        logger.info("Plugin %s answered directly", name)
        return graph_reply(PLUGIN_ANSWER_CALL_PREFIX, answer.strip()[:MAX_DIRECT_ANSWER_CHARS])
    return None


def plugin_turn_plan(
    text: str, code: str, hooks: Sequence[tuple[str, Callable[[str, str], Any]]]
) -> tuple[str, TurnPlan] | None:
    """(plugin name, plan) of the first enabled plugin whose turn_hook takes over this user turn
    (plugins: turn_hook), or None. A hook that raises or returns something else is skipped."""
    for name, hook in hooks:
        try:
            plan = hook(text, code)
        except Exception:  # Plugin code must never break a turn
            logger.exception("turn_hook of plugin %s failed; the agent answers instead", name)
            continue
        if plan is None:
            continue
        if not isinstance(plan, TurnPlan):
            logger.error("turn_hook of plugin %s returned %r, not a TurnPlan; ignored", name, type(plan).__name__)
            continue
        return name, plan
    return None


def turn_plan_state(name: str, plan: TurnPlan, code: str) -> dict[str, Any]:
    """The plan as plain state values (checkpoints hold only plain types)."""
    allowed = sorted(plan.allowed_params) if plan.allowed_params is not None else None
    changes = {player: dict(params) for player, params in plan.changes.items()} if plan.changes else None
    return {
        "plugin": name,
        "label": plan.label,
        "hint": plan.hint,
        "allowed_params": allowed,
        "changes": changes,
        "base": code,
    }


def language_message(code: str) -> str:
    """The transient per-turn language message, with its marker prefix."""
    return f"{prompts.LANGUAGE_INSTRUCTION_PREFIX} {language_instruction(code)}"


def make_agent(ctx: NodeContext) -> Callable[[AgentState, RunnableConfig], dict[str, Any]]:
    """The agent node, bound to the graph's model, memory, prompt settings and plugin hooks."""
    explanation, tone, style_info, mem = ctx.explanation, ctx.tone, ctx.style_info, ctx.mem
    direct_hooks, hint_hooks, bound_model = ctx.direct_hooks, ctx.hint_hooks, ctx.bound_model
    turn_hooks = ctx.turn_hooks
    auto_style_lookup, call_llm = ctx.auto_style_lookup, ctx.call_llm
    context_messages = ctx.context_messages

    def agent(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        """Ask the LLM for the next step, with the current code and reply language as context.
        Loop mode: before the first call of a user turn, a style named in the user's message is
        looked up once per session (auto style lookup; arrangement: the planner does it).
        Before that, without any LLM call: a direct answer of an enabled plugin (every user turn),
        else for the first request an unsupported genre gets a fixed reply. Plugin prompt hints
        about the latest user message go along with every LLM call (transient, loop mode).
        A plugin turn_hook (Step 48, e.g. a mix turn) can answer the turn without an LLM call or
        set a turn plan: its hint goes along with every LLM call of the turn, validate enforces
        its allowed parameters."""
        turn_update: dict[str, Any] = {}
        if not is_arrange(state):
            text = new_user_text(state)
            # Plugins first (every user turn), so "notes in the blues scale" is a scale question,
            # not an unsupported genre; then the genre check (first request only)
            fixed = plugin_direct_reply(text, direct_hooks) if text is not None else None
            if fixed is None and text is not None and is_first_request(state):
                fixed = unsupported_genre_reply(text)
            if fixed is None and text is not None:
                # A new user turn: a plugin may take it over with the current code; otherwise
                # the plan of an earlier turn ends here
                code = str(state.get("code") or "")
                found = plugin_turn_plan(text, code, turn_hooks)
                turn_update = {"turn_plan": None}
                if found is not None and found[1].reply:
                    logger.info("Plugin %s answered the turn directly", found[0])
                    fixed = graph_reply(PLUGIN_ANSWER_CALL_PREFIX, found[1].reply.strip()[:MAX_DIRECT_ANSWER_CHARS])
                elif found is not None:
                    turn_update = {"turn_plan": turn_plan_state(found[0], found[1], code)}
            if fixed is not None:
                return {"messages": [fixed], "status": "running", "turn_plan": None}
        # The same function builds the developer view of the prompt (ui_dev)
        system = SystemMessage(content=prompts.effective_system_prompt(
            explanation, tone, state.get("code", ""), style_info
        ))
        # Transient and last, so it outweighs the English tool results; never stored in state.
        # A HumanMessage, because some providers only accept system text at the start.
        # Step 74: a fixed Language setting wins over the detected language
        language = HumanMessage(content=language_message(ctx.reply_language(state)))
        # Same mechanism for long-term memory (recent loops, taste) and the variations of this
        # proposal; read on every call, empty if the memory cannot be read. In arrangement mode
        # the section message replaces the memory context: sections build on each other, so
        # "do not repeat recent loops" would work against the plan.
        if is_arrange(state):
            transient = [HumanMessage(content=section_context_message(state))]
        else:
            transient = [HumanMessage(content=text) for text in mem.context_messages()]
        # The opening (first proposal of a session / section 1, Decision 36 C) sees the last
        # openings of its style, so it sounds different from them; later sections never do
        if is_opening(state):
            text = memory_context.openings_text(mem.recent_openings(opening_style(state)))
            if text:
                transient.append(HumanMessage(content=text))
        directives = state.get("variations") or []
        if directives:
            transient.append(HumanMessage(content=variation.variation_message(directives)))
        # Plugin hints about the user's latest message (e.g. Renardo's real scale names), loop mode
        latest = None if is_arrange(state) else latest_user_text(state)
        if latest is not None:
            transient += [HumanMessage(content=hint) for hint in plugin_hint_texts(latest, hint_hooks)]
        # The turn plan's hint (e.g. the mix issues), on every LLM call of the turn
        plan = turn_update["turn_plan"] if "turn_plan" in turn_update else state.get("turn_plan")
        if not is_arrange(state) and plan and plan.get("hint"):
            transient.append(HumanMessage(content=str(plan["hint"])[:MAX_TURN_HINT_CHARS]))
        looked_up: list[AnyMessage] = []
        style_update: dict[str, Any] = {}
        if not is_arrange(state):
            text = new_user_text(state)
            if text is not None:
                looked_up, style_update = auto_style_lookup(state, request_style(text), config)
        # Step 72: the first request and the latest messages only (the code is in the system
        # prompt); the state keeps the whole history. Same for loop and arrangement mode.
        history = limit_context(state["messages"], context_messages)
        response, counted = call_llm(bound_model, [system, *history, *looked_up, *transient, language])
        return {"messages": [*looked_up, response], "status": "running", **style_update, **counted, **turn_update}

    return agent


def remind(state: AgentState) -> dict[str, Any]:
    """The LLM answered without a tool call: remind it to submit (counts as an attempt)."""
    attempts = state.get("attempts", 0) + 1
    update = {
        "messages": [HumanMessage(content=prompts.REMINDER)],
        "last_error": "no tool call",
    }
    return failed_or(update, attempts, "running", is_arrange(state))


def reply_args_error(args: Any) -> str | None:
    """Invalid or empty reply_only arguments as tool-result text for the LLM, else None."""
    try:
        parsed = ReplyOnlyArgs.model_validate(args)
    except ValidationError as exc:
        return tool_args_error(REPLY_TOOL_NAME, exc, ReplyOnlyArgs)
    if not parsed.message.strip():
        return f"ERROR: message must not be empty\n{required_args_text(REPLY_TOOL_NAME, ReplyOnlyArgs)}"
    return None


def reply(state: AgentState) -> dict[str, Any]:
    """reply_only: show the message and wait for the next input; code and attempts unchanged.
    Invalid or empty arguments go back to the LLM as the tool result and count as a failed
    attempt (Step 49), like an invalid submit_code."""
    message = last_ai_message(state)
    assert message is not None
    replies = [c for c in message.tool_calls if c["name"] == REPLY_TOOL_NAME]
    chosen = replies[-1]
    error = reply_args_error(chosen["args"])
    if error is not None:
        answers = [
            ToolMessage(
                content=error if call["id"] == chosen["id"] else f"Skipped: {REPLY_TOOL_NAME} was called in the same turn.",
                tool_call_id=call["id"],
            )
            for call in message.tool_calls
        ]
        update: dict[str, Any] = {"messages": answers, "last_error": error}
        return failed_or(update, state.get("attempts", 0) + 1, "running", is_arrange(state))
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
    # Arrangement with a proposal for this section: back to keep / reject / play for the
    # same proposal (e.g. after the question "what is wrong?"); otherwise wait for feedback
    update = {
        "messages": tool_messages,
        "reply": str(chosen["args"].get("message", "")).strip(),
        "last_error": None,
        "status": "awaiting_feedback",
    }
    if is_arrange(state) and has_section_proposal(state):
        update["decision"] = None  # Not a play preview: hitl shows the full proposal again
        update["status"] = "awaiting_confirmation"
    return update
