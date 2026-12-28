"""Shared by several nodes: the build-time NodeContext (model bindings, tools, memory, budget)
with the budgeted LLM call and the auto style lookup, and small state helpers."""

from __future__ import annotations

import logging
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool

from renardo_loop_agent.agent import modification, prompts, variation
from renardo_loop_agent.agent.graph_tools import (
    reply_only_tool,
    submit_code_tool,
    submit_plan_tool,
)
from renardo_loop_agent.agent.language import (
    AUTO_LANGUAGE,
    COMMENT_MIN_WORDS,
    DEFAULT_LANGUAGE,
    LANGUAGE_SETTINGS,
    detect_language,
    reply_language,
)
from renardo_loop_agent.agent.state import (
    AUTO_STYLE_CALL_PREFIX,
    LLM_TOOL_NAMES,
    MAX_ATTEMPTS,
    PLANNER_TOOL_NAMES,
    SECTION_FAILED,
    STYLE_INFO_TOOL_NAME,
    AgentState,
    is_arrange,
)
from renardo_loop_agent.agent.tools import (
    get_tools,
    is_error,
    kick_rule_from_state,
    plugin_direct_answers,
    plugin_llm_tool_names,
    plugin_prompt_hints,
    plugin_turn_hooks,
)
from renardo_loop_agent.core import llm, settings
from renardo_loop_agent.core.usage import UsageTracker
from renardo_loop_agent.memory import context as memory_context
from renardo_loop_agent.memory.db import DEFAULT_USER
from renardo_loop_agent.memory.openings import request_style

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class NodeContext:
    """What the nodes need from build_graph(); fixed for the lifetime of one compiled graph."""

    explanation: prompts.ExplanationLevel
    tone: prompts.Tone
    usage: UsageTracker | None
    mem: memory_context.LongTermMemory
    remember: Callable[[dict[str, Any], str], Any]  # The Keep hook
    llm_tools: list[BaseTool]
    planner_tools: list[BaseTool]
    planner_model: Any  # The chat model bound to the planner tools and submit_plan
    planner_prompt: str
    style_info: bool  # lookup_style_info is switched on (adds the style rule to the prompts)
    style_tool: BaseTool | None
    direct_hooks: list[tuple[str, Callable[[str], str | None]]]
    hint_hooks: list[tuple[str, Callable[[str], str | None]]]  # Plugin prompt hints
    bound_model: Any  # The chat model bound to the agent tools, submit_code and reply_only
    # Plugins that can take over a user turn with the current code (turn_hook, Step 48)
    turn_hooks: list[tuple[str, Callable[[str, str], Any]]] = field(default_factory=list)
    # Step 72: latest messages per LLM call (context_window.limit_context); 0 = whole history
    context_messages: int = settings.DEFAULT_CONTEXT_MESSAGES
    # Step 74: the Language setting; "auto" = the language detected from the user's messages
    language: str = AUTO_LANGUAGE

    def reply_language(self, state: AgentState) -> str:
        """The language of agent replies, explanations, player notes and plan text."""
        return reply_language(self.language, state.get("reply_language"))

    def auto_style_lookup(
        self, state: AgentState, style: str | None, config: RunnableConfig
    ) -> tuple[list[AnyMessage], dict[str, Any]]:
        """Deterministic lookup_style_info (prompt rules alone did not make the LLM call it):
        once per style and session, invoked as the tool inside the run (so it shows up in
        LangSmith). Returns the tool-call pair to add before the LLM call and the state update
        for styles_looked_up. Nothing when the switch is off, no style was found, the style was
        looked up before, or the tool answered ERROR (then the turn continues normally)."""
        looked_up = list(state.get("styles_looked_up") or [])
        if self.style_tool is None or not style or style in looked_up:
            return [], {}
        update = {"styles_looked_up": [*looked_up, style]}
        try:
            result = str(self.style_tool.invoke({"style": style}, config))
        except Exception as exc:  # The tool is @_safe; this is only a last guard  # noqa: BLE001
            logger.warning("Auto style lookup for %s failed: %s", style, exc)
            return [], update
        if is_error(result):
            logger.info("Auto style lookup for %s returned an error, continuing without it", style)
            return [], update
        return style_lookup_messages(f"{AUTO_STYLE_CALL_PREFIX}{uuid.uuid4().hex[:12]}", style, result), update

    def call_llm(self, bound: Any, messages: list[AnyMessage]) -> tuple[Any, dict[str, Any]]:
        """One LLM call under the session budget; returns the response and the state update for
        "usage" ({} without a tracker). Raises BudgetExceededError before the call if the budget
        is used up, so the node does not run and nothing is sent."""
        if self.usage is not None:
            self.usage.check()
        response = bound.invoke(messages)
        if self.usage is None:
            return response, {}
        self.usage.record(response)
        return response, {"usage": self.usage.snapshot()}


def build_context(
    chat_model: BaseChatModel | None = None,
    enabled_tools: set[str] | None = None,
    explanation: prompts.ExplanationLevel = "short",
    keep_loop: Callable[[dict[str, Any], str], Any] | None = None,
    memory: memory_context.LongTermMemory | None = None,
    tone: prompts.Tone = prompts.DEFAULT_TONE,
    usage: UsageTracker | None = None,
    user_id: str = DEFAULT_USER,
    language: str = AUTO_LANGUAGE,
) -> NodeContext:
    """The build-time part of build_graph() (see its docstring): memory, model and tool bindings."""
    mem = memory if memory is not None else memory_context.default_memory(user_id)
    remember = keep_loop if keep_loop is not None else mem.remember_kept
    prompts.effective_system_prompt(explanation, tone)  # Fails early on an unknown level / tone
    if language not in LANGUAGE_SETTINGS:  # Same for the Language setting (Step 74)
        raise ValueError(f"Unknown language setting {language!r}; expected one of {', '.join(LANGUAGE_SETTINGS)}")
    model = chat_model if chat_model is not None else llm.get_chat_model()
    llm_tools: list[BaseTool] = [
        tool
        for tool in get_tools(enabled_tools)
        if tool.name in LLM_TOOL_NAMES or tool.name in plugin_llm_tool_names()  # Plugins: llm_tool=True
    ]
    # Planner first: its own binding with search_sounds (if enabled) and submit_plan only
    planner_tools = [tool for tool in llm_tools if tool.name in PLANNER_TOOL_NAMES]
    planner_model = model.bind_tools([*planner_tools, submit_plan_tool])
    # The style workflow rule only when the tool is really bound (switch on)
    style_info = any(tool.name == STYLE_INFO_TOOL_NAME for tool in llm_tools)
    planner_prompt = prompts.build_planner_prompt(tone, style_info)
    style_tool = next((tool for tool in llm_tools if tool.name == STYLE_INFO_TOOL_NAME), None)
    # Direct answers of the ENABLED plugins (a switched-off plugin is never asked)
    direct_hooks = plugin_direct_answers({tool.name for tool in get_tools(enabled_tools)})
    hint_hooks = plugin_prompt_hints({tool.name for tool in get_tools(enabled_tools)})
    turn_hooks = plugin_turn_hooks({tool.name for tool in get_tools(enabled_tools)})
    bound_model = model.bind_tools([*llm_tools, submit_code_tool, reply_only_tool])

    return NodeContext(
        explanation=explanation,
        tone=tone,
        usage=usage,
        mem=mem,
        remember=remember,
        llm_tools=llm_tools,
        planner_tools=planner_tools,
        planner_model=planner_model,
        planner_prompt=planner_prompt,
        style_info=style_info,
        style_tool=style_tool,
        direct_hooks=direct_hooks,
        hint_hooks=hint_hooks,
        bound_model=bound_model,
        turn_hooks=turn_hooks,
        context_messages=settings.context_messages(),
        language=language,
    )


def style_lookup_messages(call_id: str, style: str, result: str) -> list[AnyMessage]:
    """The auto lookup as a tool-call pair: an AIMessage that calls lookup_style_info and its
    ToolMessage, so the LLM (and the event list) see it like a call of its own."""
    call = {"name": STYLE_INFO_TOOL_NAME, "args": {"style": style}, "id": call_id, "type": "tool_call"}
    return [
        AIMessage(content="", tool_calls=[call]),
        ToolMessage(content=result, tool_call_id=call_id, name=STYLE_INFO_TOOL_NAME),
    ]


def new_variations(state: AgentState, comments: list[str] | None = None) -> list[str]:
    """Variation directives for a new proposal. The kick is varied too until it is fixed: in loop
    mode until the first Keep, in arrangement mode only in section 1 (later sections keep the
    kick). In arrangement mode the directives follow the section's kick_rule.

    Loop mode after the first Keep: the directives never vary the kick. If the user's comments of
    this turn mention the kick, they also do not forbid the change the user asked for."""
    if not is_arrange(state):
        fixed = bool(state.get("kick_fixed", True))
        if fixed and comments and modification.asks_about_kick(comments):
            return variation.pick_variations(kick_fixed=True, kick_requested=True)
        return variation.pick_variations(opening=not fixed, kick_fixed=fixed)
    first = state.get("section_index", 0) == 0
    return variation.pick_variations(kick_rule=kick_rule_from_state(state), opening=first, kick_fixed=not first)


def is_opening(state: AgentState) -> bool:
    """True while the first proposal of a loop session / of section 1 is being made."""
    if state.get("opening_done", True):
        return False
    return not is_arrange(state) or state.get("section_index", 0) == 0


def opening_style(state: AgentState) -> str | None:
    """Style of the opening: the plan's in arrangement mode, else the style named in the first
    user message (None: unknown, then the openings of all styles are used)."""
    if is_arrange(state):
        return str((state.get("plan") or {}).get("style") or "") or None
    first = next((m for m in state.get("messages") or [] if isinstance(m, HumanMessage)), None)
    return request_style(str(first.content)) if first is not None else None


def last_ai_message(state: AgentState) -> AIMessage | None:
    """Return the newest message if it is an AIMessage."""
    messages = state["messages"]
    if messages and isinstance(messages[-1], AIMessage):
        return messages[-1]
    return None


def next_language(state: AgentState, text: str) -> str:
    """Detected language of a new user message, keeping the current one if unclear."""
    return detect_language(
        text, previous=state.get("reply_language") or DEFAULT_LANGUAGE, min_words=COMMENT_MIN_WORDS
    )


def failed_or(
    state_update: dict[str, Any], attempts: int, next_status: str, arrange: bool = False
) -> dict[str, Any]:
    """Set status 'failed' once MAX_ATTEMPTS is reached, otherwise next_status.

    In arrangement mode a failed section is SECTION_FAILED instead: the arrangement stays active
    and the user can retry the section (last_error keeps the reason)."""
    state_update["attempts"] = attempts
    failed = SECTION_FAILED if arrange else "failed"
    state_update["status"] = failed if attempts >= MAX_ATTEMPTS else next_status
    return state_update
