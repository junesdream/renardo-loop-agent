"""Planner nodes (arrangement mode, plan-and-execute): planner (LLM), plan_retry, plan_check
and plan_hitl (approve / edit / reject), plus the plan helpers. The planner's own tool calls run
in the "plan_tools" ToolNode (graph.py)."""

from __future__ import annotations

import json
import logging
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
from langgraph.types import interrupt
from pydantic import ValidationError

from renardo_loop_agent.agent import prompts
from renardo_loop_agent.agent.context_window import limit_context
from renardo_loop_agent.agent.graph_tools import SubmitPlanArgs
from renardo_loop_agent.agent.language import language_name
from renardo_loop_agent.agent.nodes.common import NodeContext, next_language
from renardo_loop_agent.agent.state import (
    AWAITING_PLAN,
    MAX_PLAN_ATTEMPTS,
    PLAN_ACTIONS,
    PLAN_APPROVED,
    PLAN_OK_TEXT,
    PLAN_TOOL_NAME,
    AgentState,
    ArrangeRequest,
)
from renardo_loop_agent.agent.tools import required_args_text, validation_error_text
from renardo_loop_agent.music.arrangement import (
    NO_KICK_SECTIONS,
    ArrangementPlan,
    bar_tolerance,
    bars_for_minutes,
    check_plan,
    load_forms,
    load_templates,
    max_sections,
    section_timing,
    template_plan,
)

logger = logging.getLogger(__name__)


def plan_language_message(code: str) -> str:
    """The transient per-turn language message for the planner, with its marker prefix."""
    instruction = prompts.PLAN_LANGUAGE_INSTRUCTION_TEMPLATE.format(language=language_name(code))
    return f"{prompts.LANGUAGE_INSTRUCTION_PREFIX} {instruction}"


def plan_context_message(request: ArrangeRequest, template: ArrangementPlan) -> str:
    """The transient plan context: request, the style template as JSON and the plan rules."""
    target = bars_for_minutes(template.minutes, template.bpm)
    block, tolerance = request.block_bars, bar_tolerance(request.block_bars)
    rules = prompts.PLAN_RULES_TEMPLATE.format(
        target=target,
        minutes=template.minutes,
        bpm=template.bpm,
        low=target - tolerance,
        high=target + tolerance,
        block=block,
        blocks=max(1, round(target / block)),
        block_examples=", ".join(str(block * n) for n in (1, 2, 3, 4)),
        no_kick_sections=", ".join(sorted(NO_KICK_SECTIONS)),
        max_sections=max_sections(),
    )
    info = load_forms()[request.form]
    return prompts.PLAN_CONTEXT_TEMPLATE.format(
        prefix=prompts.PLAN_CONTEXT_PREFIX,
        style=request.style,
        form_label=info.label,
        form_description=info.description,
        form_notes=load_templates()[request.style].form(request.form).notes,
        minutes=template.minutes,
        bpm=template.bpm,
        template=json.dumps(template.model_dump(mode="json"), indent=1),
        rules=rules,
    )


def _request(state: AgentState) -> ArrangeRequest:
    """The arrangement request stored in the state."""
    return ArrangeRequest.model_validate(state.get("arrange_request") or {})


def _template_for(request: ArrangeRequest) -> ArrangementPlan:
    return template_plan(
        request.style, request.minutes, request.bpm, block_bars=request.block_bars, form=request.form
    )


def request_errors(plan: ArrangementPlan, request: ArrangeRequest) -> list[str]:
    """The planner must keep the requested style, minutes and (if given) bpm."""
    errors: list[str] = []
    if plan.style != request.style:
        errors.append(f"Keep the requested style '{request.style}' (the plan has '{plan.style}').")
    if abs(plan.minutes - request.minutes) > 1e-6:
        errors.append(f"Keep the requested length of {request.minutes:g} minutes (the plan has {plan.minutes:g}).")
    if request.bpm is not None and plan.bpm != request.bpm:
        errors.append(f"Keep the requested tempo of {request.bpm} BPM (the plan has {plan.bpm}).")
    return errors


def validate_plan(data: Any) -> tuple[ArrangementPlan | None, list[str]]:
    """Pydantic validation plus check_plan(); (plan, []) when valid, (None or plan, errors) otherwise."""
    try:
        plan = ArrangementPlan.model_validate(data)
    except ValidationError as exc:
        return None, [validation_error_text(exc).removeprefix("ERROR: ")]
    return plan, check_plan(plan)


def plan_rounds(messages: Sequence[AnyMessage]) -> int:
    """Planner LLM answers with tool calls since the last user / reminder message."""
    rounds = 0
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            break
        if isinstance(message, AIMessage) and message.tool_calls:
            rounds += 1
    return rounds


def last_plan_ai_message(state: AgentState) -> AIMessage | None:
    """The newest planner message if it is an AIMessage."""
    messages = state.get("plan_messages") or []
    if messages and isinstance(messages[-1], AIMessage):
        return messages[-1]
    return None


def make_planner(ctx: NodeContext) -> Callable[[AgentState, RunnableConfig], dict[str, Any]]:
    """The planner node, bound to the graph's planner model and prompt."""
    planner_prompt, planner_model = ctx.planner_prompt, ctx.planner_model
    auto_style_lookup, call_llm = ctx.auto_style_lookup, ctx.call_llm
    context_messages = ctx.context_messages

    def planner(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        """Ask the LLM for an arrangement plan, starting from the style template. Before the first
        planner call the style of the request is looked up once (auto style lookup)."""
        request = _request(state)
        looked_up, style_update = auto_style_lookup(state, str(request.style), config)
        # Transient like the agent's language / memory messages: sent with every call, never stored
        context = HumanMessage(content=plan_context_message(request, _template_for(request)))
        language = HumanMessage(content=plan_language_message(ctx.reply_language(state)))  # Step 74
        # Step 72: as for the loop agent, the request and the latest plan messages only
        history = [*limit_context(state.get("plan_messages") or [], context_messages), *looked_up]
        messages = [SystemMessage(content=planner_prompt), *history, context, language]
        response, counted = call_llm(planner_model, messages)
        return {"plan_messages": [*looked_up, response], "status": "running", **style_update, **counted}

    return planner


def plan_failed(state: AgentState, messages: list[AnyMessage], error: str) -> dict[str, Any]:
    """Count a failed plan; after MAX_PLAN_ATTEMPTS use the style template instead."""
    attempts = state.get("plan_attempts", 0) + 1
    update: dict[str, Any] = {"plan_messages": messages, "plan_attempts": attempts, "last_error": error}
    if attempts < MAX_PLAN_ATTEMPTS:
        update["status"] = "running"
        return update
    request = _request(state)
    fallback = _template_for(request)
    logger.warning("Planner failed %d times, using the %s template", attempts, request.style)
    update["plan"] = fallback.model_dump(mode="json")
    update["plan_explanation"] = prompts.PLAN_FALLBACK_TEMPLATE.format(
        attempts=attempts, style=request.style, minutes=fallback.minutes, bpm=fallback.bpm
    )
    update["plan_errors"] = []
    update["status"] = AWAITING_PLAN
    return update


def plan_retry(state: AgentState) -> dict[str, Any]:
    """No submit_plan: plain text, or too many search rounds. Counts as a failed plan."""
    message = last_plan_ai_message(state)
    calls = message.tool_calls if message is not None else []
    # Every tool call needs an answer, or the next LLM request is invalid
    messages: list[AnyMessage] = [
        ToolMessage(content="Skipped: tool round limit reached.", tool_call_id=c["id"]) for c in calls
    ]
    text = prompts.PLAN_TOOL_LIMIT if calls else prompts.PLAN_REMINDER
    messages.append(HumanMessage(content=text))
    return plan_failed(state, messages, "tool round limit" if calls else "no tool call")


def plan_check(state: AgentState) -> dict[str, Any]:
    """Validate the submitted plan (schema, check_plan, requested style / length / tempo)."""
    message = last_plan_ai_message(state)
    assert message is not None
    submit = [c for c in message.tool_calls if c["name"] == PLAN_TOOL_NAME][-1]

    plan: ArrangementPlan | None = None
    explanation = ""
    try:
        args = SubmitPlanArgs.model_validate(submit["args"])
    except ValidationError as exc:
        # Back to the planner as the tool result, counted as a failed plan (plan_failed below)
        errors = [validation_error_text(exc).removeprefix("ERROR: "), required_args_text(PLAN_TOOL_NAME, SubmitPlanArgs)]
    else:
        plan = ArrangementPlan.model_validate(args.model_dump(exclude={"explanation"}))
        explanation = args.explanation.strip()
        request = _request(state)
        errors = check_plan(plan, request.block_bars) + request_errors(plan, request)

    feedback = (
        prompts.PLAN_ERRORS_TEMPLATE.format(errors="\n".join(f"- {e}" for e in errors))
        if errors
        else PLAN_OK_TEXT
    )
    tool_messages: list[AnyMessage] = [
        ToolMessage(
            content=feedback if call["id"] == submit["id"] else f"Skipped: {PLAN_TOOL_NAME} was called in the same turn.",
            tool_call_id=call["id"],
        )
        for call in message.tool_calls
    ]
    if errors or plan is None:
        return plan_failed(state, tool_messages, "; ".join(errors))
    return {
        "plan_messages": tool_messages,
        "plan": plan.model_dump(mode="json"),
        "plan_explanation": explanation,
        "plan_errors": [],
        "last_error": None,
        "status": AWAITING_PLAN,
    }


def plan_approved(plan: dict[str, Any]) -> dict[str, Any]:
    return {
        "plan": plan,
        "section_index": 0,
        "section_codes": [],
        "section_stops": [],
        "plan_errors": [],
        "last_error": None,
        "status": PLAN_APPROVED,
    }


def plan_hitl(state: AgentState) -> dict[str, Any]:
    """Show the plan with its timing; the user approves, edits or rejects it."""
    current = ArrangementPlan.model_validate(state.get("plan"))
    request = _request(state)
    answer = interrupt(
        {
            "type": "plan",
            "plan": current.model_dump(mode="json"),
            "timing": [timing.model_dump() for timing in section_timing(current)],
            "explanation": state.get("plan_explanation", ""),
            "errors": list(state.get("plan_errors") or []),
            # Step 73: for the editor's length note and "Fit to length"
            "block_bars": request.block_bars,
            "requested_minutes": request.minutes,
        }
    )
    action = answer.get("action") if isinstance(answer, dict) else None
    if action not in PLAN_ACTIONS:
        raise ValueError(f"Invalid plan action {action!r}; expected one of {', '.join(PLAN_ACTIONS)}")

    if action == "approve":
        return plan_approved(current.model_dump(mode="json"))
    if action == "edit":
        # The user's own edit: only the plan rules apply (style / length may change), no LLM call
        edited, errors = validate_plan(answer.get("plan"))
        if errors or edited is None:
            return {"plan_errors": errors, "status": AWAITING_PLAN}
        return plan_approved(edited.model_dump(mode="json"))

    comment = str(answer.get("comment") or "").strip()
    update: dict[str, Any] = {
        "plan_messages": [HumanMessage(content=comment or prompts.PLAN_REJECT_WITHOUT_COMMENT)],
        "plan_attempts": 0,
        "plan_errors": [],
        "last_error": None,
        "status": "running",
    }
    if comment:  # The comment is also a user message
        update["reply_language"] = next_language(state, comment)
    return update
