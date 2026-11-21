"""The validate node: checks a submit_code proposal before the user sees it. Code guard, kick
auto-repair and plan-layer check (arrangement), modification policy (loop: fix hint, then
restore), repeat / opening checks, and retry counting (failed_or)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from langchain_core.messages import AIMessage, AnyMessage, ToolMessage
from pydantic import ValidationError

from renardo_loop_agent.agent import modification
from renardo_loop_agent.agent.graph_tools import SectionCodeArgs, SubmitCodeArgs
from renardo_loop_agent.agent.nodes.arrangement import section_comments_of
from renardo_loop_agent.agent.nodes.common import (
    NodeContext,
    failed_or,
    is_opening,
    last_ai_message,
    opening_style,
)
from renardo_loop_agent.agent.state import (
    KICK_RESTORED_NOTE,
    KICK_RESTORED_TEXT,
    PLAYERS_RESTORED_NOTE,
    SUBMIT_OK_TEXT,
    SUBMIT_TOOL_NAME,
    AgentState,
    is_arrange,
)
from renardo_loop_agent.agent.tools import kick_rule_from_state, validation_error_text
from renardo_loop_agent.memory import context as memory_context
from renardo_loop_agent.memory import loops
from renardo_loop_agent.memory.openings import too_similar
from renardo_loop_agent.music.arrangement import (
    ArrangementPlan,
    explanation_without_kick,
    kick_source_index,
    layer_errors,
    mentions_kick_in,
    needs_same_kick,
    restore_kick_line,
)
from renardo_loop_agent.security.code_guard import check_code, kick_line


def kick_repair(state: AgentState, code: str) -> str | None:
    """Arrangement: `code` with the previous section's kick line put back, or None if no repair
    is needed. Applies when the section keeps the kick (from section 2, four_on_floor, kick
    layer) and no user comment of this section mentions the kick."""
    plan = ArrangementPlan.model_validate(state.get("plan"))
    index = state.get("section_index", 0)
    codes = state.get("section_codes") or []
    if not 0 < index <= len(codes) or index >= len(plan.sections):
        return None  # First section (or no previous code): nothing to keep
    if not needs_same_kick(plan.sections[index], index) or mentions_kick_in(section_comments_of(state)):
        return None
    # The last section with a kick: after a breakdown the kick from before it comes back
    source = kick_source_index(plan.sections, index)
    if source is None or source >= len(codes):
        return None
    return restore_kick_line(codes[source], code)


def section_layer_errors(state: AgentState, code: str) -> list[str]:
    """Arrangement: the plan's layers of the current section against the players in `code`."""
    plan = ArrangementPlan.model_validate(state.get("plan"))
    index = state.get("section_index", 0)
    if not 0 <= index < len(plan.sections):
        return []
    return layer_errors(code, list(plan.sections[index].layers), section_comments_of(state))


def _with_submit_args(message: AIMessage, call_id: str, code: str, explanation: str) -> AIMessage:
    """Copy of `message` (same id) whose submit_code call `call_id` carries `code` and
    `explanation`; other tool calls stay as they are."""
    calls = [
        {**call, "args": {**call["args"], "code": code, "explanation": explanation}} if call["id"] == call_id else call
        for call in message.tool_calls
    ]
    return message.model_copy(update={"tool_calls": calls})


def make_validate(ctx: NodeContext) -> Callable[[AgentState], dict[str, Any]]:
    """The validate node, bound to the graph's long-term memory (repeat and opening checks)."""
    mem = ctx.mem

    def validate(state: AgentState) -> dict[str, Any]:
        """Run the code guard on the submitted code."""
        message = last_ai_message(state)
        assert message is not None
        submits = [c for c in message.tool_calls if c["name"] == SUBMIT_TOOL_NAME]
        submit = submits[-1]

        # Invalid arguments (e.g. missing next_idea) come back as ERROR text, like other tools
        arrange = is_arrange(state)
        opening = is_opening(state)
        args: SubmitCodeArgs | None = None
        error: str | None = None
        kick_restored = False
        opening_retry = False
        # Modification policy (loop mode): players of layers the comment did not target, players
        # removed unasked, and the kick after the first Keep (Step 44)
        targets = [] if arrange else list(state.get("mod_targets") or [])
        base = "" if arrange else str(state.get("mod_base") or "")
        comments = list(state.get("mod_comments") or [])
        unrequested: list[str] = []
        restored_players: list[str] = []
        hint_now = False
        try:
            args = (SectionCodeArgs if arrange else SubmitCodeArgs).model_validate(submit["args"])
        except ValidationError as exc:
            error = validation_error_text(exc)
        else:
            if arrange:
                # The kick continues unless the user asked for a change: put the previous kick
                # line back instead of rejecting (no attempt). The repaired code is checked again
                # in full below, so the security checks still apply to it.
                repaired = kick_repair(state, args.code)
                if repaired is not None:
                    args = args.model_copy(update={"code": repaired})
                    kick_restored = True
            elif base:
                # Missing kick_fixed (checkpoints from before Decision 36): fixed
                kick_fixed = bool(state.get("kick_fixed", True))
                unrequested = modification.policy_violations(base, args.code, targets, comments, kick_fixed)
                if unrequested and state.get("mod_hint_given", False):
                    # The hint was given once and ignored: put those players back from the loop
                    # the comment was about (checked again in full below, like the kick repair)
                    restored = modification.restore_players(base, args.code, unrequested)
                    if restored is not None:
                        args = args.model_copy(update={"code": restored})
                        restored_players = unrequested
                    unrequested = []
            result = check_code(args.code, kick_rule=kick_rule_from_state(state))
            error = None if result.ok else result.to_feedback()
            if error is None and arrange:
                # Every planned layer needs its player, unplanned layers need a user comment
                error = "\n".join(section_layer_errors(state, args.code)) or None
            # Sections may repeat each other (e.g. outro = intro): no repeat check there
            if error is None and unrequested:
                # First time: one fix hint (an attempt, like a guard error); next time: restore
                error = modification.modification_hint(targets, unrequested)
                hint_now = True
            if error is None and not arrange and mem.is_recent_duplicate(args.code):
                error = memory_context.DUPLICATE_ERROR  # Exact repeat of a recent proposal
            if (
                error is None
                and opening
                and not state.get("opening_retried", False)
                and too_similar(args.code, mem.recent_openings(opening_style(state)))
            ):
                error = memory_context.TOO_SIMILAR_ERROR  # Exactly one retry, then accepted
                opening_retry = True

        # Every tool call needs an answer, or the next LLM request is invalid
        tool_messages: list[ToolMessage] = []
        for call in message.tool_calls:
            if call["id"] == submit["id"]:
                ok_text = f"{SUBMIT_OK_TEXT} ({KICK_RESTORED_NOTE})" if kick_restored else SUBMIT_OK_TEXT
                if restored_players:
                    ok_text = f"{SUBMIT_OK_TEXT} ({PLAYERS_RESTORED_NOTE}: {', '.join(restored_players)})"
                content = error or ok_text
            else:
                content = f"Skipped: {SUBMIT_TOOL_NAME} was called in the same turn."
            tool_messages.append(ToolMessage(content=content, tool_call_id=call["id"]))

        if args is not None and error is None:
            if not arrange:  # Arrangement sections stay out of long-term memory
                mem.record_proposal(args.code, state["messages"])
            explanation = args.explanation
            if kick_restored:
                # Sentences about the LLM's own kick change no longer fit the restored kick
                restored = kick_line(args.code)
                player = restored.player if restored is not None else ""
                explanation = explanation_without_kick(explanation, player, KICK_RESTORED_TEXT)
            if restored_players:
                explanation = modification.explanation_without_players(explanation, restored_players, targets)
            messages: list[AnyMessage] = list(tool_messages)
            if kick_restored or restored_players:
                # Same message id: add_messages replaces the stored submit_code call in place, so
                # the history (and the restored chat) shows the repaired code that was accepted,
                # with the explanation the user saw
                messages.insert(0, _with_submit_args(message, submit["id"], args.code, explanation))
            accepted: dict[str, Any] = {
                "messages": messages,
                "code": args.code,
                "explanation": explanation,
                "next_idea": args.next_idea,
                "last_error": None,
                "status": "awaiting_confirmation",
            }
            if arrange:
                accepted["kick_restored"] = kick_restored
            else:
                accepted["players_restored"] = restored_players
            if opening:
                style = opening_style(state)
                if style is None:
                    style = loops.loop_style(state["messages"])
                mem.record_opening(args.code, style)
                accepted["opening_done"] = True
            return accepted

        update: dict[str, Any] = {"messages": tool_messages, "last_error": error}
        if arrange:
            update["kick_restored"] = False
        if opening_retry:
            update["opening_retried"] = True
        if hint_now:
            update["mod_hint_given"] = True
        return failed_or(update, state.get("attempts", 0) + 1, "running", arrange)

    return validate
