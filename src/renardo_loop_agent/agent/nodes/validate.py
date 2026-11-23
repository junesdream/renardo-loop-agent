"""The validate node: checks a submit_code proposal before the user sees it. Code guard, kick
auto-repair and plan-layer check (arrangement), modification policy (loop: restore at once if
the requested change is there, else fix hint, then restore), per-player notes (Step 54),
repeat / opening checks, and retry counting (failed_or)."""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from typing import Any

from langchain_core.messages import AIMessage, AnyMessage, ToolMessage
from pydantic import ValidationError

from renardo_loop_agent.agent import (
    direction,
    kick_rhythm,
    modification,
    player_notes,
    prompts,
)
from renardo_loop_agent.agent.graph_tools import (
    WHY_MAX_WORDS,
    WHY_MAX_WORDS_CONTEXT,
    SectionCodeArgs,
    SubmitCodeArgs,
)
from renardo_loop_agent.agent.nodes.arrangement import section_comments_of
from renardo_loop_agent.agent.nodes.common import (
    NodeContext,
    failed_or,
    is_opening,
    last_ai_message,
    opening_style,
)
from renardo_loop_agent.agent.state import (
    APP_NOTICE_NAME,
    DIRECTION_FIXED_NOTE,
    KICK_RESTORED_NOTE,
    KICK_RESTORED_TEXT,
    MAX_ATTEMPTS,
    NO_VARIATION_NOTICE,
    PARAMS_RESTORED_NOTE,
    PLAYERS_RESTORED_NOTE,
    SUBMIT_OK_TEXT,
    SUBMIT_TOOL_NAME,
    AgentState,
    is_arrange,
)
from renardo_loop_agent.agent.tools import (
    PLUGINS,
    kick_rule_from_state,
    tool_args_error,
)
from renardo_loop_agent.memory import context as memory_context
from renardo_loop_agent.memory import loops
from renardo_loop_agent.memory.openings import too_similar
from renardo_loop_agent.music import tempo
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

logger = logging.getLogger(__name__)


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


_RULE_ID_RE = re.compile(r"\bR\d+\b")


def merged_explanation(
    plugin: str, label: str, base: str, code: str, llm_text: str, undone: list[str], auto: bool
) -> str:
    """The explanation of a merged turn (Step 50), built in code: the plugin's explain_turn
    (e.g. the mix changes with rule ids and "Still open"), else one line per changed value; then
    the notes (suggested values applied, changes undone). LLM sentences are added only when
    they name no player, no layer and no rule id (they could describe changes that were dropped)."""
    spec = PLUGINS.get(plugin)
    explain = spec.explain_turn if spec is not None else None
    text = ""
    if explain is not None:
        try:
            text = explain(base, code)
        except Exception:  # Plugin code must never break a turn
            logger.exception("explain_turn of plugin %s failed; using the plain change list", plugin)
    if not text:
        lines = [
            f"- {player}: {param} {old or 'not set'} → {new or 'removed'}"
            for player, param, old, new in modification.changed_params(base, code)
        ]
        text = "\n".join(lines) or "Nothing changed."
    notes = []
    if auto:
        notes.append(modification.param_auto_note(label))
    if undone:
        notes.append(modification.param_undone_note(label, undone))
    players = sorted(modification.player_statements(base) or {})
    remarks = [] if auto else [s for s in modification.sentences_without(llm_text, players) if not _RULE_ID_RE.search(s)]
    return "\n\n".join(part for part in (text, " ".join(notes), " ".join(remarks)) if part)


def _with_submit_args(
    message: AIMessage,
    call_id: str,
    code: str,
    explanation: str,
    notes: list[dict[str, str]] | None = None,
    restored: list[dict[str, str]] | None = None,
    fixes: list[dict[str, str]] | None = None,
    reset: list[dict[str, Any]] | None = None,
    loop_tempo: dict[str, Any] | None = None,
    kick_fix: dict[str, Any] | None = None,
) -> AIMessage:
    """Copy of `message` (same id) whose submit_code call `call_id` carries `code`,
    `explanation` and, if given, the built player notes (Step 54) and the restored players
    (Step 55); other tool calls stay as they are."""
    update: dict[str, Any] = {"code": code, "explanation": explanation}
    if notes is not None:
        update["player_notes"] = notes
    if restored:
        update["restored_players"] = restored
    if fixes:
        update["direction_fixes"] = fixes
    if reset:
        update["restored_params"] = reset
    if loop_tempo:
        update["tempo"] = loop_tempo  # Step 58: the history shows the code with this tempo
    if kick_fix:
        update["kick_rhythm_fix"] = kick_fix  # Step 59: the "Kick fixed" line in the history
    calls = [
        {**call, "args": {**call["args"], **update}} if call["id"] == call_id else call for call in message.tool_calls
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
        # A plugin turn plan with allowed parameters (Step 48, e.g. a mix turn) replaces the
        # modification policy for this turn: only those keyword arguments may change
        plan = None if arrange else state.get("turn_plan")
        param_plan = plan if plan and plan.get("allowed_params") is not None and plan.get("base") else None
        allowed = frozenset(param_plan["allowed_params"]) if param_plan else frozenset()
        # Step 50: a plan with `changes` (player -> param -> suggested value) gets a parameter-level
        # merge instead of the whole-line restore: the accepted code is the turn's loop with the
        # proposal's values for exactly those pairs
        merge_plan = param_plan if param_plan and param_plan.get("changes") else None
        label = str((param_plan or {}).get("label") or "")
        merge_used = False
        merge_auto = False
        nothing_fixed = False
        unrequested: list[str] = []
        restored_players: list[str] = []
        direction_fixes: list[dict[str, str]] = []
        direction_only = False  # Step 57: every comment of the turn is a direction-only request
        restored_params: list[dict[str, Any]] = []
        kick_fix: dict[str, Any] | None = None  # Step 59: the kick was repaired to one kick per beat
        hint_now = False
        schema = SectionCodeArgs if arrange else SubmitCodeArgs
        try:
            # Step 55: the length limit of player_notes.why follows the explanation level
            why_limit = prompts.WHY_MAX_WORDS_BY_LEVEL.get(ctx.explanation, WHY_MAX_WORDS)
            args = schema.model_validate(submit["args"], context={WHY_MAX_WORDS_CONTEXT: why_limit})
        except ValidationError as exc:
            # Back to the LLM as the tool result, counted as an attempt (failed_or below)
            error = tool_args_error(SUBMIT_TOOL_NAME, exc, schema)
        else:
            if arrange:
                # The kick continues unless the user asked for a change: put the previous kick
                # line back instead of rejecting (no attempt). The repaired code is checked again
                # in full below, so the security checks still apply to it.
                repaired = kick_repair(state, args.code)
                if repaired is not None:
                    args = args.model_copy(update={"code": repaired})
                    kick_restored = True
            elif merge_plan:
                base = str(merge_plan["base"])
                changes: dict[str, dict[str, str]] = merge_plan["changes"]
                merged = modification.merge_param_changes(base, args.code, changes)
                if merged is not None:  # None: the proposal does not parse, the guard says why
                    code, undone = merged
                    if code == base and not state.get("mod_hint_given", False):
                        nothing_fixed = True  # One hint first (an attempt)
                    else:
                        if code == base:
                            # Hint given and still nothing usable: apply the suggested values
                            auto = modification.apply_param_values(base, changes)
                            if auto is not None and auto != base:
                                code, merge_auto = auto, True
                        args = args.model_copy(update={"code": code})
                        restored_players = undone
                        merge_used = True
            elif param_plan or base:
                if param_plan:
                    base = str(param_plan["base"])
                    unrequested = modification.param_violations(base, args.code, allowed)
                else:
                    # Missing kick_fixed (checkpoints from before Decision 36): fixed
                    kick_fixed = bool(state.get("kick_fixed", True))
                    unrequested = modification.policy_violations(base, args.code, targets, comments, kick_fixed)
                    if unrequested:
                        # Step 52: the requested change is there, only other players changed on
                        # top: put those back at once (no hint, no attempt) if the result passes
                        # the guard; it is checked again in full below like every proposal
                        restored = modification.restore_unrequested(base, args.code, unrequested, targets)
                        if restored is not None and check_code(restored, kick_rule=kick_rule_from_state(state)).ok:
                            args = args.model_copy(update={"code": restored})
                            restored_players = unrequested
                            unrequested = []
                if unrequested and state.get("mod_hint_given", False):
                    # The hint was given once and ignored: put those players back from the loop
                    # the comment was about (checked again in full below, like the kick repair)
                    restored = modification.restore_players(base, args.code, unrequested)
                    if restored is not None:
                        args = args.model_copy(update={"code": restored})
                        restored_players = unrequested
                    unrequested = []
                if not param_plan and not unrequested:
                    # Step 56: "quieter" / "darker" on a named instrument must move its amp / lpf
                    # that way; a wrong or missing move is fixed from the old value (no attempt).
                    # The full check_code() below runs on the fixed code.
                    # Step 57: a direction-only request ("mach die Hi-Hats etwas leiser") changes
                    # only the target parameter; the rest of the named players is reset
                    direction_only = direction.is_direction_turn(comments)
                    guarded, direction_fixes = direction.guard(base, args.code, comments, fallback=direction_only)
                    if direction_only:
                        guarded, restored_params = direction.keep_only_targets(base, guarded, comments)
                    if guarded != args.code:
                        args = args.model_copy(update={"code": guarded})
            if kick_rule_from_state(state) == "four_on_floor":
                # Step 59: exactly one kick per beat (the guard only checks that every beat has
                # one); repaired deterministically, no attempt. The full guard runs right below.
                fixed_kick, kick_fix = kick_rhythm.repair(args.code)
                if kick_fix is not None:
                    args = args.model_copy(update={"code": fixed_kick})
            result = check_code(args.code, kick_rule=kick_rule_from_state(state))
            error = None if result.ok else result.to_feedback()
            if error is None and arrange:
                # Every planned layer needs its player, unplanned layers need a user comment
                error = "\n".join(section_layer_errors(state, args.code)) or None
            # Sections may repeat each other (e.g. outro = intro): no repeat check there
            if error is None and nothing_fixed:
                error = modification.param_nothing_fixed_hint(label, merge_plan["changes"])  # type: ignore[index]
                hint_now = True
            if error is None and unrequested:
                # First time: one fix hint (an attempt, like a guard error); next time: restore
                if param_plan:
                    error = modification.param_hint(str(param_plan.get("label") or ""), allowed, unrequested)
                else:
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
                if direction_fixes:
                    fixed = ", ".join(f"{f['player']} {f['param']} {f['new']}" for f in direction_fixes)
                    ok_text += f" ({DIRECTION_FIXED_NOTE}: {fixed})"
                if kick_fix is not None:
                    ok_text += f" ({kick_rhythm.KICK_FIXED_NOTE}: {kick_fix['player']})"
                if restored_params:
                    reset = "; ".join(f"{r['player']} {', '.join(r['params'])}".strip() for r in restored_params)
                    ok_text += f" ({PARAMS_RESTORED_NOTE}: {reset})"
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
            if merge_used:
                explanation = merged_explanation(
                    str(merge_plan["plugin"]), label, base, args.code, args.explanation, restored_players, merge_auto  # type: ignore[index]
                )
            elif restored_players and param_plan:
                note = modification.param_note(str(param_plan.get("label") or ""), allowed, restored_players)
                explanation = modification.explanation_without_players(explanation, restored_players, note)
            elif restored_players:
                # Step 55: the "unchanged" note is no longer text in the explanation but its own
                # field (restored_players), shown as a small line by the UI and the CLI
                explanation = modification.explanation_without_players(explanation, restored_players)
            restored_info = modification.restored_entries(restored_players) if restored_players and not param_plan else []
            if not arrange and not param_plan:
                # Step 56: the LLM did not keep the length the level asks for (live: 3 sentences
                # on detailed, one per player); the details are in the player notes
                count = prompts.EXPLANATION_SENTENCES_BY_LEVEL.get(ctx.explanation, 1)
                explanation = modification.first_sentences(explanation, count)
            # Step 57: after a reset or fix in a direction-only turn the LLM's text describes
            # changes that are gone; a short true answer (the code part and the lines) beats a
            # long wrong one. No sentences are built here (they would not be in the user's language).
            silence = direction_only and bool(restored_params or direction_fixes or restored_players)
            if silence:
                explanation = ""
            # Step 54: one note per new or changed player, with the code part from the diff
            # (replaces the Step 53 diff sentence in the explanation). Not in arrangement mode
            # and not on plugin parameter turns (mix): their explanation lists every change.
            notes: list[dict[str, str]] | None = None
            if not arrange:
                notes = (
                    []
                    if param_plan
                    else player_notes.build_player_notes(base, args.code, args.player_notes, restored_players)
                )
                if silence:
                    notes = [{**note, "why": ""} for note in notes]
                if kick_fix is not None:
                    # Step 59: the LLM's why described the kick it wrote, not the repaired one
                    notes = [{**note, "why": ""} if note["player"] == kick_fix["player"] else note for note in notes]
            # Step 58: no tempo in the messages and no style named: the style of the proposal's
            # search_sounds calls gives the default (the style logic of the long-term memory)
            loop_bpm = None if arrange else state.get("loop_bpm")
            if isinstance(loop_bpm, dict) and loop_bpm.get("source") == tempo.SOURCE_STYLE and not loop_bpm.get("style"):
                style = loops.loop_style(state["messages"])
                if style != loops.UNKNOWN_STYLE:
                    loop_bpm = tempo.loop_tempo(None, style, loop_bpm)
            messages: list[AnyMessage] = list(tool_messages)
            if kick_restored or restored_players or merge_used or notes is not None or kick_fix is not None:
                # Same message id: add_messages replaces the stored submit_code call in place, so
                # the history (and the restored chat) shows the repaired code that was accepted,
                # with the explanation and the player notes the user saw
                messages.insert(
                    0,
                    _with_submit_args(
                        message,
                        submit["id"],
                        args.code,
                        explanation,
                        notes,
                        restored_info,
                        direction_fixes,
                        restored_params,
                        loop_bpm,
                        kick_fix,
                    ),
                )
            accepted: dict[str, Any] = {
                "messages": messages,
                "code": args.code,
                "explanation": explanation,
                "next_idea": args.next_idea,
                "last_error": None,
                "status": "awaiting_confirmation",
            }
            accepted["kick_rhythm_fix"] = kick_fix  # Step 59; None: the kick was fine
            if arrange:
                accepted["kick_restored"] = kick_restored
            else:
                accepted["players_restored"] = restored_players
                accepted["player_notes"] = notes or []
                accepted["restored_players"] = restored_info
                accepted["direction_fixes"] = direction_fixes
                accepted["restored_params"] = restored_params
                if loop_bpm is not None:
                    accepted["loop_bpm"] = loop_bpm
            if opening:
                style = opening_style(state)
                if style is None:
                    style = loops.loop_style(state["messages"])
                mem.record_opening(args.code, style)
                accepted["opening_done"] = True
            return accepted

        attempts = state.get("attempts", 0) + 1
        # Step 59: count the attempts of this turn that failed only on the duplicate check
        # (attempts == 0 before this one: a new turn, the count starts again)
        duplicates = int(state.get("duplicate_attempts", 0) or 0) if state.get("attempts", 0) else 0
        if error == memory_context.DUPLICATE_ERROR:
            duplicates += 1
        if not arrange and attempts >= MAX_ATTEMPTS and duplicates == attempts:
            # Every attempt was a repeat: no red "agent stopped". Back to the feedback state
            # with the loop from before the turn, which stays playable, and an info line.
            stays = str(state.get("kept_code") or state.get("mod_base") or state.get("code") or "")
            notice = AIMessage(content=NO_VARIATION_NOTICE, name=APP_NOTICE_NAME)
            return {
                "messages": [*tool_messages, notice],
                "code": stays,
                "last_error": None,
                "attempts": 0,
                "duplicate_attempts": 0,
                "decision": None,
                "status": "awaiting_feedback",
            }
        update: dict[str, Any] = {"messages": tool_messages, "last_error": error, "duplicate_attempts": duplicates}
        if arrange:
            update["kick_restored"] = False
        if opening_retry:
            update["opening_retried"] = True
        if hint_now:
            update["mod_hint_given"] = True
        return failed_or(update, attempts, "running", arrange)

    return validate
