"""Human-in-the-loop nodes: hitl (play / copy / keep / reject a validated proposal), play (send
the confirmed code to Renardo) and feedback (next instruction or done, loop mode)."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import interrupt

from renardo_loop_agent.agent import modification, prompts
from renardo_loop_agent.agent.nodes.arrangement import (
    section_accepted,
    with_section_comment,
)
from renardo_loop_agent.agent.nodes.common import (
    NodeContext,
    failed_or,
    new_variations,
    next_language,
)
from renardo_loop_agent.agent.state import DECISIONS, AgentState, is_arrange
from renardo_loop_agent.agent.tools import is_code_error, is_error, kick_rule_from_state
from renardo_loop_agent.memory.openings import request_style
from renardo_loop_agent.music import playback, tempo

logger = logging.getLogger(__name__)


def restriction_after_reject(state: AgentState, comment: str) -> dict[str, Any]:
    """Loop mode, Reject: the reject comment follows the same policy as a chat message.

    - A comment that asks for a whole new loop lifts the policy.
    - A restricted turn keeps its base (the loop before the turn), widened by the layers of the
      comment (Step 36).
    - An unrestricted turn (no targets so far, e.g. the first proposal or 'make it darker')
      gets the comment's targets with the rejected proposal as base: the comment is about the
      proposal the user just heard (Step 44, bug 1: before, the comment was ignored here).
    - Otherwise the base stays (removal guard and kick after Keep) and the comment is collected.
    The new proposal gets its own fix hint again."""
    if modification.wants_full_rewrite(comment):
        return {"mod_targets": [], "mod_base": "", "mod_comments": [], "mod_hint_given": False}
    targets = list(state.get("mod_targets") or [])
    comments = [*(state.get("mod_comments") or []), *([comment] if comment else [])]
    if targets:
        # Step 59: with the turn's loop, so "add a pad ... the hats" does not widen to the hats
        base = str(state.get("mod_base") or state.get("code") or "")
        extra = [layer for layer in modification.comment_targets(comment, base) if layer not in targets]
        return {"mod_targets": [*targets, *extra], "mod_comments": comments, "mod_hint_given": False}
    rejected = str(state.get("code") or "")
    new_targets = modification.restriction_for(comment, rejected) if comment else []
    if new_targets:
        return {"mod_targets": new_targets, "mod_base": rejected, "mod_comments": comments, "mod_hint_given": False}
    return {"mod_targets": [], "mod_comments": comments, "mod_hint_given": False}


def make_hitl(ctx: NodeContext) -> Callable[[AgentState, RunnableConfig], dict[str, Any]]:
    """The hitl node, bound to the graph's Keep hook (long-term memory)."""
    remember = ctx.remember

    def hitl(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        """Ask the user to play, copy, keep or reject the validated code."""
        payload: dict[str, Any] = {
            "type": "confirm",
            "code": state["code"],
            "explanation": state.get("explanation", ""),
            "player_notes": list(state.get("player_notes") or []),  # Step 54; missing: []
            "restored_players": list(state.get("restored_players") or []),  # Step 55; missing: []
            "direction_fixes": list(state.get("direction_fixes") or []),  # Step 56; missing: []
            "restored_params": list(state.get("restored_params") or []),  # Step 57; missing: []
            "kick_rhythm_fix": state.get("kick_rhythm_fix"),  # Step 59; None: the kick was fine
            "tempo": state.get("loop_bpm"),  # Step 58: loop tempo; None in arrangement mode / old checkpoints
            "next_idea": state.get("next_idea", ""),
            "play_enabled": state.get("play_enabled", False),
        }
        # A play that failed in the environment (e.g. SuperCollider not running): shown, no retry
        play_error = state.get("last_error") if state.get("decision") == "play" else None
        if play_error:
            payload["play_error"] = play_error
        if is_arrange(state):  # True right after a successful play preview of this proposal
            payload["played"] = state.get("decision") == "play" and not play_error
        answer = interrupt(payload)
        decision = answer.get("decision") if isinstance(answer, dict) else None
        if decision not in DECISIONS:
            raise ValueError(f"Invalid decision {decision!r}; expected one of {', '.join(DECISIONS)}")
        if decision == "play" and not state.get("play_enabled", False):
            decision = "copy"  # Copy-only mode

        comment = str(answer.get("comment") or "").strip()
        update: dict[str, Any] = {"decision": decision, "feedback": comment or None}
        if decision in ("keep", "copy") and is_arrange(state):
            # Section accepted: store it and move on; no long-term memory in arrangement mode
            update.update(section_accepted(state))
        elif decision == "keep":
            update["kick_fixed"] = True  # From now on the variations leave the kick alone
            # Long-term memory: the agent learns from loops the user liked. state["code"] is
            # only set after validation, so only safe code gets here. Never blocks Keep.
            thread_id = str((config.get("configurable") or {}).get("thread_id", ""))
            try:
                remember(dict(state), thread_id)
            except Exception:  # A custom keep_loop that raises must not break Keep either
                logger.exception("keep_loop failed for thread %s", thread_id)
        if decision in ("keep", "copy") and not is_arrange(state):
            update["kept_code"] = str(state.get("code") or "")  # Step 59: stays after a duplicate dead end
        if decision == "reject":
            # Back to the agent for a new proposal, with a fresh attempt budget
            update["messages"] = [HumanMessage(content=comment or prompts.REJECT_WITHOUT_COMMENT)]
            update["attempts"] = 0
            update["last_error"] = None
            update["status"] = "running"
            if comment:  # The comment is also a user message
                update["reply_language"] = next_language(state, comment)
            if comment and is_arrange(state):
                # Collected: every wish of this section stays (a reject without comment keeps them)
                update.update(with_section_comment(state, comment))
            if not is_arrange(state):
                update.update(restriction_after_reject(state, comment))
                if comment:  # Step 58: "135 bpm i said to you!" sets the loop tempo
                    update["loop_bpm"] = tempo.loop_tempo(comment, request_style(comment), state.get("loop_bpm"))
            # New proposal, new variations (loop mode: they know whether the user asked about the kick)
            update["variations"] = new_variations(state, update.get("mod_comments"))
        return update

    return hitl


def play(state: AgentState) -> dict[str, Any]:
    """Play the confirmed code through playback (the play_code tool).

    Arrangement: first stop the players of the code playing now that this proposal does not
    set, e.g. a player of a rejected preview. Loop mode sends the code as before."""
    arrange = is_arrange(state)
    # Step 58: the loop tempo (arrangement: the plan's tempo) goes to Renardo before the code
    bpm = tempo.tempo_bpm(tempo.plan_tempo(state) if arrange else state.get("loop_bpm"))
    result = playback.play(state["code"], kick_rule_from_state(state), stop_previous=arrange, bpm=bpm)
    if not is_error(result):
        if arrange:
            # Only a preview: back to hitl for the same section, keep or reject decides.
            # decision stays "play", so hitl can tell the user the code is playing.
            return {"last_error": None, "status": "awaiting_confirmation"}
        # Played and accepted: the loop that stays after a duplicate dead end (Step 59)
        return {"last_error": None, "status": "awaiting_feedback", "kept_code": state["code"]}

    if not is_code_error(result):
        # Environment problem (SuperCollider not running, runtime not ready, ...): the LLM
        # cannot fix it, so no retry and no attempt; the user sees it on the proposal
        return {"last_error": result, "status": "awaiting_confirmation"}
    update = {
        "messages": [HumanMessage(content=prompts.PLAY_ERROR_TEMPLATE.format(error=result))],
        "last_error": result,
    }
    return failed_or(update, state.get("attempts", 0) + 1, "running", arrange)


def feedback(state: AgentState) -> dict[str, Any]:
    """Wait for the next user instruction, or end the session (loop mode only).

    Arrangement: 'done' does not end the arrangement (only the front end can cancel it);
    it is passed on as a normal comment for the current section."""
    answer = interrupt({"type": "feedback"})
    if not isinstance(answer, dict):
        raise TypeError("Feedback resume value must be a dict")
    if answer.get("done"):
        if not is_arrange(state):
            return {"status": "done"}
        answer = {"feedback": str(answer.get("feedback") or "done")}

    text = str(answer.get("feedback") or "").strip()
    if not text:
        raise ValueError("Feedback resume value needs 'feedback' text or 'done': true")
    if is_arrange(state):
        return with_section_comment(state, text) | user_turn_update(state, text)
    return loop_turn_update(state, text)


def user_turn_update(state: AgentState, text: str) -> dict[str, Any]:
    """The state update for a new user message: the message, a fresh attempt budget, new
    variations, status running. Code, history and memory flags stay."""
    return {
        "messages": [HumanMessage(content=text)],
        "feedback": text,
        "attempts": 0,
        "last_error": None,
        "decision": None,
        "reply": None,
        "reply_language": next_language(state, text),
        "variations": new_variations(state, [text]),  # New proposal, new variations
        "status": "running",
    }


def loop_turn_update(state: AgentState, text: str) -> dict[str, Any]:
    """Loop mode: a new user message about the current loop. Used by the feedback node and to
    continue a session whose graph has ended (failed or done, Step 45), so both behave the same.
    Modification policy: only the instruments this comment targets may change, no player
    disappears unasked, and after the first Keep the kick stays unless the comment names it."""
    loop_bpm = {"loop_bpm": tempo.loop_tempo(text, request_style(text), state.get("loop_bpm"))}  # Step 58
    return modification.policy_state(text, str(state.get("code") or "")) | user_turn_update(state, text) | loop_bpm
