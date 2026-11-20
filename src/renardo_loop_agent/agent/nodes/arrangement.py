"""Arrangement-mode nodes: next_section (start the next section of the approved plan or finish)
and section_failed (wait for a retry), plus the section helpers the other nodes use (section
message, collected comments, accepted sections)."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage
from langgraph.types import interrupt

from renardo_loop_agent.agent import prompts
from renardo_loop_agent.agent.nodes.common import new_variations, next_language
from renardo_loop_agent.agent.state import (
    ARRANGEMENT_DONE,
    SECTION_ACTIONS,
    SECTION_FAILED,
    AgentState,
)
from renardo_loop_agent.music.arrangement import (
    LAYER_PLAYER_PREFIX,
    ArrangementPlan,
    layer_player,
    section_timing,
    stop_lines,
)


def _clock(seconds: float) -> str:
    """92.3 -> '1:32'."""
    total = round(seconds)
    return f"{total // 60}:{total % 60:02d}"


def section_context_message(state: AgentState) -> str:
    """The transient section message: which section to build, its timing, layers, kick rule,
    notes and the previous section's code as the base."""
    plan = ArrangementPlan.model_validate(state.get("plan"))
    index = state.get("section_index", 0)
    section = plan.sections[index]
    timing = section_timing(plan)[index]
    codes = state.get("section_codes") or []
    previous_code = codes[index - 1] if 0 < index <= len(codes) else ""
    previous = (
        prompts.PREVIOUS_SECTION_TEMPLATE.format(code=previous_code.strip())
        if previous_code.strip()
        else prompts.NO_PREVIOUS_SECTION
    )
    return prompts.SECTION_CONTEXT_TEMPLATE.format(
        prefix=prompts.SECTION_CONTEXT_PREFIX,
        index=index + 1,
        total=len(plan.sections),
        style=plan.style,
        name=section.name,
        start_bar=timing.start_bar,
        end_bar=timing.end_bar,
        bars=section.bars,
        start=_clock(timing.start_s),
        end=_clock(timing.start_s + timing.duration_s),
        layers=", ".join(
            f"{layer} ({layer_player(layer)})" if layer in LAYER_PLAYER_PREFIX else layer for layer in section.layers
        ),
        kick=prompts.SECTION_KICK_RULES[section.kick_rule],
        notes=section.notes or "-",
        previous=previous,
        comment=section_comment_text(state),
    )


def section_comments_of(state: AgentState) -> list[str]:
    """The user's comments for the current section, oldest first. A checkpoint from before the
    list existed only has section_comment (the latest comment): it becomes a one-item list."""
    comments = state.get("section_comments")
    if comments is not None:
        return list(comments)
    legacy = (state.get("section_comment") or "").strip()
    return [legacy] if legacy else []


def with_section_comment(state: AgentState, comment: str) -> dict[str, Any]:
    """State update that appends a comment to the section's comments (never drops older ones)."""
    return {"section_comments": [*section_comments_of(state), comment]}


def section_comment_text(state: AgentState) -> str:
    """The comment part of the section message: all comments of the section and their rules."""
    comments = [c.strip() for c in section_comments_of(state) if c.strip()]
    if not comments:
        listed = prompts.NO_SECTION_COMMENT
    else:
        numbered = "\n".join(f"{number}. {comment}" for number, comment in enumerate(comments, 1))
        listed = f"{prompts.SECTION_COMMENTS_HEADER}\n{numbered}"
    return f"{listed}\n{prompts.SECTION_COMMENT_RULES}"


def has_section_proposal(state: AgentState) -> bool:
    """True if the agent has submitted code for the current section (state["code"] is no longer
    the previous section's code that next_section put there)."""
    index = state.get("section_index", 0)
    codes = state.get("section_codes") or []
    previous_code = codes[index - 1] if 0 < index <= len(codes) else ""
    code = state.get("code", "")
    return bool(code.strip()) and code != previous_code


def section_accepted(state: AgentState) -> dict[str, Any]:
    """Store the accepted code and its stop lines for the current section, move to the next."""
    index = state.get("section_index", 0)
    codes = list(state.get("section_codes") or [])
    stops = list(state.get("section_stops") or [])
    previous_code = codes[index - 1] if 0 < index <= len(codes) else ""
    codes[index:] = [state["code"]]  # Replace, never append twice for one section
    stops[index:] = [stop_lines(previous_code, state["code"])]
    return {"section_codes": codes, "section_stops": stops, "section_index": index + 1}


def next_section(state: AgentState) -> dict[str, Any]:
    """Start the section at section_index, or finish when all sections are accepted."""
    plan = ArrangementPlan.model_validate(state.get("plan"))
    index = state.get("section_index", 0)
    if index >= len(plan.sections):
        return {"status": ARRANGEMENT_DONE}
    codes = state.get("section_codes") or []
    update = {
        # The previous section is the base; the system prompt shows it as the current code
        "code": codes[index - 1] if 0 < index <= len(codes) else "",
        "explanation": "",
        "next_idea": "",
        "attempts": 0,
        "last_error": None,
        "decision": None,
        "feedback": None,
        "reply": None,
        "section_comments": [],  # Comments belong to the section they were made in
        "section_comment": None,  # Old checkpoints: drop the single comment as well
        "kick_restored": False,
        "status": "running",
    }
    update["variations"] = new_variations(state)  # New section: picked for its kick_rule
    return update


def section_failed(state: AgentState) -> dict[str, Any]:
    """A section failed MAX_ATTEMPTS times: wait for retry, the arrangement stays active.

    Resume value {"action": "retry", "comment": "..."}: a fresh attempt budget for the same
    section; the comment is treated like a reject comment. Quitting is the front end's job
    (it simply does not resume)."""
    index = state.get("section_index", 0)
    answer = interrupt(
        {"type": SECTION_FAILED, "error": state.get("last_error") or "", "section": index + 1}
    )
    action = answer.get("action") if isinstance(answer, dict) else None
    if action not in SECTION_ACTIONS:
        raise ValueError(f"Invalid section action {action!r}; expected one of {', '.join(SECTION_ACTIONS)}")
    comment = str(answer.get("comment") or "").strip()
    update: dict[str, Any] = {
        "messages": [HumanMessage(content=comment or prompts.SECTION_RETRY_WITHOUT_COMMENT)],
        "attempts": 0,
        "last_error": None,
        "decision": None,
        "status": "running",
        "variations": new_variations(state),
    }
    if comment:
        update["reply_language"] = next_language(state, comment)
        update.update(with_section_comment(state, comment))
    return update
