"""The graph's own tools: submit_code and reply_only (loop agent), submit_plan (planner).

Only their schemas reach the LLM: the graph intercepts the calls in the validate, reply and
plan_check nodes, so the placeholder functions never run.
"""

from __future__ import annotations

import re
from typing import Any

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field, ValidationInfo, field_validator

from renardo_loop_agent.agent import prompts
from renardo_loop_agent.agent.state import (
    PLAN_TOOL_NAME,
    REPLY_TOOL_NAME,
    SUBMIT_TOOL_NAME,
)
from renardo_loop_agent.music.arrangement import ArrangementPlan

# No fixed length here: build_system_prompt() sets it per explanation level
EXPLANATION_FIELD_TEXT = (
    "Explanation of the change. Its length follows the explanation level in the system prompt."
)
NEXT_IDEA_FIELD_TEXT = "One concrete idea for the next variation of this loop, in one sentence."

# Step 54: one note per new or changed player
# Short level; validate passes the level's limit as validation context (Step 55: 50 for detailed)
WHY_MAX_WORDS = prompts.WHY_MAX_WORDS_BY_LEVEL["short"]
WHY_MAX_WORDS_CONTEXT = "why_max_words"
PLAYER_NOTES_FIELD_TEXT = (
    "One note for every player you added or changed in this proposal (in the first proposal of a "
    "loop: every player); leave out players you kept unchanged."
)
WHY_FIELD_TEXT = (
    "The player's role in the track, its sound character and why it fits the style; at most "
    + " / ".join(f"{n} words ({level} explanation level)" for level, n in prompts.WHY_MAX_WORDS_BY_LEVEL.items())
    + ". Base it on the search_sounds hits (description, mood) and the style info; "
    "do not invent facts. Do not repeat parameter values, the app adds them from the code."
)
_PLAYER_PREFIX_RE = re.compile(r"\s*([a-z][a-z0-9])(?![a-z0-9])")


class PlayerNote(BaseModel):
    """Why one player is in the loop (Step 54). The code facts are added by validate."""

    player: str = Field(description="Player name as in the code, e.g. a1.")
    instrument: str = Field(description="Instrument / layer, e.g. kick, hihat, bass, synth, pad.")
    why: str = Field(description=f"{WHY_FIELD_TEXT} {prompts.FIELD_LANGUAGE_RULE}")

    @field_validator("player")
    @classmethod
    def _player_name(cls, value: str) -> str:
        """'a1', also from 'A1' or 'a1 (pad)'; anything without a player name is an error."""
        match = _PLAYER_PREFIX_RE.match(value.lower())
        if match is None:
            raise ValueError(f"player must be a player name from the code, e.g. a1 (got {value!r})")
        return match.group(1)

    @field_validator("instrument")
    @classmethod
    def _instrument(cls, value: str) -> str:
        return value.strip()

    @field_validator("why")
    @classmethod
    def _why(cls, value: str, info: ValidationInfo) -> str:
        """Not empty; longer than the level's limit (validation context WHY_MAX_WORDS_CONTEXT,
        default WHY_MAX_WORDS) is cut (no retry for a long note)."""
        words = value.split()
        if not words:
            raise ValueError("why must not be empty")
        limit = int((info.context or {}).get(WHY_MAX_WORDS_CONTEXT, WHY_MAX_WORDS))
        if len(words) > limit:
            return " ".join(words[:limit]).rstrip(",;:") + " …"
        return " ".join(words)


class SubmitCodeArgs(BaseModel):
    """Arguments of submit_code."""

    code: str = Field(description="The COMPLETE current Renardo loop (all layers so far).")
    explanation: str = Field(description=f"{EXPLANATION_FIELD_TEXT} {prompts.FIELD_LANGUAGE_RULE}")
    next_idea: str = Field(description=f"{NEXT_IDEA_FIELD_TEXT} {prompts.FIELD_LANGUAGE_RULE}")
    # Default []: arrangement mode, old checkpoints and the evaluation work without it
    player_notes: list[PlayerNote] = Field(default_factory=list, description=PLAYER_NOTES_FIELD_TEXT)

    @field_validator("next_idea")
    @classmethod
    def _next_idea_not_empty(cls, value: str) -> str:
        """A blank idea counts as missing."""
        value = value.strip()
        if not value:
            raise ValueError("next_idea must not be empty")
        return value


def _submit_placeholder(code: str, explanation: str, next_idea: str, player_notes: Any = None) -> str:
    """Never executed: the graph intercepts submit_code calls in the validate node."""
    return "submit_code is handled by the graph."


class SectionCodeArgs(SubmitCodeArgs):
    """submit_code arguments in arrangement mode: next_idea is optional (the plan says what
    comes next), so a missing or empty next_idea is no error."""

    next_idea: str = ""

    @field_validator("next_idea")
    @classmethod
    def _next_idea_not_empty(cls, value: str) -> str:  # Overrides the loop-mode check
        return value.strip()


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


class SubmitPlanArgs(ArrangementPlan):
    """Arguments of submit_plan: the whole plan plus an explanation for the user."""

    explanation: str = Field(
        description=f"Short explanation of the arrangement for the user. {prompts.FIELD_LANGUAGE_RULE}"
    )


def _plan_placeholder(**kwargs: Any) -> str:
    """Never executed: the graph intercepts submit_plan calls in the plan_check node."""
    return "submit_plan is handled by the graph."


submit_plan_tool = StructuredTool.from_function(
    func=_plan_placeholder,
    name=PLAN_TOOL_NAME,
    description=(
        "Submit the complete arrangement plan (style, bpm, minutes, sections) with a short "
        "explanation. The user then approves, edits or rejects it. Contains no Renardo code. "
        "Always finish your turn with this tool."
    ),
    args_schema=SubmitPlanArgs,
)
