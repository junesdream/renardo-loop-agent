"""Schemas of the arrangement endpoints (step 1.6b, docs/v2/api.md section 3).

The ranges (minutes, BPM) come from core/ui_defaults.py, like the Streamlit form. The examples
are valid as they are, so Swagger's "Try it out" works unchanged (a test checks them, including
the plan examples against the plan check).
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from renardo_loop_agent.api.schemas.playback import PlaybackStatusOut
from renardo_loop_agent.core.ui_defaults import (
    MAX_BPM,
    MAX_MINUTES,
    MIN_BPM,
    MIN_MINUTES,
)
from renardo_loop_agent.music.arrangement import (
    DEFAULT_BLOCK_BARS,
    DEFAULT_FORM,
    BlockBars,
    FormName,
)
from renardo_loop_agent.rag.sound_library import Style

MAX_COMMENT_CHARS = 2000

EXAMPLE_PLAN: dict[str, Any] = {
    "style": "hypnotic",
    "bpm": 130,
    "minutes": 3,
    "sections": [
        {"name": "main", "bars": 48, "layers": ["kick", "hihat"], "kick_rule": "four_on_floor"},
        {"name": "breakdown", "bars": 16, "layers": ["hihat"], "kick_rule": "none"},
        {"name": "main", "bars": 32, "layers": ["kick", "bass"], "kick_rule": "four_on_floor"},
    ],
}


class ArrangementStartIn(BaseModel):
    """Plan a whole track in an empty session; the planner runs until the plan waits for you."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {"style": "hypnotic", "minutes": 5, "bpm": 130, "block_bars": 16, "form": "peak_time"},
                {"style": "acid", "minutes": 6, "message": "start with a long intro"},
            ]
        },
    )

    style: Style
    minutes: float = Field(ge=MIN_MINUTES, le=MAX_MINUTES)
    bpm: int | None = Field(default=None, ge=MIN_BPM, le=MAX_BPM)  # null: the style's default tempo
    message: str = Field(default="", max_length=1000)  # An optional wish for the planner
    block_bars: BlockBars = DEFAULT_BLOCK_BARS  # Step 73: every planned section is a multiple of it
    form: FormName = DEFAULT_FORM  # Step 76: the template form the planner starts from (GET /config: forms)


class PlanActionIn(BaseModel):
    """Answer to the pending plan. An edit sends the whole plan (style, bpm, minutes, sections)."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {"action": "approve"},
                {"action": "reject", "comment": "longer breakdown"},
                {"action": "edit", "plan": EXAMPLE_PLAN},
            ]
        },
    )

    action: Literal["approve", "edit", "reject"]
    plan: dict[str, Any] | None = None  # Required for edit
    comment: str | None = Field(default=None, max_length=MAX_COMMENT_CHARS)  # Only used by reject

    @model_validator(mode="after")
    def edit_needs_a_plan(self) -> PlanActionIn:
        if self.action == "edit" and self.plan is None:
            raise ValueError("An edit needs the edited plan in the field `plan`")
        return self


class PlanValidateIn(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [{"plan": EXAMPLE_PLAN}]})

    plan: dict[str, Any]


class PlanValidateOut(BaseModel):
    valid: bool
    errors: list[str]  # What is wrong with the plan; empty when valid


class RetryIn(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [{"comment": "keep it simple"}]})

    comment: str | None = Field(default=None, max_length=MAX_COMMENT_CHARS)


class AutoplayOut(PlaybackStatusOut):
    """The playback status right after auto-play started, plus the finished sections it skips."""

    notes: list[str]
