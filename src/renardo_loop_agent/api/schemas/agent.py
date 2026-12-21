"""Schemas of the agent endpoints (step 1.6a): messages, decisions, ratings and the run result."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from renardo_loop_agent.api.schemas.sessions import ChatMessage, UsageOut

MAX_MESSAGE_CHARS = 8000
MAX_COMMENT_CHARS = 2000
MAX_CODE_CHARS = 50_000  # A rated loop is a few lines; this only bounds the request


class MessageOut(BaseModel):
    message: str  # The text after "OK:"


class MessageIn(BaseModel):
    """A chat prompt or feedback; surrounding whitespace is removed, an empty text is refused."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"examples": [{"text": "deep techno loop with rolling bass"}]},
    )

    text: str = Field(max_length=MAX_MESSAGE_CHARS)

    @field_validator("text")
    @classmethod
    def not_empty(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("The text must not be empty")
        return value


class DecisionIn(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"examples": [{"decision": "keep", "comment": "album"}]},
    )

    decision: Literal["play", "copy", "keep", "reject"]
    comment: str | None = Field(default=None, max_length=MAX_COMMENT_CHARS)  # Only used by reject


class RatingIn(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"examples": [{"code": 'k1 >> play("x...x...x...x...", dur=1/4)', "stars": 4}]},
    )

    code: str = Field(min_length=1, max_length=MAX_CODE_CHARS)  # The kept loop's code (from the confirm payload)
    stars: int = Field(ge=1, le=5)


class EventOut(BaseModel):
    node: str
    kind: str  # tool_call, tool_result, reply, error, info or notice
    text: str


class RunOut(BaseModel):
    """What a graph run left behind. A run that failed is still a 200: see `status`."""

    session_id: str
    status: str | None  # awaiting_confirm / awaiting_feedback / awaiting_plan / section_failed / done / failed / budget_exceeded ...
    last_error: str | None
    payload: dict[str, Any] | None  # The pending interrupt (None when the graph ended or the run failed)
    events: list[EventOut]  # What happened during the run, in order
    infos: list[str]  # The "info" events (e.g. a restored kick line)
    messages: list[ChatMessage]  # The whole chat history after the run
    arrangement: dict[str, Any] | None
    usage: UsageOut | None
