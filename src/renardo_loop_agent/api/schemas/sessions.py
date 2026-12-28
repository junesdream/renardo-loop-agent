"""Schemas of the session endpoints (step 1.5, docs/v2/api.md section 3).

SessionSettingsIn is what a client may send (every field optional, unknown fields refused);
which model and which tools exist is checked in api/session_settings.py, because that list is
only known at run time.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from renardo_loop_agent.agent.language import LanguageSetting
from renardo_loop_agent.agent.prompts import ExplanationLevel, Tone
from renardo_loop_agent.core import settings as core_settings
from renardo_loop_agent.core.ui_defaults import TEMPERATURE_RANGE

MAX_TOKENS_MIN, MAX_TOKENS_MAX = core_settings.MAX_TOKENS_RANGE


class SessionSettingsIn(BaseModel):
    """Changes to the session settings; a field that is missing or null stays as it is."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {"model": "anthropic/claude-haiku-5.5", "explanation": "short", "tone": "friendly"},
            ]
        },
    )

    model: str | None = Field(default=None, min_length=1, max_length=200)
    temperature: float | None = Field(default=None, ge=TEMPERATURE_RANGE[0], le=TEMPERATURE_RANGE[1])
    max_tokens: int | None = Field(default=None, ge=MAX_TOKENS_MIN, le=MAX_TOKENS_MAX)
    explanation: ExplanationLevel | None = None
    tone: Tone | None = None
    language: LanguageSetting | None = None  # Step 74: "auto" detects the reply language
    tools: list[str] | None = Field(default=None, max_length=50)


class SessionSettings(BaseModel):
    """The settings a session runs with (all fields set)."""

    model: str
    temperature: float
    max_tokens: int
    explanation: ExplanationLevel
    tone: Tone
    language: LanguageSetting = "auto"
    tools: list[str]


class SessionCreateIn(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"examples": [{"settings": {"model": "anthropic/claude-haiku-5.5"}}]},
    )

    settings: SessionSettingsIn | None = None  # Missing fields use the defaults of GET /config


class SessionPatchIn(BaseModel):
    """At least one field. title: "" resets to the first prompt, null / missing = unchanged."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"examples": [{"title": "Deep techno ideas", "favorite": True}]},
    )

    title: str | None = Field(default=None, max_length=1000)
    favorite: bool | None = None
    settings: SessionSettingsIn | None = None  # Merged into the stored settings


class SessionSummary(BaseModel):
    id: str
    title: str  # The first prompt (shortened)
    custom_title: str | None
    favorite: bool
    mode: str | None  # "loop", "arrange", or None while nothing has run
    stage: str | None  # Arrangement stage ("plan", "section 3/6", "done", ...); None in loop mode
    created_at: str
    updated_at: str


class ChatMessage(BaseModel):
    role: str
    text: str
    code: str | None = None
    note: str | None = None
    info: bool = False


class PluginActionOut(BaseModel):
    name: str
    label: str
    message: str
    help: str


class UsageOut(BaseModel):
    input_tokens: int
    output_tokens: int
    cost_usd: float
    calls: int
    budget_usd: float
    exceeded: bool
    model: str


class SessionDetail(SessionSummary):
    settings: SessionSettings
    messages: list[ChatMessage]
    payload: dict[str, Any] | None  # The pending interrupt (code card, feedback, plan, failed section)
    status: str | None
    last_error: str | None
    arrangement: dict[str, Any] | None
    plugin_actions: list[PluginActionOut]
    usage: UsageOut | None
