"""Schema of GET /config (step 1.5): everything a client needs to build its settings forms."""

from __future__ import annotations

from pydantic import BaseModel

from renardo_loop_agent.api.schemas.sessions import SessionSettings


class RangeOut(BaseModel):
    min: int | float
    max: int | float
    step: int | float | None = None
    default: int | float | None = None


class ModelOut(BaseModel):
    id: str
    label: str
    input_usd_per_m: float
    output_usd_per_m: float
    supports_temperature: bool
    known: bool  # False: not in the price table (estimated with the highest known price)
    default: bool


class ToolOut(BaseModel):
    name: str
    description: str
    plugin: bool
    llm_tool: bool  # Offered to the LLM (False: used by the app only)
    default_enabled: bool


class StyleOut(BaseModel):
    name: str
    default_bpm: int


class FormOut(BaseModel):
    """Step 76: a form of the arrangement (ArrangementStartIn.form)."""

    name: str
    label: str
    description: str
    minutes: tuple[float, float] | None = None  # Typical length, a hint only
    default: bool


class ArrangementConfig(BaseModel):
    styles: list[StyleOut]
    forms: list[FormOut] = []
    minutes_range: RangeOut
    bpm_range: RangeOut


class ConfigOut(BaseModel):
    models: list[ModelOut]
    default_settings: SessionSettings
    tones: list[str]
    explanation_levels: list[str]
    languages: list[str]  # Step 74: choices of settings.language ("auto" = detected)
    tools: list[ToolOut]
    temperature_range: RangeOut
    max_tokens_range: RangeOut
    arrangement: ArrangementConfig
    kick_rules: list[str]
