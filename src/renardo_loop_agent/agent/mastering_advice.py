"""AI suggestion for the master settings (mastering step; the DSP is in music/mastering.py).

The model gets the measured metrics of the take and its style and answers with a tool call
(`MasterAdvice`, the same structured-output mechanism as submit_code / submit_plan). Its numbers
are not trusted: `clamp_settings` moves every value into the valid range, so a wild answer can
never produce a harmful master. Any failure of the LLM (no API key, budget used up, provider
error, answer that is not a tool call or not numbers) ends in the preset PRESET_FALLBACK, with the
reason in `Suggestion.warning`: the Master section keeps working without an LLM.
"""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from renardo_loop_agent.core import llm, observability
from renardo_loop_agent.music import mastering
from renardo_loop_agent.music.mastering import RANGES, Metrics

logger = logging.getLogger(__name__)

PRESET_FALLBACK = "streaming"
SUGGEST_TEMPERATURE = 0.2
SUGGEST_MAX_TOKENS = 400
REASON_CHARS = 300

SYSTEM_PROMPT = (
    "You are a mastering engineer for electronic music made with Renardo (loops and arrangements). "
    "You get the measured metrics of a finished recording and its style. Call the tool MasterAdvice "
    "once with the master settings. Ranges: "
    + "; ".join(f"{name} {low:g} to {high:g}" for name, (low, high) in RANGES.items())
    + ". Guidance: streaming releases aim at -14 LUFS, club music at about -9 LUFS; keep the true-peak "
    "ceiling at -1 dBTP or lower for streaming; raise low_cut_hz only if there is much energy below "
    "40 Hz that is not the kick; tilt_db above 0 brightens a dull mix, below 0 calms a harsh one; "
    "a high crest factor (above 14 dB) can take comp_ratio 2 to 3, a low one (below 9 dB) needs "
    "comp_ratio 1 to 1.5. Give one short reason."
)


class MasterAdvice(BaseModel):
    """Suggested master settings. Numbers outside the ranges are moved into them by the app."""

    target_lufs: float = Field(description=f"Integrated loudness goal in LUFS, {RANGES['target_lufs'][0]:g} to {RANGES['target_lufs'][1]:g}")
    ceiling_dbtp: float = Field(description=f"True-peak ceiling in dBTP, {RANGES['ceiling_dbtp'][0]:g} to {RANGES['ceiling_dbtp'][1]:g}")
    low_cut_hz: float = Field(description="High-pass cutoff in Hz, 20 to 60")
    tilt_db: float = Field(description="Tonal tilt in dB, -3 (darker) to 3 (brighter)")
    comp_threshold_db: float = Field(description="Compressor threshold in dB, -30 to 0")
    comp_ratio: float = Field(description="Compressor ratio, 1 (off) to 4")
    reason: str = Field(default="", description="One short sentence: why these settings")


class Suggestion(BaseModel):
    settings: mastering.MasterSettings
    reason: str = ""
    source: str = "ai"  # "ai", or "preset" after a fallback
    warning: str | None = None  # Why the fallback was used


def fallback(error: object) -> Suggestion:
    """The fallback preset, with the reason in `warning`."""
    return Suggestion(
        settings=mastering.PRESETS[PRESET_FALLBACK].model_copy(),
        reason=f"Preset {PRESET_FALLBACK}",
        source="preset",
        warning=f"AI suggestion not available ({error}); using the {PRESET_FALLBACK} preset.",
    )


def user_message(metrics: Metrics, style: str | None) -> str:
    return f"Style: {style or 'unknown'}\nMetrics of the recording:\n{metrics.model_dump_json(indent=2)}"


def _advice(response: Any) -> MasterAdvice:
    """The MasterAdvice of the model's tool call; ValueError if there is none."""
    calls = getattr(response, "tool_calls", None) or []
    for call in calls:
        if call.get("name") == MasterAdvice.__name__:
            return MasterAdvice.model_validate(call.get("args") or {})
    raise ValueError("the model did not call the MasterAdvice tool")


def suggest_master_settings(
    metrics: Metrics,
    style: str | None = None,
    *,
    model: str | None = None,
    usage: Any = None,
    thread_id: str = "mastering",
) -> Suggestion:
    """Master settings for a take: the LLM first, clamped to the valid ranges; a preset if the LLM
    fails. `usage` (a core.usage.UsageTracker, optional) is checked before and updated after the
    call, so the suggestion counts toward the session's budget like every other LLM call."""
    try:
        if usage is not None:
            usage.check()
        chat = llm.get_chat_model(model=model or None, temperature=SUGGEST_TEMPERATURE, max_tokens=SUGGEST_MAX_TOKENS)
        bound = chat.bind_tools([MasterAdvice], tool_choice="any")
        trace = observability.run_config(thread_id, "master", model or "", run_name="renardo-master")
        response = bound.invoke([SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=user_message(metrics, style))], config=trace)
        if usage is not None:
            usage.record(response)
        advice = _advice(response)
        settings = mastering.clamp_settings(advice.model_dump(exclude={"reason"}))
    except Exception as exc:  # LLM, network, budget, bad answer: never block mastering
        logger.warning("Master settings suggestion failed, using the %s preset: %s", PRESET_FALLBACK, exc, exc_info=True)
        return fallback(exc)
    return Suggestion(settings=settings, reason=" ".join(advice.reason.split())[:REASON_CHARS])
