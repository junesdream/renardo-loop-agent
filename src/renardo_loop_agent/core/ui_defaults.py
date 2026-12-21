"""Defaults, ranges and help texts shared by the Streamlit UI and the API.

No Streamlit import: ui/dev.py, ui/arrangement.py, app.py and api/session_settings.py all read
their defaults from here, so the two front ends cannot drift apart. The plugin registry is read
from agent.tools when a function is called (not at import time), so a plugin that a test adds to
tools.PLUGINS is seen. Nothing in agent/ imports this module, so there is no import cycle.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from renardo_loop_agent.agent import tools
from renardo_loop_agent.agent.prompts import DEFAULT_TONE
from renardo_loop_agent.core import llm, settings
from renardo_loop_agent.music.arrangement import load_templates

DEFAULT_EXPLANATION = "short"  # First of prompts.EXPLANATION_LEVELS

TEMPERATURE_RANGE = (0.0, 1.0)
TEMPERATURE_STEP = 0.1

# Arrangement form: length in minutes and an optional own BPM
MIN_MINUTES, MAX_MINUTES, DEFAULT_MINUTES = 3, 10, 6
MIN_BPM, MAX_BPM = 100, 180

# One line per tool switch (developer settings, GET /config)
TOOL_HELP = {
    "search_sounds": "RAG search in the sound library",
    "search_docs": "RAG search in the Renardo docs",
    "validate_code": "Code guard as an LLM tool (validate always runs the guard)",
    "play_code": "Off: copy mode (no ▶ Play, no stop_playback)",
    "save_track": "Off: Save in the sidebar is disabled",
    "lookup_style_info": "Wikipedia background on a style (external, cached 7 days); off: not offered to the LLM",
}


def model_options() -> list[str]:
    """The app's model choices (no judge-only models), plus CHAT_MODEL from .env if it is not
    one of them."""
    options = list(settings.app_model_choices())
    configured = llm.default_chat_model()
    if configured not in options:
        options.append(configured)
    return options


def usable_model(model: str | None) -> str:
    """`model` if the app offers it now (model_options()), else the current default model.

    The one place that turns a stored or leftover model (a session's settings JSON, a widget value
    from before the model list changed) into one that can be used: retired models, empty values
    and anything unknown fall back to llm.default_chat_model()."""
    return model if model and model in model_options() else llm.default_chat_model()


def default_tools() -> tuple[str, ...]:
    """The core switches and the plugins that are on by default."""
    return settings.TOOL_SWITCHES + tuple(name for name, spec in tools.PLUGINS.items() if spec.default_enabled)


def default_settings() -> dict[str, Any]:
    """What a user without DEV_MODE gets (model, temperature, max tokens, tools)."""
    return {
        "model": llm.default_chat_model(),
        "temperature": settings.DEFAULT_TEMPERATURE,
        "max_tokens": settings.DEFAULT_MAX_TOKENS,
        "tools": default_tools(),
    }


def default_session_settings() -> dict[str, Any]:
    """default_settings() plus the persona (tone, explanation level): everything a session stores."""
    return {**default_settings(), "explanation": DEFAULT_EXPLANATION, "tone": DEFAULT_TONE}


@dataclass(frozen=True)
class StyleInfo:
    """One style of the start screen: what the cards (Streamlit) and a GET /styles list show."""

    name: str  # The style value, e.g. "berlin_minimal"
    label: str  # For people: "berlin minimal"
    description: str
    bpm: int  # Typical tempo (the arrangement template's default)


def style_overview() -> list[StyleInfo]:
    """All styles with description and typical BPM, from the arrangement templates (which must
    match sound_library.STYLES, see load_templates), in the order of the template file."""
    return [
        StyleInfo(name, name.replace("_", " "), template.description, template.default_bpm)
        for name, template in load_templates().items()
    ]


def loop_starter_prompt(style: str) -> str:
    """The chat message a style card sends in loop mode, e.g. 'hypnotic techno loop at 130 bpm'."""
    info = next(item for item in style_overview() if item.name == style)
    return f"{info.label} techno loop at {info.bpm} bpm"
