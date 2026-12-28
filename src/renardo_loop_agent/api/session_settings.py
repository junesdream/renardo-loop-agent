"""Session settings of the API: defaults, validation and the agent session built from them.

The settings of a session are stored as JSON in sessions.settings (memory/sessions.py) when it is
created and read on every request, so the client does not resend them (docs/v2/api.md, decision 1).
The defaults and ranges come from core/ui_defaults.py, the same module the Streamlit UI uses.

- effective_settings(stored): the defaults, overridden by what is stored. Lenient (nothing is
  validated), so an old row can always be read; only a model that is no longer offered is replaced
  by the current default (ui_defaults.usable_model). NULL (sessions from before the API) = defaults.
- resolve_settings(changes, base): `base` (stored or defaults) plus the client's changes, checked
  against the models and tools that exist now; ApiError 422 with the field name otherwise.
- build_session(settings, user_id, thread_id): agent.create_session with the same arguments the
  Streamlit app derives from its sidebar (play_code on = play enabled, stop_playback follows it).
"""

from __future__ import annotations

from typing import Any

from renardo_loop_agent.agent import session as agent
from renardo_loop_agent.agent import tools
from renardo_loop_agent.api.errors import ApiError
from renardo_loop_agent.core import settings as core_settings
from renardo_loop_agent.core.ui_defaults import (
    default_session_settings,
    model_options,
    usable_model,
)

SETTING_KEYS = ("model", "temperature", "max_tokens", "explanation", "tone", "language", "tools")


def allowed_tools() -> tuple[str, ...]:
    """Every tool switch there is: the core switches, then the plugins (in load order)."""
    return core_settings.TOOL_SWITCHES + tuple(tools.PLUGINS)


def effective_settings(stored: dict[str, Any] | None) -> dict[str, Any]:
    """Defaults overridden by the stored settings; unknown keys are dropped, nothing is validated."""
    defaults = default_session_settings()
    merged = {key: (stored or {}).get(key, defaults[key]) for key in SETTING_KEYS}
    merged["tools"] = list(merged["tools"])
    merged["model"] = usable_model(merged["model"])
    return merged


def _invalid(field: str, message: str) -> ApiError:
    return ApiError(422, "validation_error", message, {"field": f"settings.{field}"})


def resolve_settings(changes: dict[str, Any], base: dict[str, Any] | None = None) -> dict[str, Any]:
    """`base` with `changes` applied (a dict of the fields the client set), validated."""
    merged = {**effective_settings(base), **changes}
    models = model_options()
    if merged["model"] not in models:
        raise _invalid("model", f"Unknown model {merged['model']!r}. Choose one of: {', '.join(models)}.")
    names = [str(name) for name in merged["tools"]]
    allowed = allowed_tools()
    unknown = sorted(set(names) - set(allowed))
    if unknown:
        raise _invalid("tools", f"Unknown tool(s): {', '.join(unknown)}. Choose from: {', '.join(allowed)}.")
    merged["tools"] = [name for name in allowed if name in set(names)]  # Canonical order, no duplicates
    merged["temperature"] = round(float(merged["temperature"]), 1)  # Steps of 0.1, like the dev slider
    return merged


def build_session(settings: dict[str, Any], user_id: str, thread_id: str | None = None) -> agent.Session:
    """A new agent session (no thread_id) or the saved one, with these settings. Raises
    llm.LLMConfigError without an API key."""
    enabled = set(settings["tools"])
    play_enabled = "play_code" in enabled
    if play_enabled:
        enabled.add("stop_playback")  # Follows play_code, not a switch of its own
    return agent.create_session(
        play_enabled=play_enabled,
        model=settings["model"] or None,
        temperature=settings["temperature"],
        max_tokens=settings["max_tokens"],
        enabled_tools=enabled,
        explanation=settings["explanation"],
        tone=settings["tone"],
        language=settings["language"],
        thread_id=thread_id,
        user_id=user_id,
    )
