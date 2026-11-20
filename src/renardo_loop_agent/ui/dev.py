"""Developer settings: model, temperature, max tokens, tool switches and the system prompt.

Shown only with DEV_MODE=true (env / .env), in a separate expander in the main area, never in the
user sidebar. Without DEV_MODE the defaults are used: CHAT_MODEL (or the default model),
temperature 0.7, DEFAULT_MAX_TOKENS, all core tools on and the plugins with default_enabled.

Plugin tools (plugins/) get their own switches below the core ones, marked "(plugin)"; they work
like the core switches (the setting holds the enabled tool names).

The prompt view shows prompts.effective_system_prompt(), the function the agent node uses, with
the settings of the open session (or, before the first session, the settings of the next one).
It uses disabled text areas, not st.code, so the code card stays the first code block on the page.
"""

from __future__ import annotations

from typing import Any

import streamlit as st
from streamlit.delta_generator import DeltaGenerator

from renardo_loop_agent.agent import prompts, tools
from renardo_loop_agent.core import llm, observability, settings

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


def model_label(model: str) -> str:
    """'GPT-4.1 mini (default) · $0.40 / $1.60 per 1M tokens'; unknown models say so."""
    if not settings.is_known_model(model):
        return f"{model} · price unknown (estimated with the highest known price)"
    choice = settings.MODEL_CHOICES[model]
    return f"{choice.label} · ${choice.input_usd_per_m:.2f} / ${choice.output_usd_per_m:.2f} per 1M tokens"


PLUGIN_MARK = " (plugin)"


def plugin_switches() -> tuple[str, ...]:
    """The plugin tool names, in load order (switches after the core ones)."""
    return tuple(tools.PLUGINS)


def default_tools() -> tuple[str, ...]:
    """The core switches and the plugins that are on by default."""
    return settings.TOOL_SWITCHES + tuple(name for name in plugin_switches() if tools.PLUGINS[name].default_enabled)


def default_settings() -> dict[str, Any]:
    """What a user without DEV_MODE gets."""
    return {
        "model": llm.default_chat_model(),
        "temperature": settings.DEFAULT_TEMPERATURE,
        "max_tokens": settings.DEFAULT_MAX_TOKENS,
        "tools": default_tools(),
    }


PROMPT_VIEW_HEIGHT = 300


def developer_settings() -> tuple[dict[str, Any], DeltaGenerator | None]:
    """The developer expander (DEV_MODE) or the defaults. Returns the settings (model,
    temperature, max_tokens, tools: the enabled switches in TOOL_SWITCHES order) and the expander,
    so prompt_view() can add the prompt once the sidebar settings are known (None without
    DEV_MODE)."""
    if not settings.dev_mode():
        return default_settings(), None
    panel = st.expander("🛠 Developer settings (DEV_MODE)", expanded=False)
    with panel:
        st.caption("Only visible with DEV_MODE=true. Changes apply to the next session.")
        st.caption(observability.status_line())  # LangSmith: on/off and project
        options = model_options()
        default = llm.default_chat_model()
        model = st.selectbox(
            "Model", options, index=options.index(default), format_func=model_label, key="model"
        )
        if not settings.model_choice(model).supports_temperature:
            st.caption("This model rejects a custom temperature: it is not sent.")
        temperature = st.slider("Temperature", 0.0, 1.0, settings.DEFAULT_TEMPERATURE, step=0.1, key="temperature")
        low, high = settings.MAX_TOKENS_RANGE
        max_tokens = st.slider(
            "Max tokens per answer", low, high, settings.DEFAULT_MAX_TOKENS, step=settings.MAX_TOKENS_STEP, key="max_tokens"
        )
        st.markdown("**Tools**")
        enabled = [
            name
            for name in settings.TOOL_SWITCHES
            if st.checkbox(name, value=True, key=f"tool_{name}", help=TOOL_HELP[name])
        ]
        for name in plugin_switches():
            spec = tools.PLUGINS[name]
            usage = "offered to the LLM" if spec.llm_tool else "app-only"
            if st.checkbox(
                f"{name}{PLUGIN_MARK}",
                value=spec.default_enabled,
                key=f"tool_{name}",
                help=f"{spec.description} ({usage})",
            ):
                enabled.append(name)
    dev = {
        "model": model,
        "temperature": round(float(temperature), 1),
        "max_tokens": int(max_tokens),
        "tools": tuple(enabled),
    }
    return dev, panel


def _read_only(label: str, key: str, text: str) -> None:
    """A disabled text area that always shows `text` (set through session_state, so a changed
    prompt replaces the old one; passing value= would keep the first value of the key)."""
    st.session_state[key] = text
    st.text_area(label, key=key, disabled=True, height=PROMPT_VIEW_HEIGHT)


def prompt_view(
    panel: DeltaGenerator | None,
    settings_now: dict[str, Any],
    applied: dict[str, Any] | None,
    code: str = "",
) -> None:
    """The system prompt the agent gets, read-only, in the developer expander.

    applied: the settings of the open session (what its agent really uses); None before the
    first session, then settings_now (what the next session will use) is shown."""
    if panel is None:
        return
    source = applied if applied is not None else settings_now
    # Same rule as build_graph: the style step only with the lookup_style_info switch on
    # (settings without a "tools" entry count as all switches on)
    style_info = "lookup_style_info" in source.get("tools", settings.TOOL_SWITCHES)
    with panel:
        st.markdown("**System prompt** (read-only, exactly as the agent sends it)")
        st.caption(
            "Settings of the open session; changes apply to the next session."
            if applied is not None
            else "Settings of the next session (no session yet)."
        )
        _read_only(
            "Agent system prompt",
            "system_prompt_view",
            prompts.effective_system_prompt(source["explanation"], source["tone"], code, style_info),
        )
        _read_only(
            "Planner system prompt", "planner_prompt_view", prompts.build_planner_prompt(source["tone"], style_info)
        )
