"""GET /config (step 1.5): models, tools, personas, ranges and the arrangement styles.

The developer settings are open to every logged-in user (docs/v2/api.md, decision 6), so this is
the list a settings form is built from. The values come from core/ui_defaults.py, core/settings.py,
the plugin registry and the style templates, never from Streamlit.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends

from renardo_loop_agent.agent import tools
from renardo_loop_agent.agent.language import LANGUAGE_SETTINGS
from renardo_loop_agent.agent.prompts import EXPLANATION_LEVELS, TONES
from renardo_loop_agent.agent.state import LLM_TOOL_NAMES
from renardo_loop_agent.api.deps import get_current_user
from renardo_loop_agent.api.schemas.config import (
    ArrangementConfig,
    ConfigOut,
    FormOut,
    ModelOut,
    RangeOut,
    StyleOut,
    ToolOut,
)
from renardo_loop_agent.api.schemas.sessions import SessionSettings
from renardo_loop_agent.core import llm, ui_defaults
from renardo_loop_agent.core import settings as core_settings
from renardo_loop_agent.music.arrangement import (
    DEFAULT_FORM,
    load_forms,
    load_templates,
)
from renardo_loop_agent.security.code_guard import KICK_RULES

router = APIRouter(tags=["config"], dependencies=[Depends(get_current_user)])


def models_out() -> list[ModelOut]:
    default = llm.default_chat_model()
    result = []
    for model in ui_defaults.model_options():
        choice = core_settings.model_choice(model)
        known = core_settings.is_known_model(model)
        result.append(
            ModelOut(
                id=model,
                label=choice.label if known else model,
                input_usd_per_m=choice.input_usd_per_m,
                output_usd_per_m=choice.output_usd_per_m,
                supports_temperature=choice.supports_temperature,
                known=known,
                default=model == default,
            )
        )
    return result


def tools_out() -> list[ToolOut]:
    core = [
        ToolOut(
            name=name,
            description=ui_defaults.TOOL_HELP[name],
            plugin=False,
            llm_tool=name in LLM_TOOL_NAMES,
            default_enabled=True,
        )
        for name in core_settings.TOOL_SWITCHES
    ]
    plugins = [
        ToolOut(
            name=name, description=spec.description, plugin=True, llm_tool=spec.llm_tool, default_enabled=spec.default_enabled
        )
        for name, spec in tools.PLUGINS.items()
    ]
    return core + plugins


@router.get("/config", response_model=ConfigOut)
def get_config() -> ConfigOut:
    """What a client needs to build the settings forms and the arrangement form."""
    low, high = core_settings.MAX_TOKENS_RANGE
    templates = load_templates()
    return ConfigOut(
        models=models_out(),
        default_settings=SessionSettings(**ui_defaults.default_session_settings()),
        tones=list(TONES),
        explanation_levels=list(EXPLANATION_LEVELS),
        languages=list(LANGUAGE_SETTINGS),
        tools=tools_out(),
        temperature_range=RangeOut(
            min=ui_defaults.TEMPERATURE_RANGE[0],
            max=ui_defaults.TEMPERATURE_RANGE[1],
            step=ui_defaults.TEMPERATURE_STEP,
            default=core_settings.DEFAULT_TEMPERATURE,
        ),
        max_tokens_range=RangeOut(
            min=low, max=high, step=core_settings.MAX_TOKENS_STEP, default=core_settings.DEFAULT_MAX_TOKENS
        ),
        arrangement=ArrangementConfig(
            styles=[StyleOut(name=name, default_bpm=template.default_bpm) for name, template in templates.items()],
            forms=[
                FormOut(name=name, **info.model_dump(), default=name == DEFAULT_FORM)
                for name, info in load_forms().items()
            ],
            minutes_range=RangeOut(
                min=ui_defaults.MIN_MINUTES, max=ui_defaults.MAX_MINUTES, step=1, default=ui_defaults.DEFAULT_MINUTES
            ),
            bpm_range=RangeOut(min=ui_defaults.MIN_BPM, max=ui_defaults.MAX_BPM, step=1),
        ),
        kick_rules=list(KICK_RULES),
    )
