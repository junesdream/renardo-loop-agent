"""core/ui_defaults.py: the defaults and ranges that the Streamlit UI and the API share."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

from renardo_loop_agent.agent import tools
from renardo_loop_agent.agent.prompts import DEFAULT_TONE, EXPLANATION_LEVELS
from renardo_loop_agent.core import settings, ui_defaults


def test_module_needs_no_streamlit() -> None:
    """Importing the defaults and the API app must not load Streamlit (checked in a fresh process)."""
    code = (
        "import sys; import renardo_loop_agent.core.ui_defaults; import renardo_loop_agent.api.app; "
        "assert 'streamlit' not in sys.modules, 'streamlit was imported'"
    )
    env = {**os.environ, "JWT_SECRET": "x" * 40}  # create_app() needs it; tests/api/conftest.py is not loaded here
    result = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True, env=env, timeout=120)
    assert result.returncode == 0, result.stderr


def test_the_ui_modules_use_the_shared_values() -> None:
    from renardo_loop_agent.ui import arrangement as ui_arrangement
    from renardo_loop_agent.ui import dev as ui_dev

    assert ui_dev.default_settings is ui_defaults.default_settings
    assert ui_dev.default_tools is ui_defaults.default_tools
    assert ui_dev.model_options is ui_defaults.model_options
    assert ui_dev.TOOL_HELP is ui_defaults.TOOL_HELP
    for name in ("MIN_MINUTES", "MAX_MINUTES", "DEFAULT_MINUTES", "MIN_BPM", "MAX_BPM"):
        assert getattr(ui_arrangement, name) == getattr(ui_defaults, name)


def test_values_are_unchanged() -> None:
    """The numbers the Streamlit UI had before they moved."""
    assert (ui_defaults.MIN_MINUTES, ui_defaults.MAX_MINUTES, ui_defaults.DEFAULT_MINUTES) == (3, 10, 6)
    assert (ui_defaults.MIN_BPM, ui_defaults.MAX_BPM) == (100, 180)
    assert ui_defaults.TEMPERATURE_RANGE == (0.0, 1.0) and ui_defaults.TEMPERATURE_STEP == 0.1
    assert ui_defaults.DEFAULT_EXPLANATION == EXPLANATION_LEVELS[0]
    assert set(ui_defaults.TOOL_HELP) == set(settings.TOOL_SWITCHES)


def test_default_settings_shape() -> None:
    defaults = ui_defaults.default_settings()
    assert set(defaults) == {"model", "temperature", "max_tokens", "tools"}
    assert defaults["temperature"] == settings.DEFAULT_TEMPERATURE and defaults["max_tokens"] == settings.DEFAULT_MAX_TOKENS
    assert defaults["tools"][: len(settings.TOOL_SWITCHES)] == settings.TOOL_SWITCHES


def test_session_settings_add_the_persona() -> None:
    full = ui_defaults.default_session_settings()
    assert full == {**ui_defaults.default_settings(), "explanation": "short", "tone": DEFAULT_TONE, "language": "auto"}


def test_plugins_are_read_when_called(monkeypatch: pytest.MonkeyPatch) -> None:
    class Spec:
        def __init__(self, default_enabled: bool) -> None:
            self.default_enabled = default_enabled

    monkeypatch.setitem(tools.PLUGINS, "off_helper", Spec(False))
    monkeypatch.setitem(tools.PLUGINS, "on_helper", Spec(True))
    assert "off_helper" not in ui_defaults.default_tools()
    assert ui_defaults.default_tools()[-1] == "on_helper"


def test_model_options_include_the_configured_chat_model(monkeypatch: pytest.MonkeyPatch) -> None:
    assert ui_defaults.model_options() == list(settings.app_model_choices())
    monkeypatch.setenv("CHAT_MODEL", "custom/model-x")
    assert ui_defaults.model_options()[-1] == "custom/model-x"


# ---------------------------------------------------------------- style overview (start screen)


def test_style_overview_lists_exactly_the_sound_library_styles() -> None:
    from renardo_loop_agent.music.arrangement import load_templates
    from renardo_loop_agent.rag.sound_library import STYLES

    overview = ui_defaults.style_overview()
    assert {info.name for info in overview} == set(STYLES)  # One source, no second list
    for info in overview:
        assert info.description and len(info.description) <= 80
        assert info.bpm == load_templates()[info.name].default_bpm
        assert info.label == info.name.replace("_", " ")


def test_loop_starter_prompt_names_style_and_typical_bpm() -> None:
    assert ui_defaults.loop_starter_prompt("hypnotic") == "hypnotic techno loop at 130 bpm"
    assert ui_defaults.loop_starter_prompt("berlin_minimal") == "berlin minimal techno loop at 126 bpm"


def test_a_template_without_a_description_is_still_valid() -> None:
    from renardo_loop_agent.music.arrangement import StyleTemplate

    template = StyleTemplate.model_validate(
        {"default_bpm": 130, "notes": "x", "sections": [{"name": "main", "share": 1, "layers": ["kick"]}]}
    )
    assert template.description == ""


# ---------------------------------------------------------------- usable_model: stored models that are gone


def test_usable_model_keeps_a_model_that_is_offered(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CHAT_MODEL", "")
    for model in settings.app_model_choices():
        assert ui_defaults.usable_model(model) == model


@pytest.mark.parametrize("gone", ["google/gemini-2.5-flash", "no/such-model", "", None])
def test_usable_model_replaces_a_model_that_is_not_offered_by_the_default(
    gone: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CHAT_MODEL", "")
    assert ui_defaults.usable_model(gone) == settings.DEFAULT_MODEL == "anthropic/claude-haiku-5.5"


def test_usable_model_replaces_a_judge_only_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CHAT_MODEL", "")
    judge_only = next((m for m, choice in settings.MODEL_CHOICES.items() if choice.judge_only), None)
    if judge_only is None:
        pytest.skip("no judge-only model in the list")
    assert ui_defaults.usable_model(judge_only) == settings.DEFAULT_MODEL


def test_usable_model_accepts_the_configured_chat_model_and_falls_back_to_it(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CHAT_MODEL", "vendor/own-model")  # model_options() offers it
    assert ui_defaults.usable_model("vendor/own-model") == "vendor/own-model"
    assert ui_defaults.usable_model("google/gemini-2.5-flash") == "vendor/own-model"  # The default is CHAT_MODEL
