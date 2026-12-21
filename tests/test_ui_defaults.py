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
    assert full == {**ui_defaults.default_settings(), "explanation": "short", "tone": DEFAULT_TONE}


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
