"""GET /config (step 1.5)."""

from __future__ import annotations

import pytest
from api_helpers import assert_error
from fastapi.testclient import TestClient

from renardo_loop_agent.core import settings as core_settings
from renardo_loop_agent.core import ui_defaults
from renardo_loop_agent.security.code_guard import KICK_RULES

CONFIG = "/api/v1/config"


def test_config_needs_login(client: TestClient) -> None:
    assert_error(client.get(CONFIG), 401, "not_authenticated")


def test_config_shape(alice: TestClient) -> None:
    response = alice.get(CONFIG)
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"models", "default_settings", "tones", "explanation_levels", "languages", "tools",
                         "temperature_range", "max_tokens_range", "arrangement", "kick_rules"}
    assert body["tones"] == ["formal", "friendly", "concise"]
    assert body["explanation_levels"] == ["short", "detailed"]
    assert body["kick_rules"] == list(KICK_RULES)
    assert body["languages"] == ["auto", "en", "de"]  # Step 74
    assert set(body["default_settings"]) == {"model", "temperature", "max_tokens", "explanation", "tone", "language", "tools"}
    assert body["default_settings"]["language"] == "auto"


def test_config_defaults_and_ranges_come_from_ui_defaults(alice: TestClient) -> None:
    body = alice.get(CONFIG).json()
    defaults = ui_defaults.default_session_settings()
    assert body["default_settings"] == {**defaults, "tools": list(defaults["tools"])}
    assert body["temperature_range"] == {"min": 0.0, "max": 1.0, "step": 0.1, "default": core_settings.DEFAULT_TEMPERATURE}
    low, high = core_settings.MAX_TOKENS_RANGE
    assert (body["max_tokens_range"]["min"], body["max_tokens_range"]["max"]) == (low, high)
    arrangement = body["arrangement"]
    assert arrangement["minutes_range"] == {"min": 3, "max": 10, "step": 1, "default": 6}
    assert (arrangement["bpm_range"]["min"], arrangement["bpm_range"]["max"]) == (100, 180)


def test_config_models(alice: TestClient) -> None:
    models = {m["id"]: m for m in alice.get(CONFIG).json()["models"]}
    assert set(models) == set(core_settings.app_model_choices())  # No judge-only model
    default = [m for m in models.values() if m["default"]]
    assert [m["id"] for m in default] == [core_settings.DEFAULT_MODEL]
    sonnet = models["anthropic/claude-sonnet-5.5"]
    assert sonnet["supports_temperature"] is False and sonnet["known"] is True
    assert (models["openai/gpt-4.1-mini"]["input_usd_per_m"], models["openai/gpt-4.1-mini"]["output_usd_per_m"]) == (0.40, 1.60)


def test_config_lists_a_chat_model_from_the_environment(alice: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CHAT_MODEL", "custom/model-x")
    models = {m["id"]: m for m in alice.get(CONFIG).json()["models"]}
    assert models["custom/model-x"]["known"] is False and models["custom/model-x"]["default"] is True
    assert models["custom/model-x"]["label"] == "custom/model-x"
    assert alice.get(CONFIG).json()["default_settings"]["model"] == "custom/model-x"


def test_config_tools(alice: TestClient) -> None:
    tools = {t["name"]: t for t in alice.get(CONFIG).json()["tools"]}
    assert list(tools)[: len(core_settings.TOOL_SWITCHES)] == list(core_settings.TOOL_SWITCHES)
    assert tools["search_sounds"] == {"name": "search_sounds", "description": ui_defaults.TOOL_HELP["search_sounds"],
                                      "plugin": False, "llm_tool": True, "default_enabled": True}
    assert tools["play_code"]["llm_tool"] is False and tools["play_code"]["plugin"] is False
    plugins = [t for t in tools.values() if t["plugin"]]
    assert plugins and all(t["description"] for t in plugins)


def test_config_arrangement_styles(alice: TestClient) -> None:
    styles = alice.get(CONFIG).json()["arrangement"]["styles"]
    assert styles and all(set(s) == {"name", "default_bpm"} for s in styles)
    assert all(100 <= s["default_bpm"] <= 180 for s in styles)
    assert "hypnotic" in {s["name"] for s in styles}
