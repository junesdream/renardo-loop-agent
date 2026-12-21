"""AI suggestion of the master settings: structured answer, clamping and the preset fallback.
The model is a ScriptedModel; no network, no API key."""

from __future__ import annotations

from typing import Any

import pytest
from helpers import ScriptedModel, ai, call

from renardo_loop_agent.agent import mastering_advice
from renardo_loop_agent.core import llm
from renardo_loop_agent.core.usage import BudgetExceededError
from renardo_loop_agent.music import mastering
from renardo_loop_agent.music.mastering import Metrics

METRICS = Metrics(
    lufs=-17.6, sample_peak_db=-1.3, true_peak_db=-1.2, crest_db=15.8, low_share_pct=95.9, high_share_pct=0.1, duration_s=8.0, sample_rate=44100
)
GOOD = {
    "target_lufs": -10.5, "ceiling_dbtp": -0.8, "low_cut_hz": 28, "tilt_db": 1.5, "comp_threshold_db": -20, "comp_ratio": 2.5,
    "reason": "Dense techno: loud, with a gentle lift in the highs.",
}


@pytest.fixture
def model(monkeypatch: pytest.MonkeyPatch) -> ScriptedModel:
    scripted = ScriptedModel()
    monkeypatch.setattr(llm, "get_chat_model", lambda **kwargs: scripted)
    return scripted


def answer(**args: Any) -> Any:
    return ai(call("MasterAdvice", **args))


def test_the_model_answer_becomes_the_settings(model: ScriptedModel) -> None:
    model.responses = [answer(**GOOD)]
    suggestion = mastering_advice.suggest_master_settings(METRICS, "hypnotic")
    assert suggestion.source == "ai" and suggestion.warning is None
    assert suggestion.settings == mastering.MasterSettings(
        target_lufs=-10.5, ceiling_dbtp=-0.8, low_cut_hz=28, tilt_db=1.5, comp_threshold_db=-20, comp_ratio=2.5
    )
    assert suggestion.reason == GOOD["reason"]


def test_the_model_gets_the_metrics_the_style_and_the_ranges(model: ScriptedModel) -> None:
    model.responses = [answer(**GOOD)]
    mastering_advice.suggest_master_settings(METRICS, "hypnotic")
    assert model.bound_tool_names == ["MasterAdvice"]
    system, human = model.received[0]
    assert "-14 LUFS" in system.content and "target_lufs -16 to -7" in system.content
    assert "Style: hypnotic" in human.content and '"lufs": -17.6' in human.content and '"crest_db": 15.8' in human.content


def test_numbers_outside_the_ranges_are_clamped_not_rejected(model: ScriptedModel) -> None:
    model.responses = [
        answer(target_lufs=-3, ceiling_dbtp=2, low_cut_hz=5, tilt_db=10, comp_threshold_db=-99, comp_ratio=20, reason="Louder!")
    ]
    suggestion = mastering_advice.suggest_master_settings(METRICS, None)
    assert suggestion.source == "ai"
    assert suggestion.settings.model_dump() == {
        "target_lufs": -7.0, "ceiling_dbtp": -0.3, "low_cut_hz": 20.0, "tilt_db": 3.0, "comp_threshold_db": -30.0, "comp_ratio": 4.0,
    }
    assert "Style: unknown" in model.received[0][1].content


@pytest.mark.parametrize(
    "response",
    [
        ai(content="Use -14 LUFS."),  # No tool call
        answer(**{**GOOD, "comp_ratio": "lots"}),  # Not a number
        answer(target_lufs=-10),  # Missing fields
        ai(call("something_else", x=1)),
    ],
    ids=["no-tool-call", "not-a-number", "missing-fields", "wrong-tool"],
)
def test_a_bad_answer_falls_back_to_the_preset(model: ScriptedModel, response: Any) -> None:
    model.responses = [response]
    suggestion = mastering_advice.suggest_master_settings(METRICS, "hypnotic")
    assert suggestion.source == "preset"
    assert suggestion.settings == mastering.PRESETS[mastering_advice.PRESET_FALLBACK]
    assert suggestion.warning and "not available" in suggestion.warning


def test_an_llm_error_falls_back_to_the_preset(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_key(**kwargs: Any) -> None:
        raise llm.LLMConfigError("OPENROUTER_API_KEY is not set.")

    monkeypatch.setattr(llm, "get_chat_model", no_key)
    suggestion = mastering_advice.suggest_master_settings(METRICS, "hypnotic")
    assert suggestion.source == "preset" and suggestion.settings == mastering.PRESETS["streaming"]
    assert suggestion.warning and "OPENROUTER_API_KEY" in suggestion.warning


def test_a_provider_error_during_the_call_falls_back(model: ScriptedModel) -> None:
    model.responses = []  # ScriptedModel raises when it has nothing to say
    suggestion = mastering_advice.suggest_master_settings(METRICS, "hypnotic")
    assert suggestion.source == "preset"


class Usage:
    def __init__(self, exceeded: bool = False) -> None:
        self.exceeded, self.recorded = exceeded, []

    def check(self) -> None:
        if self.exceeded:
            raise BudgetExceededError("The session budget is used up.")

    def record(self, message: Any) -> None:
        self.recorded.append(message)


def test_the_suggestion_counts_toward_the_budget(model: ScriptedModel) -> None:
    usage = Usage()
    model.responses = [answer(**GOOD)]
    mastering_advice.suggest_master_settings(METRICS, "hypnotic", usage=usage)
    assert len(usage.recorded) == 1


def test_a_used_up_budget_makes_no_llm_call(model: ScriptedModel) -> None:
    suggestion = mastering_advice.suggest_master_settings(METRICS, "hypnotic", usage=Usage(exceeded=True))
    assert model.received == []
    assert suggestion.source == "preset" and "budget" in (suggestion.warning or "")
