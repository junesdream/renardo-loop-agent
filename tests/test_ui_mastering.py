"""The Streamlit Master section (ui/mastering.py), driven with AppTest. Real (small) numpy WAVs in
tmp_path, a ScriptedModel for the AI suggestion; no audio device, no network."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from audio_helpers import music_like, write_float
from helpers import ScriptedModel, ai, call
from streamlit.testing.v1 import AppTest

from renardo_loop_agent.core import llm
from renardo_loop_agent.music import mastering

PREFIX = "t_take_float_master_"


def master_page(source: str, with_float: bool = True) -> None:
    """The script AppTest runs: a finished take whose float WAV is `source`."""
    from pathlib import Path

    import streamlit as st

    from renardo_loop_agent.music.recording import RecordingResult
    from renardo_loop_agent.ui import mastering as ui_mastering

    def save_buttons(files: list[Path], key_prefix: str) -> None:
        for path in files:
            st.caption(f"SAVE {path.name} [{key_prefix}]")

    path = Path(source)
    result = RecordingResult(files=[path.with_name("take.wav")], float_wav=path if with_float else None)
    ui_mastering.master_section(result, "t", save_buttons, "hypnotic")


@pytest.fixture
def take(tmp_path: Path) -> Path:
    return write_float(tmp_path / "take_float.wav", music_like(seconds=4.0))


def page(take: Path, with_float: bool = True) -> AppTest:
    at = AppTest.from_function(master_page, args=(str(take), with_float), default_timeout=60)
    return at.run()


def slider_values(at: AppTest) -> dict[str, float]:
    return {name: at.slider(key=f"{PREFIX}{name}").value for name in mastering.RANGES}


def test_the_section_starts_with_the_streaming_preset(take: Path) -> None:
    at = page(take)
    assert not at.exception
    assert at.selectbox(key=f"{PREFIX}preset").value == "streaming"
    assert slider_values(at) == mastering.PRESETS["streaming"].model_dump()
    assert not at.get("audio")  # Nothing mastered yet


def test_a_take_without_a_float_source_shows_no_master_section(take: Path) -> None:
    at = page(take, with_float=False)
    assert not at.exception and not at.slider and not at.expander


def test_choosing_a_preset_fills_the_sliders(take: Path) -> None:
    at = page(take)
    at.selectbox(key=f"{PREFIX}preset").select("club").run()
    assert slider_values(at) == mastering.PRESETS["club"].model_dump()


def test_master_button_writes_a_new_file_and_shows_before_and_after(take: Path) -> None:
    before = hashlib.sha256(take.read_bytes()).hexdigest()
    at = page(take)
    at.slider(key=f"{PREFIX}target_lufs").set_value(-12.0)
    at.button(key=f"{PREFIX}run").click().run()
    assert not at.exception and not at.error
    master = take.with_name("take_master.wav")
    assert master.is_file()
    assert hashlib.sha256(take.read_bytes()).hexdigest() == before  # The take is untouched
    table = next(m.value for m in at.markdown if "| Metric | Before | After |" in m.value)
    assert "Loudness (LUFS)" in table and "True peak (dBTP)" in table
    assert at.get("audio")  # The player of the master
    assert any("SAVE take_master.wav" in c.value for c in at.caption)
    assert mastering.analyze(master).lufs == pytest.approx(-12.0, abs=0.5)


def test_mastering_again_makes_a_second_file(take: Path) -> None:
    at = page(take)
    at.button(key=f"{PREFIX}run").click().run()
    at.button(key=f"{PREFIX}run").click().run()
    assert take.with_name("take_master.wav").is_file() and take.with_name("take_master_2.wav").is_file()


def test_a_silent_take_shows_an_error_and_writes_nothing(tmp_path: Path) -> None:
    silent = write_float(tmp_path / "take_float.wav", np.zeros((44100 * 2, 2), dtype=np.float32))
    at = page(silent)
    at.button(key=f"{PREFIX}run").click().run()
    assert not at.exception
    assert any("silent" in e.value for e in at.error)
    assert not list(tmp_path.glob("*_master*"))


def suggestion_model(monkeypatch: pytest.MonkeyPatch, *responses: Any) -> ScriptedModel:
    scripted = ScriptedModel(responses=list(responses))
    monkeypatch.setattr(llm, "get_chat_model", lambda **kwargs: scripted)
    return scripted


def test_suggest_fills_the_sliders_with_the_clamped_answer(take: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = suggestion_model(
        monkeypatch,
        ai(call("MasterAdvice", target_lufs=-9.5, ceiling_dbtp=-0.5, low_cut_hz=25, tilt_db=9, comp_threshold_db=-16, comp_ratio=2, reason="Club track.")),
    )
    at = page(take)
    at.button(key=f"{PREFIX}suggest").click().run()
    assert not at.exception
    assert slider_values(at) == {
        "target_lufs": -9.5, "ceiling_dbtp": -0.5, "low_cut_hz": 25.0, "tilt_db": 3.0, "comp_threshold_db": -16.0, "comp_ratio": 2.0,
    }
    assert any("Club track." in i.value for i in at.info)
    assert "Style: hypnotic" in model.received[0][1].content  # The style comes from the arrangement


def test_a_failed_suggestion_uses_the_preset_and_says_so(take: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    suggestion_model(monkeypatch)  # No answer: the model raises
    at = page(take)
    at.selectbox(key=f"{PREFIX}preset").select("club").run()
    at.button(key=f"{PREFIX}suggest").click().run()
    assert not at.exception
    assert slider_values(at) == mastering.PRESETS["streaming"].model_dump()
    assert any("not available" in w.value for w in at.warning)
