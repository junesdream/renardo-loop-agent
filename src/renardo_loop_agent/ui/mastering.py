"""Streamlit "Master" section of a finished take (arrangement view and loop view).

The take's 32-bit float WAV (RecordingResult.float_wav) is the source; the master is a new
<name>_master.wav in the temporary recordings folder (music/mastering.py), saved like a take
(native Save dialog or browser download, passed in as `save_buttons`). The settings are sliders; a
preset fills them, and "Suggest (AI)" fills them from an LLM answer that is clamped to the valid
ranges (agent/mastering_advice.py; a preset if the LLM fails).

Mastering runs in the script thread behind a spinner: a few seconds for a 3-minute take (the
metrics of a take are cached in session_state, so Suggest and Master measure it once).
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import streamlit as st

from renardo_loop_agent.agent import mastering_advice
from renardo_loop_agent.music import mastering
from renardo_loop_agent.music.mastering import MasterSettings, Metrics

logger = logging.getLogger(__name__)

DEFAULT_PRESET = "streaming"
# name: (label, step)
SLIDERS: dict[str, tuple[str, float]] = {
    "target_lufs": ("Target loudness (LUFS)", 0.5),
    "ceiling_dbtp": ("True-peak ceiling (dBTP)", 0.1),
    "low_cut_hz": ("Low cut (Hz)", 1.0),
    "tilt_db": ("Tilt (dB, + brighter)", 0.5),
    "comp_threshold_db": ("Compressor threshold (dB)", 1.0),
    "comp_ratio": ("Compressor ratio (1 = off)", 0.1),
}
METRIC_ROWS = (
    ("Loudness (LUFS)", "lufs"),
    ("Sample peak (dBFS)", "sample_peak_db"),
    ("True peak (dBTP)", "true_peak_db"),
    ("Crest factor (dB)", "crest_db"),
    ("Energy below 150 Hz (%)", "low_share_pct"),
    ("Energy above 6 kHz (%)", "high_share_pct"),
)
NO_SOURCE = "Mastering needs the 32-bit float take; this recording has none."
FAILED = "Mastering failed ({kind}: {text}). Details are in the terminal."


def source_of(result: Any) -> Path | None:
    """The file to master: the float WAV, or the raw AIFF that stays when afconvert is missing."""
    float_wav = getattr(result, "float_wav", None)
    if float_wav is not None and Path(float_wav).is_file():
        return Path(float_wav)
    for path in getattr(result, "files", None) or []:
        if Path(path).suffix == ".aiff" and Path(path).is_file():
            return Path(path)
    return None


def _key(prefix: str, name: str) -> str:
    return f"{prefix}_master_{name}"


def apply_settings(prefix: str, settings: MasterSettings) -> None:
    """Put `settings` into the sliders (before they are created in this run, or in a callback)."""
    for name in SLIDERS:
        st.session_state[_key(prefix, name)] = getattr(settings, name)


def _preset_changed(prefix: str) -> None:
    apply_settings(prefix, mastering.PRESETS[st.session_state[_key(prefix, "preset")]])


def current_settings(prefix: str) -> MasterSettings:
    return MasterSettings(**{name: st.session_state[_key(prefix, name)] for name in SLIDERS})


def metrics_of(path: Path) -> Metrics:
    """Metrics of the source, measured once per file."""
    cache: dict[str, Metrics] = st.session_state.setdefault("perf_master_metrics", {})
    key = f"{path}:{path.stat().st_mtime_ns}"
    if key not in cache:
        cache[key] = mastering.analyze(path)
    return cache[key]


def metrics_table(before: Metrics, after: Metrics) -> str:
    lines = ["| Metric | Before | After |", "|---|---:|---:|"]
    for label, name in METRIC_ROWS:
        lines.append(f"| {label} | {getattr(before, name):.1f} | {getattr(after, name):.1f} |")
    return "\n".join(lines)


def _error(text: str) -> None:
    st.session_state.perf_master_message = ("error", text)


def _suggest(prefix: str, source: Path, style: str | None) -> None:
    """Fill the sliders from the AI suggestion (or its fallback preset)."""
    session = st.session_state.get("session")
    try:
        with st.spinner("Asking for a suggestion ..."):
            suggestion = mastering_advice.suggest_master_settings(
                metrics_of(source),
                style,
                model=getattr(session, "model", None),
                usage=getattr(session, "usage", None),
                thread_id=getattr(session, "thread_id", "mastering"),
            )
    except mastering.MasteringError as exc:  # The metrics could not be measured
        _error(str(exc))
        return
    except Exception as exc:
        logger.exception("Master suggestion failed")
        _error(FAILED.format(kind=type(exc).__name__, text=exc))
        return
    apply_settings(prefix, suggestion.settings)
    if suggestion.warning:
        st.session_state.perf_master_message = ("warning", suggestion.warning)
    else:
        st.session_state.perf_master_message = ("info", f"Suggestion: {suggestion.reason or 'settings filled in'}")


def _master(prefix: str, source: Path) -> None:
    try:
        settings = current_settings(prefix)
        with st.spinner("Mastering ..."):
            result = mastering.master(source, settings)
    except mastering.MasteringError as exc:  # Already a clear text
        logger.error("Mastering %s failed: %s", source, exc)
        _error(str(exc))
        return
    except Exception as exc:  # Bad settings, disk, an unexpected library error: shown, never a traceback in the page
        logger.exception("Mastering %s failed", source)
        _error(FAILED.format(kind=type(exc).__name__, text=exc))
        return
    st.session_state.setdefault("perf_masters", {})[str(source)] = result
    st.session_state.perf_master_message = None


def _message() -> None:
    message = st.session_state.get("perf_master_message")
    if message:
        kind, text = message
        {"warning": st.warning, "info": st.info}.get(kind, st.error)(text)


def master_section(
    result: Any, key_prefix: str, save_buttons: Callable[[list[Path], str], None], style: str | None = None
) -> None:
    """The Master section of a finished take; nothing if the take has no float source."""
    source = source_of(result)
    if source is None:
        return
    prefix = f"{key_prefix}_{source.stem}"
    if _key(prefix, "target_lufs") not in st.session_state:
        apply_settings(prefix, mastering.PRESETS[DEFAULT_PRESET])
    mastered = st.session_state.get("perf_masters", {}).get(str(source))
    if mastered is not None and not mastered.path.is_file():
        mastered = None  # Deleted with the take
    with st.expander("🎛️ Master", expanded=mastered is not None):
        st.caption("Original stays untouched; the master is a new 24-bit WAV (<name>_master.wav).")
        columns = st.columns([2, 1])
        columns[0].selectbox(
            "Preset", list(mastering.PRESETS), key=_key(prefix, "preset"), on_change=_preset_changed, args=(prefix,)
        )
        if columns[1].button("Suggest (AI)", key=_key(prefix, "suggest"), width="stretch"):
            _suggest(prefix, source, style)
        for name, (label, step) in SLIDERS.items():
            low, high = mastering.RANGES[name]
            st.slider(label, low, high, step=step, key=_key(prefix, name))
        if st.button("Master", key=_key(prefix, "run"), type="primary"):
            _master(prefix, source)
            mastered = st.session_state.get("perf_masters", {}).get(str(source))
        _message()
        if mastered is not None:
            for note in mastered.notes:
                st.warning(note)
            st.markdown(metrics_table(mastered.before, mastered.after))
            st.audio(mastered.path.read_bytes(), format="audio/wav")
            save_buttons([mastered.path], f"{prefix}_master_file")
