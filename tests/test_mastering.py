"""Mastering core: metrics, the master chain, file rules and settings (numpy signals, no audio device)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest
import soundfile
from audio_helpers import RATE, music_like, sine, white_noise, write_float
from pydantic import ValidationError
from scipy import signal

from renardo_loop_agent.music import mastering
from renardo_loop_agent.music.mastering import MasteringError, MasterSettings


@pytest.fixture
def take(tmp_path: Path) -> Path:
    return write_float(tmp_path / "take_float.wav", music_like())


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------- analysis


def test_a_one_khz_stereo_sine_at_minus_20_dbfs_is_about_minus_20_lufs(tmp_path: Path) -> None:
    metrics = mastering.analyze(write_float(tmp_path / "s.wav", sine(1000, peak=0.1)))
    assert metrics.lufs == pytest.approx(-20.0, abs=0.5)
    assert metrics.sample_peak_db == pytest.approx(-20.0, abs=0.1)
    assert metrics.crest_db == pytest.approx(3.0, abs=0.1)  # A sine: peak / RMS
    assert metrics.duration_s == pytest.approx(4.0) and metrics.sample_rate == RATE


def test_true_peak_sees_the_peak_between_the_samples(tmp_path: Path) -> None:
    """A tone at a quarter of the sample rate with a 45 degree phase: every sample is 0.707 of the
    real peak."""
    data = sine(RATE / 4, peak=1.0, phase=np.pi / 4)
    metrics = mastering.analyze(write_float(tmp_path / "t.wav", data))
    assert metrics.sample_peak_db == pytest.approx(-3.0, abs=0.1)
    assert metrics.true_peak_db == pytest.approx(0.0, abs=0.2)


def test_energy_shares(tmp_path: Path) -> None:
    low = mastering.analyze(write_float(tmp_path / "low.wav", sine(50)))
    high = mastering.analyze(write_float(tmp_path / "high.wav", sine(9000)))
    assert low.low_share_pct > 95 and low.high_share_pct < 1
    assert high.high_share_pct > 95 and high.low_share_pct < 1


def test_silence_too_short_and_unreadable_files_are_refused(tmp_path: Path) -> None:
    silent = write_float(tmp_path / "silent.wav", np.zeros((RATE * 2, 2), dtype=np.float32))
    assert mastering.analyze(silent).lufs == mastering.SILENCE_DB
    with pytest.raises(MasteringError, match="silent"):
        mastering.master(silent, MasterSettings())
    short = write_float(tmp_path / "short.wav", sine(440, seconds=0.2))
    with pytest.raises(MasteringError, match="too short"):
        mastering.analyze(short)
    junk = tmp_path / "junk_float.wav"
    junk.write_text("not audio")
    with pytest.raises(MasteringError, match="Cannot read"):
        mastering.analyze(junk)
    assert not list(tmp_path.glob("*_master*"))


def test_a_take_over_the_length_limit_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mastering, "MAX_SECONDS", 1)
    with pytest.raises(MasteringError, match="too long"):
        mastering.analyze(write_float(tmp_path / "long.wav", sine(440, seconds=2)))


# ---------------------------------------------------------------- the master


def oversampled_peak_db(path: Path) -> float:
    """True peak with 8x oversampling: a different factor than the module's own 4x."""
    data, _ = soundfile.read(str(path), always_2d=True)
    return float(20 * np.log10(np.abs(signal.resample_poly(data, 8, 1, axis=0)).max()))


@pytest.mark.parametrize(
    "settings",
    [
        mastering.PRESETS["streaming"],
        mastering.PRESETS["club"],
        MasterSettings(target_lufs=-12.0, ceiling_dbtp=-1.5, tilt_db=1.5, comp_ratio=3.0),
    ],
    ids=["streaming", "club", "custom"],
)
def test_master_reaches_the_target_loudness_and_stays_under_the_ceiling(take: Path, settings: MasterSettings) -> None:
    result = mastering.master(take, settings)
    after = mastering.analyze(result.path)
    assert after.lufs == pytest.approx(settings.target_lufs, abs=0.5)
    assert after.true_peak_db <= settings.ceiling_dbtp
    assert oversampled_peak_db(result.path) <= settings.ceiling_dbtp + 0.1
    assert result.after == after and result.settings == settings
    assert result.before.lufs == pytest.approx(mastering.analyze(take).lufs)


def test_master_is_a_24_bit_44k_wav_next_to_the_source(take: Path) -> None:
    result = mastering.master(take, MasterSettings())
    assert result.path == (take.parent / "take_master.wav").resolve()
    info = soundfile.info(str(result.path))
    assert (info.format, info.subtype, info.samplerate, info.channels) == ("WAV", "PCM_24", 44100, 2)
    assert info.duration == pytest.approx(soundfile.info(str(take)).duration, abs=0.01)


def test_other_sample_rates_become_44100(tmp_path: Path) -> None:
    source = write_float(tmp_path / "x_float.wav", music_like(rate=48000), rate=48000)
    result = mastering.master(source, MasterSettings())
    assert soundfile.info(str(result.path)).samplerate == 44100
    assert result.after.duration_s == pytest.approx(6.0, abs=0.01)


def test_the_source_stays_untouched_and_masters_never_overwrite(take: Path) -> None:
    before = digest(take)
    first = mastering.master(take, mastering.PRESETS["streaming"])
    first_bytes = digest(first.path)
    second = mastering.master(take, mastering.PRESETS["club"])
    assert digest(take) == before
    assert (first.path.name, second.path.name) == ("take_master.wav", "take_master_2.wav")
    assert digest(first.path) == first_bytes  # The first master was not replaced


def test_a_directory_can_be_given_and_is_not_left(take: Path, tmp_path: Path) -> None:
    target = tmp_path / "elsewhere"
    target.mkdir()
    result = mastering.master(take, MasterSettings(), directory=target)
    assert result.path.parent == target.resolve() and not (take.parent / "take_master.wav").exists()


def test_a_failed_write_leaves_no_partial_file(take: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*args: object, **kwargs: object) -> None:
        raise RuntimeError("disk full")

    monkeypatch.setattr(mastering.soundfile, "SoundFile", broken)
    with pytest.raises(RuntimeError):
        mastering.master(take, MasterSettings())
    assert not (take.parent / "take_master.wav").exists()


def test_write_refuses_to_replace_a_file(tmp_path: Path) -> None:
    existing = tmp_path / "x_master.wav"
    existing.write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        mastering._write(existing, np.zeros((10, 2), dtype=np.float32), 44100)
    assert existing.read_bytes() == b"keep"


def test_the_low_cut_removes_energy_below_the_cutoff(tmp_path: Path) -> None:
    data = sine(25, peak=0.1) + sine(1000, peak=0.05)
    source = write_float(tmp_path / "rumble_float.wav", data)
    result = mastering.master(source, MasterSettings(low_cut_hz=60.0, comp_ratio=1.0))
    assert result.after.low_share_pct < result.before.low_share_pct / 2


def test_the_tilt_moves_energy_between_lows_and_highs(tmp_path: Path) -> None:
    source = write_float(tmp_path / "noise_float.wav", white_noise())
    shares = {
        tilt: mastering.master(source, MasterSettings(tilt_db=tilt, comp_ratio=1.0)).after
        for tilt in (3.0, 0.0, -3.0)
    }
    assert shares[3.0].high_share_pct > shares[0.0].high_share_pct > shares[-3.0].high_share_pct
    assert shares[3.0].low_share_pct < shares[0.0].low_share_pct < shares[-3.0].low_share_pct


def level_gap_db(settings: MasterSettings) -> float:
    """Loud minus quiet part of a tone (2 s each) after the tone stage, measured late in each part."""
    data = np.concatenate([sine(1000, seconds=2, peak=0.5), sine(1000, seconds=2, peak=0.05)])
    out = mastering._run(mastering.tone_board(settings), data, RATE)
    loud, quiet = out[RATE : 2 * RATE], out[3 * RATE :]
    return float(20 * np.log10(np.sqrt((loud**2).mean()) / np.sqrt((quiet**2).mean())))


def test_the_compressor_narrows_the_gap_between_loud_and_quiet_parts() -> None:
    flat = level_gap_db(MasterSettings(comp_ratio=1.0, low_cut_hz=20.0))
    squeezed = level_gap_db(MasterSettings(comp_threshold_db=-30.0, comp_ratio=4.0, low_cut_hz=20.0))
    assert flat == pytest.approx(20.0, abs=0.5)
    assert squeezed < flat - 5


def test_the_limiter_keeps_every_sample_under_the_threshold_without_makeup_gain() -> None:
    data = music_like(seconds=3.0)
    out = mastering.limit(data, -3.0, RATE)
    assert float(np.abs(out).max()) <= 10 ** (-3.0 / 20) + 1e-6
    quiet = sine(440, seconds=1.0, peak=0.05)  # Far below the threshold: returned unchanged
    assert np.array_equal(mastering.limit(quiet, -3.0, RATE), quiet)


def test_the_limiter_only_acts_around_a_peak() -> None:
    data = sine(440, seconds=2.0, peak=0.05)
    data[RATE] = 0.9  # One click
    out = mastering.limit(data, -6.0, RATE)
    assert abs(out[RATE, 0]) <= 10 ** (-6.0 / 20) + 1e-6
    far = slice(0, RATE - RATE // 10)  # More than 100 ms before the click: untouched
    assert np.allclose(out[far], data[far])


# ---------------------------------------------------------------- settings


def test_defaults_and_presets_are_valid() -> None:
    defaults = MasterSettings()
    assert (defaults.target_lufs, defaults.ceiling_dbtp, defaults.comp_ratio) == (-14.0, -1.0, 1.5)
    assert mastering.PRESETS["streaming"].target_lufs == -14.0
    assert mastering.PRESETS["club"].target_lufs == -9.0
    for preset in mastering.PRESETS.values():
        assert MasterSettings.model_validate(preset.model_dump()) == preset


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("target_lufs", -17.0), ("target_lufs", -6.9),
        ("ceiling_dbtp", -2.1), ("ceiling_dbtp", -0.2),
        ("low_cut_hz", 19.0), ("low_cut_hz", 61.0),
        ("tilt_db", -3.1), ("tilt_db", 3.1),
        ("comp_threshold_db", -31.0), ("comp_threshold_db", 0.1),
        ("comp_ratio", 0.9), ("comp_ratio", 4.1),
    ],
)
def test_values_outside_their_range_are_rejected(name: str, value: float) -> None:
    with pytest.raises(ValidationError):
        MasterSettings(**{name: value})


def test_the_range_edges_are_valid() -> None:
    for name, (low, high) in mastering.RANGES.items():
        assert getattr(MasterSettings(**{name: low}), name) == low
        assert getattr(MasterSettings(**{name: high}), name) == high


def test_clamp_settings_moves_values_into_their_ranges() -> None:
    clamped = mastering.clamp_settings(
        {"target_lufs": -3, "ceiling_dbtp": 2, "low_cut_hz": 5, "tilt_db": 10, "comp_threshold_db": -99, "comp_ratio": float("inf")}
    )
    assert clamped.model_dump() == {
        "target_lufs": -7.0, "ceiling_dbtp": -0.3, "low_cut_hz": 20.0, "tilt_db": 3.0, "comp_threshold_db": -30.0, "comp_ratio": 4.0,
    }
    assert mastering.clamp_settings({"target_lufs": -12}).comp_ratio == 1.5  # Missing: default


@pytest.mark.parametrize("bad", ["loud", None, float("nan")])
def test_clamp_settings_rejects_what_is_not_a_number(bad: object) -> None:
    with pytest.raises(ValueError, match="not a number"):
        mastering.clamp_settings({"target_lufs": bad})
