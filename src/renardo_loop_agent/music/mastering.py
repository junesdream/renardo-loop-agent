"""Mastering of a recorded take: loudness target, tone, compression and a true-peak ceiling.

A pure module: no Streamlit, no FastAPI, no LLM, no SuperCollider. It reads an audio file (the
take's 32-bit float WAV, see music/recording.py) and writes a new <name>_master.wav (24-bit PCM,
44.1 kHz). The source is only read; the output name is made with `inside()` and opened with mode
"xb", so nothing is overwritten (a second master of a take is <name>_master_2.wav).

Chain (`master`): low cut -> tilt EQ -> compressor (pedalboard) -> pre-limiter -> loudness
normalisation -> final limiter and true-peak ceiling. The limiter is `limit()` below, not
pedalboard's Limiter, which adds makeup gain (a quiet sine came out 5 dB louder). Limiting lowers
the loudness again, so the gain is corrected up to MAX_PASSES times; the pass closest to the target
wins, and `MasterResult.notes` says so if the ceiling does not allow the target.

Metrics (`analyze`): integrated LUFS (BS.1770, pyloudnorm), sample peak, true peak (4x
oversampling), crest factor and the energy share below LOW_HZ / above HIGH_HZ, measured on the
written file. Limits: MIN_SECONDS (loudness needs 400 ms blocks) and MAX_SECONDS (memory).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyloudnorm
import soundfile
from pedalboard import (
    Compressor,
    HighpassFilter,
    HighShelfFilter,
    LowShelfFilter,
    Pedalboard,
)
from pydantic import BaseModel, Field
from scipy import ndimage, signal

from renardo_loop_agent.security.safe_files import inside

logger = logging.getLogger(__name__)

FLOAT_STEM, MASTER_STEM = "_float", "_master"  # <name>_float.wav -> <name>_master.wav (as in recording.py)
OUTPUT_RATE = 44100
OUTPUT_SUBTYPE = "PCM_24"
MIN_SECONDS, MAX_SECONDS = 0.5, 15 * 60
SILENCE_DB = -120.0  # Floor for silent audio, so metrics stay finite numbers
SILENT_LUFS = -70.0  # Quieter than this is treated as silence (BS.1770 absolute gate)

LOW_HZ = 150  # Energy share below this
HIGH_HZ = 6000  # Energy share above this
OVERSAMPLE = 4  # True peak: samples between samples
PEAK_BLOCK, PEAK_CONTEXT = 1 << 19, 256  # True-peak blocks (about 12 s) with context frames either side

TILT_LOW_HZ = 400  # Tilt EQ: the lows move down by tilt/2 while the highs move up by tilt/2
TILT_HIGH_HZ = 3000
PRE_LIMIT_DB = -3.0  # Tames the peaks before the gain is applied
HOLD_MS = 60.0  # A limiter keeps its gain reduction this long around a peak (the release)
SMOOTH_MS = 5.0  # ... and fades in and out over this long (lookahead); must not exceed HOLD_MS
FINAL_MARGIN_DB = 0.3  # Final limiter threshold below the ceiling (the true peak is a little higher)
TRIM_MARGIN_DB = 0.02  # The true peak ends this far below the ceiling (24-bit rounding)
MAX_PASSES, LUFS_TOLERANCE, MAX_GAIN_DB = 5, 0.1, 30.0
COMP_ATTACK_MS, COMP_RELEASE_MS = 30.0, 200.0

# name: (minimum, maximum); one place for the model fields and for clamp_settings()
RANGES: dict[str, tuple[float, float]] = {
    "target_lufs": (-16.0, -7.0),
    "ceiling_dbtp": (-2.0, -0.3),
    "low_cut_hz": (20.0, 60.0),
    "tilt_db": (-3.0, 3.0),
    "comp_threshold_db": (-30.0, 0.0),
    "comp_ratio": (1.0, 4.0),
}


class MasteringError(Exception):
    """The take cannot be mastered (unreadable, silent, too short or too long)."""


class MasterSettings(BaseModel):
    """What the master does; every value has a hard range (RANGES)."""

    target_lufs: float = Field(-14.0, ge=RANGES["target_lufs"][0], le=RANGES["target_lufs"][1], description="Integrated loudness goal")
    ceiling_dbtp: float = Field(-1.0, ge=RANGES["ceiling_dbtp"][0], le=RANGES["ceiling_dbtp"][1], description="True-peak ceiling")
    low_cut_hz: float = Field(30.0, ge=RANGES["low_cut_hz"][0], le=RANGES["low_cut_hz"][1], description="High-pass cutoff")
    tilt_db: float = Field(0.0, ge=RANGES["tilt_db"][0], le=RANGES["tilt_db"][1], description="Brighter (+) or darker (-)")
    comp_threshold_db: float = Field(-18.0, ge=RANGES["comp_threshold_db"][0], le=RANGES["comp_threshold_db"][1])
    comp_ratio: float = Field(1.5, ge=RANGES["comp_ratio"][0], le=RANGES["comp_ratio"][1], description="1 = no compression")


PRESETS: dict[str, MasterSettings] = {
    "streaming": MasterSettings(target_lufs=-14.0, ceiling_dbtp=-1.0),
    "club": MasterSettings(target_lufs=-9.0, ceiling_dbtp=-0.5, low_cut_hz=25.0, comp_threshold_db=-16.0, comp_ratio=2.0),
}


def clamp_settings(values: dict[str, object]) -> MasterSettings:
    """MasterSettings from loose values (e.g. an LLM answer): every number is moved into its range,
    missing fields keep their default. Raises ValueError for a value that is not a finite number."""
    clean: dict[str, float] = {}
    for name, (low, high) in RANGES.items():
        if name not in values:
            continue
        try:
            value = float(values[name])  # type: ignore[arg-type]
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} is not a number") from exc
        if math.isnan(value):
            raise ValueError(f"{name} is not a number")
        clean[name] = round(min(max(value, low), high), 2)
    return MasterSettings(**clean)


class Metrics(BaseModel):
    lufs: float
    sample_peak_db: float
    true_peak_db: float
    crest_db: float
    low_share_pct: float
    high_share_pct: float
    duration_s: float
    sample_rate: int


@dataclass
class MasterResult:
    path: Path
    before: Metrics
    after: Metrics
    settings: MasterSettings
    notes: list[str] = field(default_factory=list)


# ---------------------------------------------------------------- analysis


def _db(value: float) -> float:
    return max(20.0 * math.log10(value), SILENCE_DB) if value > 0 else SILENCE_DB


def true_peak(data: np.ndarray) -> float:
    """Largest absolute value after OVERSAMPLE-fold oversampling (linear), block by block."""
    peak = 0.0
    for start in range(0, len(data), PEAK_BLOCK):
        low, high = max(0, start - PEAK_CONTEXT), min(len(data), start + PEAK_BLOCK + PEAK_CONTEXT)
        upsampled = signal.resample_poly(data[low:high], OVERSAMPLE, 1, axis=0)
        first = (start - low) * OVERSAMPLE
        last = first + min(PEAK_BLOCK, len(data) - start) * OVERSAMPLE
        peak = max(peak, float(np.abs(upsampled[first:last]).max()))
    return peak


def loudness(data: np.ndarray, rate: int) -> float:
    """Integrated LUFS; SILENCE_DB for silence."""
    value = float(pyloudnorm.Meter(rate).integrated_loudness(data))
    return value if math.isfinite(value) else SILENCE_DB


def measure(data: np.ndarray, rate: int) -> Metrics:
    """Metrics of audio shaped (frames, channels)."""
    sample_peak = float(np.abs(data).max())
    rms = float(np.sqrt(np.mean(np.square(data, dtype=np.float64))))
    mono = data.mean(axis=1)
    freqs, power = signal.welch(mono, rate, nperseg=min(4096, len(mono)))
    total = float(power.sum()) or 1.0
    return Metrics(
        lufs=round(loudness(data, rate), 2),
        sample_peak_db=round(_db(sample_peak), 2),
        true_peak_db=round(_db(true_peak(data)), 2),
        crest_db=round(_db(sample_peak) - _db(rms), 2) if rms > 0 else 0.0,
        low_share_pct=round(100.0 * float(power[freqs < LOW_HZ].sum()) / total, 1),
        high_share_pct=round(100.0 * float(power[freqs > HIGH_HZ].sum()) / total, 1),
        duration_s=round(len(data) / rate, 2),
        sample_rate=rate,
    )


def _read(path: Path) -> tuple[np.ndarray, int]:
    """The file as float32 (frames, channels); MasteringError if unreadable or out of limits."""
    try:
        info = soundfile.info(str(path))
        if info.duration > MAX_SECONDS:
            raise MasteringError(f"The take is longer than {MAX_SECONDS // 60} minutes: too long to master.")
        if info.duration < MIN_SECONDS:
            raise MasteringError("The take is too short to measure its loudness.")
        data, rate = soundfile.read(str(path), dtype="float32", always_2d=True)
    except (soundfile.LibsndfileError, OSError) as exc:
        raise MasteringError(f"Cannot read {path.name}: {exc}") from exc
    return data, rate


def analyze(path: str | Path) -> Metrics:
    """Metrics of an audio file (any format soundfile reads)."""
    data, rate = _read(Path(path))
    return measure(data, rate)


# ---------------------------------------------------------------- processing


def _run(board: Pedalboard, data: np.ndarray, rate: int) -> np.ndarray:
    """Apply a pedalboard to audio shaped (frames, channels)."""
    return np.ascontiguousarray(board(np.ascontiguousarray(data.T), rate).T)


def tone_board(settings: MasterSettings) -> Pedalboard:
    """Low cut (12 dB/oct), tilt EQ and compressor."""
    plugins: list = [HighpassFilter(settings.low_cut_hz), HighpassFilter(settings.low_cut_hz)]
    if settings.tilt_db:
        plugins.append(LowShelfFilter(TILT_LOW_HZ, -settings.tilt_db / 2))
        plugins.append(HighShelfFilter(TILT_HIGH_HZ, settings.tilt_db / 2))
    if settings.comp_ratio > RANGES["comp_ratio"][0]:
        plugins.append(Compressor(settings.comp_threshold_db, settings.comp_ratio, COMP_ATTACK_MS, COMP_RELEASE_MS))
    return Pedalboard(plugins)


def _odd(milliseconds: float, rate: int) -> int:
    return int(rate * milliseconds / 1000) // 2 * 2 + 1


def limit(data: np.ndarray, threshold_db: float, rate: int) -> np.ndarray:
    """Lookahead peak limiter: no sample ends above the threshold, unity gain everywhere else.

    The gain each sample needs (threshold / its largest channel value) is held for HOLD_MS around
    the peak (minimum filter) and then smoothed over SMOOTH_MS (moving average). Every sample the
    smoothing averages is at most the gain the sample itself needs (SMOOTH_MS <= HOLD_MS), so the
    result never exceeds the threshold."""
    threshold = 10 ** (threshold_db / 20)
    peak = np.abs(data).max(axis=1)
    if float(peak.max()) <= threshold:
        return data
    needed = np.minimum(1.0, threshold / np.maximum(peak, 1e-9)).astype(np.float32)
    held = ndimage.minimum_filter1d(needed, _odd(HOLD_MS, rate), mode="nearest")
    gain = ndimage.uniform_filter1d(held, _odd(SMOOTH_MS, rate), mode="nearest")
    return data * gain[:, None]


def _ceiling(data: np.ndarray, ceiling_dbtp: float) -> np.ndarray:
    """Lower the whole signal if its true peak is above the ceiling (a limiter only sees samples)."""
    allowed = 10 ** ((ceiling_dbtp - TRIM_MARGIN_DB) / 20)
    peak = true_peak(data)
    return data * np.float32(allowed / peak) if peak > allowed else data


def _normalise(shaped: np.ndarray, rate: int, settings: MasterSettings, notes: list[str]) -> np.ndarray:
    """Gain to the target, final limiter, ceiling; repeated because the limiter takes loudness away.
    Returns the pass that came closest to the target."""
    gain_db = settings.target_lufs - loudness(shaped, rate)
    best: tuple[float, float, np.ndarray] | None = None  # (distance, reached LUFS, audio)
    for _ in range(MAX_PASSES):
        gain_db = min(gain_db, MAX_GAIN_DB)
        louder = shaped * np.float32(10 ** (gain_db / 20))
        out = _ceiling(limit(louder, settings.ceiling_dbtp - FINAL_MARGIN_DB, rate), settings.ceiling_dbtp)
        reached = loudness(out, rate)
        error = settings.target_lufs - reached
        if best is None or abs(error) < best[0]:
            best = (abs(error), reached, out)
        if abs(error) <= LUFS_TOLERANCE:
            break
        gain_db += error
    assert best is not None
    if best[0] > LUFS_TOLERANCE:
        notes.append(f"Reached {best[1]:.1f} LUFS instead of {settings.target_lufs:.1f}: the ceiling and the limiter allow no more.")
    return best[2]


def master_path(source: Path, directory: Path | None = None) -> Path:
    """<name>_master.wav next to the source (name without its _float); _master_2.wav, ... if taken."""
    folder = (directory or source.parent).resolve()
    stem = source.stem.removesuffix(FLOAT_STEM)
    candidate, number = f"{stem}{MASTER_STEM}.wav", 1
    while (folder / candidate).exists():
        number += 1
        candidate = f"{stem}{MASTER_STEM}_{number}.wav"
    return inside(folder, candidate)


def _write(path: Path, audio: np.ndarray, rate: int) -> None:
    """24-bit WAV; "xb" fails instead of overwriting. A failed write leaves no partial file."""
    handle = path.open("xb")
    try:
        with handle, soundfile.SoundFile(handle, "w", samplerate=rate, channels=audio.shape[1], format="WAV", subtype=OUTPUT_SUBTYPE) as target:
            target.write(np.clip(audio, -1.0, 1.0))
    except Exception:
        path.unlink(missing_ok=True)
        raise


def master(source: str | Path, settings: MasterSettings, directory: Path | None = None) -> MasterResult:
    """Master `source` (read only) into a new <name>_master.wav; raises MasteringError."""
    source = Path(source)
    data, rate = _read(source)
    before = measure(data, rate)
    if before.lufs <= SILENT_LUFS:
        raise MasteringError("The take is silent: there is nothing to master.")
    if rate != OUTPUT_RATE:
        divisor = math.gcd(OUTPUT_RATE, rate)
        data = signal.resample_poly(data, OUTPUT_RATE // divisor, rate // divisor, axis=0).astype(np.float32)
    notes: list[str] = []
    shaped = limit(_run(tone_board(settings), data, OUTPUT_RATE), PRE_LIMIT_DB, OUTPUT_RATE)
    audio = _normalise(shaped, OUTPUT_RATE, settings, notes)
    target = master_path(source, directory)
    _write(target, audio, OUTPUT_RATE)
    logger.info("Mastered %s -> %s (%s)", source, target, settings.model_dump())
    return MasterResult(target, before, analyze(target), settings, notes)
