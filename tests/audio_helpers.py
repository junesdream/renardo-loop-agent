"""Test signals for the mastering tests (numpy only, no audio device). Not a test module."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile
from scipy import signal

RATE = 44100


def sine(hz: float, seconds: float = 4.0, peak: float = 0.1, rate: int = RATE, phase: float = 0.0) -> np.ndarray:
    """A stereo sine, shaped (frames, 2); peak is the linear amplitude."""
    t = np.arange(int(rate * seconds)) / rate
    mono = peak * np.sin(2 * np.pi * hz * t + phase)
    return np.stack([mono, mono], axis=1).astype(np.float32)


def music_like(seconds: float = 6.0, rate: int = RATE, seed: int = 1, level: float = 0.1) -> np.ndarray:
    """Low-passed noise plus a decaying 55 Hz kick every half second: a peaky, bass-heavy take."""
    rng = np.random.default_rng(seed)
    frames = int(rate * seconds)
    taps, state = signal.butter(2, 3000, fs=rate)
    noise = signal.lfilter(taps, state, rng.normal(size=(frames, 2)), axis=0) * level
    kick = np.zeros(frames)
    burst = np.arange(8000) / rate
    for start in range(0, frames - 8000, rate // 2):
        kick[start : start + 8000] += 0.8 * np.sin(2 * np.pi * 55 * burst) * np.exp(-burst * 18)
    return (noise + kick[:, None]).astype(np.float32)


def white_noise(seconds: float = 4.0, rate: int = RATE, seed: int = 2, level: float = 0.1) -> np.ndarray:
    return (np.random.default_rng(seed).normal(size=(int(rate * seconds), 2)) * level).astype(np.float32)


def write_float(path: Path, data: np.ndarray, rate: int = RATE) -> Path:
    """A 32-bit float WAV, like the take's <name>_float.wav."""
    soundfile.write(str(path), data, rate, subtype="FLOAT")
    return path
