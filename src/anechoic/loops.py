"""Cut music stems and beds to an exact beat length that loops without a seam."""

import numpy as np
from scipy.signal import lfilter, resample_poly

from . import SR
from . import measure as m


def beat_samples(bpm: float, beats: float) -> int:
    if bpm <= 0 or beats <= 0:
        raise ValueError("bpm and beats must be positive")
    return round(60 / bpm * SR * beats)


def _dip(audio: np.ndarray, freq: float, gain_db: float, q: float = 1.0) -> np.ndarray:
    """RBJ peaking EQ."""
    a, w = 10 ** (gain_db / 40), 2 * np.pi * freq / SR
    alpha, cos = np.sin(w) / (2 * q), np.cos(w)
    a0 = 1 + alpha / a
    b = np.array([1 + alpha * a, -2 * cos, 1 - alpha * a]) / a0
    return lfilter(b, np.array([1, -2 * cos / a0, (1 - alpha / a) / a0]), audio, axis=0)


def cut_loop(
    audio: np.ndarray, sr: int, bpm: float, beats: float, start_ms: float = 0.0,
    crossfade_ms: float = 20.0, pocket: bool = False,
) -> np.ndarray:
    """Take exactly `beats` beats. Audio past the loop point is folded into the loop start,
    so ringing tails survive the wrap. `pocket` dips 300 Hz and 3.2 kHz by 3 dB to leave room for SFX.
    """
    audio = m.as_2d(audio)
    if sr != SR:
        g = np.gcd(SR, sr)
        audio = resample_poly(audio, SR // g, sr // g, axis=0)
    length, start = beat_samples(bpm, beats), int(start_ms * SR / 1000)
    if start + length > len(audio):
        have = max(len(audio) - start, 0) / SR * bpm / 60
        raise ValueError(f"source holds {have:.2f} beats after start_ms, {beats:g} requested")
    if pocket:
        audio = _dip(_dip(audio, 300, -3), 3200, -3)
    loop = audio[start : start + length].copy()
    n = min(int(crossfade_ms * SR / 1000), len(audio) - start - length, length // 2)
    if n > 1:
        # At the wrap the outgoing side continues into the audio that really followed it.
        fade = np.linspace(0, 1, n)[:, None]
        loop[:n] = loop[:n] * np.sqrt(fade) + audio[start + length : start + length + n] * np.sqrt(1 - fade)
    return loop
