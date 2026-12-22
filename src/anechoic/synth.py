"""Sound sources. Pure DSP, so attacks stay sharp and the same seed gives the same samples.

Every generator takes `rng`, `pitch` (a frequency multiplier) and `stretch` (a time multiplier)
from the take, plus its own parameters from the spec, and returns mono audio at 48 kHz.
"""

from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, istft, resample, sosfilt, stft

from . import SR

NYQUIST = SR / 2

# Partial ratios and how much faster high partials die than low ones.
MATERIALS = {
    "metal": ((1, 2.756, 5.404, 8.933, 13.34, 18.64), 0.6),
    "glass": ((1, 2.32, 4.25, 6.63, 9.38), 0.8),
    "crystal": ((1, 2.0, 3.01, 4.17, 5.43, 6.8), 0.5),
    "wood": ((1, 2.57, 4.95, 7.9), 1.6),
    "stone": ((1, 1.47, 2.09, 2.56, 3.39, 4.08, 5.2), 1.3),
}


def _time(ms: float) -> np.ndarray:
    return np.arange(max(int(SR * ms / 1000), 16)) / SR


def _decay(t: np.ndarray, decay_ms: float, attack_ms: float = 0.2) -> np.ndarray:
    """Fast attack, then exponential decay reaching -60 dB at `decay_ms`."""
    return np.minimum(t / (attack_ms / 1000), 1) * np.exp(-6.91 * t / (decay_ms / 1000))


def _band(audio: np.ndarray, low: float, high: float) -> np.ndarray:
    low, high = max(low, 20), min(high, NYQUIST * 0.95)
    if low >= high:
        raise ValueError(f"empty frequency band {low:g}-{high:g} Hz")
    return sosfilt(butter(2, [low, high], "bandpass", fs=SR, output="sos"), audio)


def click(rng, pitch, stretch, freq=3500.0, decay_ms=18.0, tone=0.4):
    """Contact transient: a short noise burst with some pitch in it."""
    t = _time(decay_ms * stretch * 1.3)
    f = freq * pitch
    noise = _band(rng.standard_normal(len(t)), f / 2, f * 2)
    noise /= np.abs(noise).max()
    return ((1 - tone) * noise + tone * np.sin(2 * np.pi * f * t)) * _decay(t, decay_ms * stretch)


def punch(rng, pitch, stretch, freq=55.0, start_hz=240.0, sweep_ms=18.0, decay_ms=220.0, drive=1.5):
    """Low-end weight: a sine that drops from `start_hz` to `freq`."""
    t = _time(decay_ms * stretch * 1.2)
    f = pitch * (freq + (start_hz - freq) * np.exp(-t / (sweep_ms / 1000)))
    body = np.sin(2 * np.pi * np.cumsum(f) / SR)
    return np.tanh(drive * body * _decay(t, decay_ms * stretch, 0.5))


def modal(rng, pitch, stretch, material="metal", freq=900.0, decay_ms=350.0, hardness=0.6):
    """A struck object: a bank of decaying partials. `hardness` 0-1 is the striker (felt to steel)."""
    if material not in MATERIALS:
        raise ValueError(f"unknown material {material!r}; choose from {', '.join(MATERIALS)}")
    ratios, damping = MATERIALS[material]
    t = _time(decay_ms * stretch * 1.2)
    cutoff = 800 * 20**hardness
    out = np.zeros(len(t))
    for ratio in ratios:
        f = freq * pitch * ratio * (1 + rng.normal(0, 0.004))
        if f < NYQUIST * 0.9:
            level = np.exp(-f / cutoff) * rng.uniform(0.7, 1.0)
            out += level * np.sin(2 * np.pi * f * t) * _decay(t, decay_ms * stretch / ratio**damping)
    return out


def whoosh(rng, pitch, stretch, start_hz=500.0, peak_hz=3500.0, end_hz=700.0, duration_ms=260.0,
           peak_at=0.4, width_oct=1.2):
    """Air movement: a noise band whose centre rises and falls. `peak_at` 0-1 places the pass-by."""
    if not 0 < peak_at < 1:
        raise ValueError("peak_at must be between 0 and 1")
    t = _time(duration_ms * stretch)
    x = np.linspace(0, 1, len(t))
    freqs, _, spec = stft(rng.standard_normal(len(t)), SR, nperseg=512, noverlap=384)
    frames = np.linspace(0, 1, spec.shape[1])
    centre = np.interp(frames, [0, peak_at, 1], np.log2(np.array([start_hz, peak_hz, end_hz]) * pitch))
    octaves = np.log2(np.maximum(freqs, 20))[:, None] - centre
    _, out = istft(spec * np.exp(-0.5 * (octaves / (width_oct / 2)) ** 2), SR, nperseg=512, noverlap=384)
    out = np.resize(out, len(t))
    env = np.where(x < peak_at, (x / peak_at) ** 1.5, ((1 - x) / (1 - peak_at)) ** 2.5)
    return out * env


def noise(rng, pitch, stretch, low_hz=200.0, high_hz=6000.0, attack_ms=5.0, decay_ms=600.0):
    """Filtered noise with a decay: debris, breath, tails."""
    t = _time((attack_ms + decay_ms) * stretch)
    return _band(rng.standard_normal(len(t)), low_hz * pitch, high_hz * pitch) * _decay(
        t, decay_ms * stretch, max(attack_ms, 0.2)
    )


def grains(rng, pitch, stretch, count=24, spread_ms=300.0, freq=3000.0, spread_oct=1.0, decay_ms=25.0):
    """A scatter of tiny hits thinning out over time: debris, sparks, coins."""
    out = np.zeros(int(SR * (spread_ms * stretch + decay_ms * 1.5) / 1000) + 16)
    for _ in range(int(count)):
        start = int(SR * spread_ms * stretch / 1000 * rng.random() ** 2)
        f = min(freq * pitch * 2 ** rng.uniform(-spread_oct, spread_oct), NYQUIST * 0.8)
        t = _time(decay_ms * rng.uniform(0.5, 1.2))
        out[start : start + len(t)] += rng.uniform(0.3, 1) * np.sin(2 * np.pi * f * t) * _decay(t, t[-1] * 1000)
    return out


def chime(rng, pitch, stretch, freq=880.0, intervals=(0, 7), spacing_ms=45.0, decay_ms=260.0, brightness=0.35):
    """Short pitched notes, `intervals` in semitones from `freq`: confirms, combos, pickups."""
    note = _time(decay_ms * stretch * 1.2)
    gap = int(SR * spacing_ms * stretch / 1000)
    out = np.zeros(len(note) + gap * max(len(intervals) - 1, 0))
    for i, semitones in enumerate(intervals):
        f = freq * pitch * 2 ** (semitones / 12)
        for partial in range(1, 6):
            if f * partial < NYQUIST * 0.9:
                level = brightness ** (partial - 1) * rng.uniform(0.85, 1)
                tone = np.sin(2 * np.pi * f * partial * (1 + rng.normal(0, 0.0008)) * note)
                out[i * gap : i * gap + len(note)] += level * tone * _decay(
                    note, decay_ms * stretch / partial**0.7, 0.8
                )
    return out



def file(rng, pitch, stretch, path="", origin="", start_ms=0.0, length_ms=0.0, fade_in_ms=0.0,
         low_hz=0.0, high_hz=0.0):
    """An existing recording or neural render. `origin` is "recorded" or "neural"."""
    audio, sr = sf.read(str(Path(path)), always_2d=True, dtype="float64")
    audio = audio.mean(axis=1)[int(start_ms * sr / 1000) :]
    if length_ms:
        audio = audio[: int(length_ms * sr / 1000)]
    if len(audio) < 32:
        raise ValueError(f"{path}: nothing left after start_ms/length_ms")
    # Resampling and pitch in one step, like changing tape speed.
    audio = resample(np.pad(audio, 64), int((len(audio) + 128) * SR / sr / pitch))
    if low_hz:
        audio = sosfilt(butter(2, low_hz * pitch, "highpass", fs=SR, output="sos"), audio)
    if high_hz:
        audio = sosfilt(butter(2, min(high_hz * pitch, NYQUIST * 0.95), fs=SR, output="sos"), audio)
    fade = min(int(SR * fade_in_ms / 1000), len(audio))
    if fade:
        audio[:fade] *= np.linspace(0, 1, fade) ** 2
    return audio


GENERATORS = {g.__name__: g for g in (click, punch, modal, whoosh, noise, grains, chime, file)}
