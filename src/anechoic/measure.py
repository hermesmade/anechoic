"""Measurements. Every function takes float audio shaped (frames, channels)."""

import numpy as np
from scipy.signal import butter, lfilter, resample_poly, sosfilt, welch


def db(x: float) -> float:
    return 20.0 * float(np.log10(max(float(x), 1e-10)))


def as_2d(audio: np.ndarray) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float64)
    return audio[:, None] if audio.ndim == 1 else audio


def _k_weight(audio: np.ndarray, sr: int) -> np.ndarray:
    """ITU-R BS.1770 K-weighting, with the filters re-derived for any sample rate."""
    # Stage 1: high shelf
    f0, gain, q = 1681.974450955533, 3.999843853973347, 0.7071752369554196
    k = np.tan(np.pi * f0 / sr)
    vh, vb = 10 ** (gain / 20), 10 ** (gain / 20 * 0.4996667741545416)
    a0 = 1 + k / q + k * k
    b = np.array([vh + vb * k / q + k * k, 2 * (k * k - vh), vh - vb * k / q + k * k]) / a0
    a = np.array([1, 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0])
    out = lfilter(b, a, audio, axis=0)
    # Stage 2: high pass
    f0, q = 38.13547087602444, 0.5003270373238773
    k = np.tan(np.pi * f0 / sr)
    a0 = 1 + k / q + k * k
    a = np.array([1, 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0])
    return lfilter([1.0, -2.0, 1.0], a, out, axis=0)


def _block_power(audio: np.ndarray, sr: int) -> np.ndarray:
    """Mean-square power of 400 ms blocks with 75% overlap; short clips are zero padded."""
    size, hop = int(0.4 * sr), int(0.1 * sr)
    if len(audio) < size:
        audio = np.pad(audio, ((0, size - len(audio)), (0, 0)))
    cumulative = np.vstack([np.zeros(audio.shape[1]), np.cumsum(_k_weight(audio, sr) ** 2, axis=0)])
    starts = np.arange(0, len(audio) - size + 1, hop)
    return ((cumulative[starts + size] - cumulative[starts]) / size).sum(axis=1)


def _lufs(power: float) -> float:
    return -0.691 + 10 * float(np.log10(power)) if power > 1e-12 else float("-inf")


def loudness(audio: np.ndarray, sr: int, integrated: bool) -> float:
    """LUFS. Loops use gated integrated loudness; one-shots use the loudest 400 ms block.

    Integrated loudness is undefined below 400 ms and punishes long tails, so it is the wrong
    ruler for a 60 ms click.
    """
    power = _block_power(audio, sr)
    if not integrated:
        return _lufs(power.max())
    power = power[power > 10 ** ((-70 + 0.691) / 10)]
    if not len(power):
        return float("-inf")
    return _lufs(power[power > power.mean() * 0.1].mean())


def true_peak_db(audio: np.ndarray) -> float:
    """4x oversampled peak in dBTP."""
    padded = np.pad(audio, ((32, 32), (0, 0)))
    return db(max(np.abs(resample_poly(padded, 4, 1, axis=0)).max(), np.abs(audio).max()))


def onset_index(audio: np.ndarray) -> int:
    """First frame within 50 dB of the peak."""
    mono = np.abs(audio).max(axis=1)
    return int(np.argmax(mono >= mono.max() * 10 ** (-50 / 20)))


def end_index(audio: np.ndarray) -> int:
    """One past the last frame within 70 dB of the peak."""
    mono = np.abs(audio).max(axis=1)
    return len(mono) - int(np.argmax(mono[::-1] >= mono.max() * 10 ** (-70 / 20)))


def envelope(audio: np.ndarray, sr: int, ms: float = 1.0) -> np.ndarray:
    size = max(1, int(sr * ms / 1000))
    power = np.convolve((audio**2).mean(axis=1), np.ones(size) / size)[: len(audio)]
    return np.sqrt(np.maximum(power, 0))


def attack_ms(audio: np.ndarray, sr: int) -> float:
    """How long the first hit takes to form: 10% of the overall peak up to 70% of the loudest
    point in the next 60 ms. Looking only at the first hit keeps a chime whose second note is
    louder from reading as one slow attack."""
    env = envelope(audio, sr)
    start = int(np.argmax(env >= 0.1 * env.max()))
    first = env[start : start + int(0.06 * sr)]
    return int(np.argmax(first >= 0.7 * first.max())) / sr * 1000


def hiss_ratio(audio: np.ndarray, sr: int) -> float:
    """Share of energy above 14 kHz in the second half of the sound."""
    tail = audio[: end_index(audio)]
    tail = tail[len(tail) // 2 :]
    if len(tail) < 256 or sr <= 30000:
        return 0.0
    high = sosfilt(butter(4, 14000, "highpass", fs=sr, output="sos"), tail, axis=0)
    return float((high**2).sum() / max((tail**2).sum(), 1e-20))


def correlation(audio: np.ndarray) -> float:
    if audio.shape[1] != 2 or audio.std(axis=0).min() < 1e-6:
        return 1.0
    return float(np.corrcoef(audio.T)[0, 1])


def spectral_cliff(audio: np.ndarray, sr: int) -> tuple[float, float]:
    """(drop in dB, frequency) of the steepest fall across 1 kHz between 10 and 20 kHz.

    Codecs and models trained below 48 kHz leave a wall; natural and synthesised sounds roll off.
    """
    if len(audio) < 2048 or sr < 44100:
        return 0.0, 0.0
    freqs, psd = welch(audio.mean(axis=1), sr, nperseg=2048)
    level = 10 * np.log10(psd + 1e-20)
    worst = (0.0, 0.0)
    for f in range(10000, 20001, 250):
        below = level[(freqs >= f - 1000) & (freqs < f)].mean()
        above = level[(freqs >= f + 500) & (freqs < f + 1500)].mean()
        if below > level.max() - 75 and below - above > worst[0]:
            worst = (float(below - above), float(f))
    return worst


def crest_db(audio: np.ndarray, sr: int) -> float:
    """Peak over the RMS of the sound's active part."""
    active = audio[onset_index(audio) : end_index(audio)]
    return db(np.abs(active).max()) - db(np.sqrt((active**2).mean()))


def clipped_samples(audio: np.ndarray) -> int:
    """Samples sitting in runs of five or more at exactly the peak value: a flat top."""
    peak = np.abs(audio).max()
    if peak < 0.25:
        return 0
    total = 0
    for channel in audio.T:
        flat = np.concatenate([[0], (np.abs(channel) >= peak * (1 - 1e-6)).astype(int), [0]])
        edges = np.flatnonzero(np.diff(flat))
        runs = edges[1::2] - edges[::2]
        total += int(runs[runs >= 5].sum())
    return total


def tail_level_db(audio: np.ndarray, sr: int) -> float:
    """Level of the last few milliseconds relative to the peak: high means the tail was cut."""
    size = max(1, min(int(0.01 * sr), len(audio) // 20))
    return db(np.sqrt((audio[-size:] ** 2).mean())) - db(np.abs(audio).max())


def seam_jump(audio: np.ndarray) -> float:
    """Loop seam step relative to the largest ordinary sample-to-sample step."""
    if len(audio) < 100:
        return 0.0
    typical = np.percentile(np.abs(np.diff(audio, axis=0)), 99.9)
    return float(np.abs(audio[0] - audio[-1]).max() / max(typical, 1e-6))


def centroid_hz(audio: np.ndarray, sr: int) -> float:
    spectrum = np.abs(np.fft.rfft(audio.mean(axis=1))) ** 2
    freqs = np.fft.rfftfreq(len(audio), 1 / sr)
    return float((spectrum * freqs).sum() / max(spectrum.sum(), 1e-20))


def similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Peak normalised cross-correlation: 1.0 means one take is a copy of the other."""
    a, b = a.mean(axis=1), b.mean(axis=1)
    size = 2 ** int(np.ceil(np.log2(len(a) + len(b))))
    cross = np.fft.irfft(np.fft.rfft(a, size) * np.conj(np.fft.rfft(b, size)), size)
    return float(np.abs(cross).max() / max(np.sqrt((a**2).sum() * (b**2).sum()), 1e-20))
