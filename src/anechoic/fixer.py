"""Deterministic repairs. Only touches what the linter flagged, so clean files come back unchanged."""

from collections import defaultdict
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfilt, sosfilt_zi

from . import SR
from . import measure as m
from .linter import MAX_TAKE_SPREAD, Report, audit, cue_name, find_audio, lint, read_wav
from .profiles import Profile, get_profile


def _fade(audio: np.ndarray, start: int, end: int, power: int = 1) -> np.ndarray:
    audio = audio.copy()
    if start > 1:
        audio[:start] *= np.sin(np.linspace(0, np.pi / 2, start))[:, None] ** power
    if end > 1:
        audio[-end:] *= np.sin(np.linspace(np.pi / 2, 0, end))[:, None] ** power
    return audio


def _declick(audio: np.ndarray, sr: int) -> np.ndarray:
    """0.5 ms in, 5 ms out: long enough to stop a click, short enough to keep the punch."""
    audible = 0.001 * np.abs(audio).max()
    start, end = (np.abs(audio[i]).max() > audible for i in (0, -1))
    return _fade(audio, int(0.0005 * sr) * start, min(int(0.005 * sr), len(audio) // 4) * end)


def _remove_dc(audio: np.ndarray, sr: int) -> np.ndarray:
    sos = butter(2, 15, "highpass", fs=sr, output="sos")
    zi = sosfilt_zi(sos)[:, :, None] * audio[0]
    return sosfilt(sos, audio, axis=0, zi=zi)[0]


def _center(audio: np.ndarray, sr: int) -> np.ndarray:
    """Cancel the leftover mean under the sound's own envelope, so edges and tail stay at zero."""
    if np.abs(audio.mean(axis=0)).max() <= 0.0003 * np.abs(audio).max():
        return audio
    weight = m.envelope(audio, sr, 5)[:, None] * np.sin(np.linspace(0, np.pi, len(audio)))[:, None]
    return audio - weight * audio.sum(axis=0) / max(weight.sum(), 1e-12)


def _tame_hiss(audio: np.ndarray, sr: int, limit: float) -> np.ndarray:
    """Low-pass the tail only; the attack crossfades out dry over 30 ms."""
    start = min(m.onset_index(audio) + int(0.01 * sr), len(audio) - 1)
    wet = np.clip((np.arange(len(audio)) - start) / (0.03 * sr), 0, 1)[:, None]
    for cutoff in (14000, 12000, 10000, 8000, 6000):
        filtered = sosfilt(butter(4, cutoff, fs=sr, output="sos"), audio, axis=0)
        out = audio * (1 - wet) + filtered * wet
        if m.hiss_ratio(out, sr) <= limit * 0.9:
            break
    return out


def _narrow(audio: np.ndarray, minimum: float) -> np.ndarray:
    mid, side = audio.mean(axis=1), (audio[:, 0] - audio[:, 1]) / 2
    for _ in range(40):
        if m.correlation(audio) >= minimum + 0.02:
            break
        side = side * 0.85
        audio = np.stack([mid + side, mid - side], axis=1)
    return audio


def _heal_seam(audio: np.ndarray, sr: int) -> np.ndarray:
    """Bend both ends of the loop to a shared value over 5 ms, keeping its length."""
    n = min(int(0.005 * sr), len(audio) // 4)
    step = (audio[-1] - audio[0]) / 2
    ramp = (np.cos(np.linspace(0, np.pi, n)) + 1)[:, None] / 2
    audio = audio.copy()
    audio[:n] += ramp * step
    audio[-n:] -= ramp[::-1] * step
    return audio


def fix_audio(audio: np.ndarray, sr: int, profile: Profile, subtype: str = "PCM_24") -> tuple[np.ndarray, list[str]]:
    """Return repaired 48 kHz audio and the ids of the rules that were repaired."""
    audio = m.as_2d(audio)
    before = lint(audio, sr, profile, subtype=subtype).rules
    if "L04" in before:
        raise ValueError("nothing to repair: the file is silent or has invalid samples")
    if not before:
        return audio, []
    if sr != SR:
        g = gcd(SR, sr)
        audio, sr = resample_poly(audio, SR // g, sr // g, axis=0), SR
    found = lint(audio, sr, profile).rules | before
    if "E01" in found:
        audio = _remove_dc(audio, sr)
        found |= lint(audio, sr, profile).rules
    if profile.max_leading_ms is not None:
        lead = m.onset_index(audio)
        if lead / sr * 1000 > 0.8 * profile.max_leading_ms:
            audio = audio[max(0, lead - 12) :]  # 0.25 ms of pre-roll
    if not profile.loop and len(audio) - m.end_index(audio) > 0.25 * sr:
        audio = audio[: m.end_index(audio) + int(0.01 * sr)]
    if "S04" in found:
        audio = _narrow(audio, profile.min_correlation)
    if "S02" in found:
        audio = _tame_hiss(audio, sr, profile.max_hiss_ratio)
    if profile.loop:
        if m.seam_jump(audio) > 2:
            audio = _heal_seam(audio, sr)
    else:
        if m.tail_level_db(audio, sr) > -30:
            audio = _fade(audio, 0, min(int(0.15 * sr), len(audio) // 3), power=4)
        audio = _declick(audio, sr)
        audio = _center(audio, sr)
    after = lint(audio, sr, profile).rules
    if after & {"L01", "L02"}:
        gain = min(
            profile.target_lufs - m.loudness(audio, sr, integrated=profile.loop),
            profile.peak_ceiling_dbtp - 0.1 - m.true_peak_db(audio),
        )
        audio = audio * 10 ** (gain / 20)
    remaining = lint(audio, sr, profile).rules
    return audio, sorted(before - remaining)


def _soft_clip(audio: np.ndarray, gain_db: float, profile: Profile) -> np.ndarray:
    """Round peaks off at the ceiling, 4x oversampled so the clipping does not alias."""
    ceiling = 10 ** (profile.peak_ceiling_dbtp / 20)
    knee = 0.6 * ceiling
    up = resample_poly(audio * 10 ** (gain_db / 20), 4, 1, axis=0)
    size = np.abs(up)
    over = knee + (ceiling - knee) * np.tanh((size - knee) / (ceiling - knee))
    out = resample_poly(np.where(size > knee, np.sign(up) * over, up), 1, 4, axis=0)
    out = _center(out if profile.loop else _declick(out, SR), SR)
    return out * 10 ** ((profile.peak_ceiling_dbtp - 0.1 - m.true_peak_db(out)) / 20)


def match_takes(takes: list[np.ndarray], profile: Profile) -> list[np.ndarray]:
    """Bring quiet takes up to the rest. They are usually held down by one random peak, so round
    that peak off by up to 6 dB instead of dragging the whole set down."""
    levels = [m.loudness(t, SR, integrated=profile.loop) for t in takes]
    goal = max(levels) - MAX_TAKE_SPREAD + 0.5
    if max(levels) - min(levels) <= MAX_TAKE_SPREAD:
        return takes
    out = []
    for take, level in zip(takes, levels):
        louder = take
        for gain in np.arange(0.5, 6.5, 0.5):
            if level >= goal:
                break
            louder = _soft_clip(take, gain, profile)
            level = m.loudness(louder, SR, integrated=profile.loop)
        out.append(louder)
    return out


def write_wav(path: Path, audio: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), audio, SR, subtype="PCM_24")


def fix(
    path: str | Path, category: str, out: str | Path | None = None, in_place: bool = False,
    bpm: float | None = None, one_off: bool = False,
) -> tuple[dict[str, list[str]], list[Report]]:
    """Repair a file or folder into `out` (default: a `fixed` folder beside the source)."""
    path, profile = Path(path), get_profile(category)
    root = path if path.is_dir() else path.parent
    target = root if in_place else Path(out) if out else root / "fixed"
    # Never pick up our own earlier output when it sits inside the source folder.
    files = [f for f in find_audio(path) if in_place or not f.resolve().is_relative_to(target.resolve())]
    repaired, cues = {}, defaultdict(list)
    for file in files:
        audio, sr, subtype = read_wav(file)
        try:
            fixed, rules = fix_audio(audio, sr, profile, subtype)
        except ValueError as error:
            raise ValueError(f"{file}: {error}") from None
        destination = (target / file.relative_to(root)).with_suffix(".wav")
        cues[destination.parent / cue_name(file)].append((file, destination, fixed, rules))
    for takes in cues.values():
        matched = match_takes([t[2] for t in takes], profile)
        for (file, destination, fixed, rules), audio in zip(takes, matched):
            if audio is not fixed:
                rules = [*rules, "V03"]
            if rules or destination != file:
                write_wav(destination, audio)
            repaired[str(destination)] = rules
    reports = audit(target if path.is_dir() else next(iter(repaired)), category, bpm, one_off)
    return repaired, reports
