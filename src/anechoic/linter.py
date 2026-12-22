"""The slop detector: deterministic rules over one sound, and over a set of takes."""

import re
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from itertools import combinations
from pathlib import Path

import numpy as np
import soundfile as sf

from . import SR
from . import measure as m
from .profiles import Profile, get_profile

MAX_TAKE_SPREAD = 3.0  # LU


@dataclass(frozen=True)
class Rule:
    id: str
    name: str
    severity: str  # "error" fails the audit, "warn" does not (unless --strict)
    fixable: bool
    why: str


RULES = {
    r.id: r
    for r in (
        Rule("F01", "sample-rate", "error", True, "Engines resample anything that is not 48 kHz, badly."),
        Rule("F02", "bit-depth", "error", True, "Masters should be 24-bit PCM; quiet tails crumble at 16."),
        Rule("E01", "dc-offset", "error", True, "Offset wastes headroom and thumps on start and stop."),
        Rule("E02", "leading-silence", "error", True, "Dead air before the onset is input lag."),
        Rule("E03", "edge-click", "error", True, "A file that starts or ends off zero clicks."),
        Rule("E04", "chopped-tail", "error", True, "The sound was still ringing when the file ended."),
        Rule("E05", "trailing-silence", "warn", True, "Dead air after the tail costs memory and voices."),
        Rule("L01", "loudness", "error", True, "Off the category target by more than the tolerance."),
        Rule("L02", "true-peak", "error", True, "Inter-sample peaks over the ceiling distort in codecs."),
        Rule("L03", "clipping", "error", False, "Flat-topped waveform. Go back to the source."),
        Rule("L04", "silent", "error", False, "Nothing audible, or not-a-number samples."),
        Rule("S01", "smeared-attack", "error", False, "Diffusion blurs the first 15-40 ms, so hits land soft."),
        Rule("S02", "hf-hiss", "error", True, "Steady fizz above 14 kHz in the tail: a neural vocoder tell."),
        Rule("S03", "bandwidth-wall", "warn", False, "Spectrum stops dead: MP3 or low-rate model output."),
        Rule("S04", "phasey-stereo", "error", True, "Fake width that cancels when summed to mono."),
        Rule("S05", "flat-dynamics", "warn", False, "Percussive sound with no crest: squashed or smeared."),
        Rule("M01", "off-grid-length", "error", False, "Loop length is not a whole number of beats."),
        Rule("M02", "loop-seam", "error", True, "Waveform jumps where the loop wraps."),
        Rule("V01", "too-few-takes", "error", False, "A repeated cue needs round-robin takes."),
        Rule("V02", "duplicate-takes", "error", False, "Takes are copies, or one sound at several volumes."),
        Rule("V03", "uneven-takes", "error", True, "Takes differ in loudness by more than 3 LU."),
        Rule("V04", "mismatched-takes", "warn", False, "Takes do not sound like the same object."),
    )
}


@dataclass
class Finding:
    rule: str
    name: str
    severity: str
    fixable: bool
    message: str


@dataclass
class Report:
    file: str
    category: str
    findings: list[Finding] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)

    def add(self, rule_id: str, message: str) -> None:
        r = RULES[rule_id]
        self.findings.append(Finding(r.id, r.name, r.severity, r.fixable, message))

    @property
    def rules(self) -> set[str]:
        return {f.rule for f in self.findings}

    @property
    def passed(self) -> bool:
        return not any(f.severity == "error" for f in self.findings)

    def to_dict(self) -> dict:
        return {"passed": self.passed, **asdict(self)}


def lint(
    audio: np.ndarray, sr: int, profile: Profile, name: str = "audio", subtype: str = "PCM_24",
    bpm: float | None = None,
) -> Report:
    audio = m.as_2d(audio)
    report = Report(name, profile.name)
    if not len(audio) or not np.isfinite(audio).all() or np.abs(audio).max() < 1e-4:
        report.add("L04", "no audible signal, or invalid samples")
        return report

    lufs = m.loudness(audio, sr, integrated=profile.loop)
    peak = m.true_peak_db(audio)
    dc = float(np.abs(audio.mean(axis=0)).max())
    # An offset would hide silence and swamp the ratios, so judge the rest without it.
    ac = audio - np.median(audio, axis=0) if dc > 0.001 else audio
    hiss, corr = m.hiss_ratio(ac, sr), m.correlation(ac)
    lead = m.onset_index(ac) / sr * 1000
    attack, crest = m.attack_ms(ac, sr), m.crest_db(ac, sr)
    report.metrics = {
        k: round(float(v), 4)
        for k, v in {
            "sample_rate": sr, "seconds": len(audio) / sr, "lufs": lufs, "true_peak_dbtp": peak,
            "dc_offset": dc, "leading_ms": lead, "attack_ms": attack, "hiss_ratio": hiss,
            "correlation": corr, "crest_db": crest, "centroid_hz": m.centroid_hz(audio, sr),
        }.items()
    }

    if sr != SR:
        report.add("F01", f"{sr} Hz, expected {SR} Hz")
    if subtype != "PCM_24":
        report.add("F02", f"{subtype}, expected PCM_24")

    if dc > 0.001:
        report.add("E01", f"DC offset {dc:.4f}, limit 0.001")
    if profile.max_leading_ms is not None and lead > profile.max_leading_ms:
        report.add("E02", f"{lead:.1f} ms before the onset, limit {profile.max_leading_ms} ms")
    if not profile.loop:
        edge = float(max(np.abs(audio[0]).max(), np.abs(audio[-1]).max()))
        if edge > 0.002:
            report.add("E03", f"file edge sits at {edge:.4f}, limit 0.002")
        tail = m.tail_level_db(ac, sr)
        if tail > -30:
            report.add("E04", f"still at {tail:.0f} dB relative to peak when the file ends, limit -30 dB")
        dead = (len(ac) - m.end_index(ac)) / sr * 1000
        if dead > 250:
            report.add("E05", f"{dead:.0f} ms of silence after the tail, limit 250 ms")

    # Too quiet only counts when there is headroom to raise it: a 20 ms tick at its peak
    # ceiling cannot also reach a loudness target without being crushed.
    headroom = profile.peak_ceiling_dbtp - peak
    off = lufs - profile.target_lufs
    if off > profile.lufs_tolerance or (off < -profile.lufs_tolerance and headroom > 1.0):
        report.add("L01", f"{lufs:.1f} LUFS, target {profile.target_lufs:g} ±{profile.lufs_tolerance:g}")
    if peak > profile.peak_ceiling_dbtp + 0.05:
        report.add("L02", f"{peak:.2f} dBTP, ceiling {profile.peak_ceiling_dbtp:g} dBTP")
    clipped = m.clipped_samples(audio)
    if clipped:
        report.add("L03", f"{clipped} samples in flat-topped runs")

    if profile.max_attack_ms is not None and attack > profile.max_attack_ms:
        report.add(
            "S01",
            f"attack takes {attack:.1f} ms, limit {profile.max_attack_ms:g} ms; "
            "graft a transient with `anechoic deslop`",
        )
    if hiss > profile.max_hiss_ratio:
        report.add("S02", f"{hiss:.0%} of tail energy is above 14 kHz, limit {profile.max_hiss_ratio:.0%}")
    drop, freq = m.spectral_cliff(audio, sr)
    if drop > 30:
        report.add("S03", f"spectrum falls {drop:.0f} dB at {freq / 1000:.1f} kHz")
    if corr < profile.min_correlation:
        report.add("S04", f"left/right correlation {corr:.2f}, minimum {profile.min_correlation:g}")
    if profile.max_attack_ms is not None and crest < 6:
        report.add("S05", f"crest factor {crest:.1f} dB, expected 6 dB or more")

    if profile.loop:
        if bpm:
            beats = len(audio) / sr * bpm / 60
            drift = abs(beats - round(beats)) * 60 / bpm * sr
            if round(beats) < 1 or drift > 1:
                report.add("M01", f"{beats:.3f} beats at {bpm:g} BPM ({drift:.0f} samples off the grid)")
        jump = m.seam_jump(audio)
        if jump > 2:
            report.add("M02", f"seam step is {jump:.1f}x the steepest step inside the loop, limit 2x")
    return report


def lint_set(takes: list[np.ndarray], sr: int, profile: Profile, name: str) -> Report:
    """Compare the round-robin takes of one cue with each other."""
    takes = [m.as_2d(t) for t in takes]
    report = Report(name, profile.name, metrics={"takes": len(takes)})
    if len(takes) < profile.min_takes:
        report.add("V01", f"{len(takes)} take(s), {profile.name} needs {profile.min_takes}; or pass --one-off")
    if len(takes) < 2 or any(not len(t) or np.abs(t).max() < 1e-4 for t in takes):
        return report
    pairs = {(i + 1, j + 1): m.similarity(takes[i], takes[j]) for i, j in combinations(range(len(takes)), 2)}
    worst = max(pairs, key=pairs.get)
    report.metrics["max_similarity"] = round(pairs[worst], 3)
    if pairs[worst] > 0.98:
        report.add("V02", f"takes {worst[0]} and {worst[1]} are {pairs[worst]:.1%} the same waveform")
    levels = [m.loudness(t, sr, integrated=profile.loop) for t in takes]
    spread = max(levels) - min(levels)
    report.metrics["loudness_spread_lu"] = round(spread, 2)
    if spread > MAX_TAKE_SPREAD:
        report.add("V03", f"takes span {spread:.1f} LU, limit {MAX_TAKE_SPREAD:g} LU")
    centroids = [m.centroid_hz(t, sr) for t in takes]
    ratio = max(centroids) / max(min(centroids), 1)
    report.metrics["brightness_ratio"] = round(ratio, 2)
    if ratio > 2.5:
        report.add("V04", f"brightness varies {ratio:.1f}x between takes, limit 2.5x")
    return report


def read_wav(path: Path) -> tuple[np.ndarray, int, str]:
    audio, sr = sf.read(str(path), always_2d=True, dtype="float64")
    return audio, sr, sf.info(str(path)).subtype


def find_audio(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise ValueError(f"no such file or folder: {path}")
    files = sorted(p for p in path.rglob("*") if p.suffix.lower() in {".wav", ".flac", ".ogg", ".mp3"})
    if not files:
        raise ValueError(f"no audio files in {path}")
    return files


def cue_name(path: Path) -> str:
    """`slash_01.wav` and `slash_02.wav` are takes of the cue `slash`."""
    return re.sub(r"[_\-. ]?\d+$", "", path.stem) or path.stem


def audit(path: str | Path, category: str, bpm: float | None = None, one_off: bool = False) -> list[Report]:
    """Lint a file, or every file in a folder plus each group of takes."""
    path, profile = Path(path), get_profile(category)
    reports, groups = [], defaultdict(list)
    for file in find_audio(path):
        audio, sr, subtype = read_wav(file)
        reports.append(lint(audio, sr, profile, str(file), subtype, bpm))
        groups[file.parent / cue_name(file)].append((audio, sr))
    if path.is_dir():
        for cue, takes in groups.items():
            if one_off and len(takes) == 1 or len({sr for _, sr in takes}) > 1:
                continue
            reports.append(lint_set([a for a, _ in takes], takes[0][1], profile, f"{cue}_* (set)"))
    return reports
