"""Sound as code: a JSON spec describes layers, and rendering it is repeatable."""

import inspect
import json
from pathlib import Path

import numpy as np

from . import SR
from . import measure as m
from .fixer import fix_audio, match_takes, write_wav
from .linter import Report, audit, read_wav
from .profiles import get_profile
from .synth import GENERATORS

ROLES = ("transient", "body", "tail")
SPEC_KEYS = {"name", "category", "seed", "variants", "vary", "layers"}
LAYER_KEYS = {"role", "type", "at_ms", "gain_db", "pan", "width", "params"}
VARY = {"pitch_oct": 0.06, "time": 0.1, "gain_db": 1.0, "offset_ms": 2.0}


def _params(generator) -> dict:
    return {
        k: p.default
        for k, p in inspect.signature(generator).parameters.items()
        if k not in ("rng", "pitch", "stretch")
    }


def catalog() -> dict:
    """Layer types with their documentation and default parameters."""
    return {name: {"about": inspect.getdoc(g), "params": _params(g)} for name, g in GENERATORS.items()}


def _reject_unknown(given, allowed, where: str) -> None:
    unknown = set(given) - set(allowed)
    if unknown:
        raise ValueError(f"{where}: unknown {', '.join(sorted(unknown))}; allowed: {', '.join(sorted(allowed))}")


def validate(spec: dict) -> None:
    _reject_unknown(spec, SPEC_KEYS, "spec")
    for key in ("name", "category", "layers"):
        if not spec.get(key):
            raise ValueError(f"spec: missing {key!r}")
    if not all(c.isalnum() or c in "_-" for c in spec["name"]):
        raise ValueError("spec: name may only use letters, digits, _ and -")
    if int(spec.get("variants", 4)) < 1:
        raise ValueError("spec: variants must be at least 1")
    profile = get_profile(spec["category"])
    _reject_unknown(spec.get("vary", {}), VARY, "vary")
    for i, layer in enumerate(spec["layers"]):
        where = f"layer {i + 1}"
        _reject_unknown(layer, LAYER_KEYS, where)
        if layer.get("role") not in ROLES:
            raise ValueError(f"{where}: role must be one of {', '.join(ROLES)}")
        if layer.get("type") not in GENERATORS:
            raise ValueError(f"{where}: type must be one of {', '.join(GENERATORS)}")
        params = layer.get("params", {})
        _reject_unknown(params, _params(GENERATORS[layer["type"]]), f"{where} ({layer['type']})")
        if layer["type"] == "file":
            if params.get("origin") not in ("recorded", "neural"):
                raise ValueError(f'{where}: file layers must declare origin "recorded" or "neural"')
            if params["origin"] == "neural" and layer["role"] == "transient":
                raise ValueError(f"{where}: neural audio cannot be the transient; use click, punch or a recording")
    if profile.max_attack_ms is not None and not any(x["role"] == "transient" for x in spec["layers"]):
        raise ValueError(f"spec: {profile.name} sounds need a transient layer")


def load(path: str | Path) -> dict:
    try:
        spec = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"{path}: {error}") from None
    validate(spec)
    return spec


def _stereo(layer: dict, make) -> np.ndarray:
    left = make(0)
    width = float(np.clip(layer.get("width", 0), 0, 1))
    if width:
        other = make(1)
        n = max(len(left), len(other))
        left, other = np.pad(left, (0, n - len(left))), np.pad(other, (0, n - len(other)))
        right = (1 - width) * left + width * other
        right *= np.sqrt((left**2).sum() / max((right**2).sum(), 1e-20))
    else:
        right = left
    out = np.stack([left, right], axis=1)
    out /= max(np.abs(out).max(), 1e-12)
    angle = (float(np.clip(layer.get("pan", 0), -1, 1)) + 1) * np.pi / 4
    return out * np.array([np.cos(angle), np.sin(angle)]) * np.sqrt(2)


def render_take(spec: dict, take: int, base: Path = Path(".")) -> tuple[np.ndarray, list[np.ndarray]]:
    """Render one take. Returns the raw mix and its time-aligned layers."""
    seed, count = int(spec.get("seed", 1)), int(spec.get("variants", 4))
    vary = VARY | spec.get("vary", {})
    # Pitch is spread evenly across takes, so no two takes land on the same value.
    shuffled = np.random.default_rng(seed).permutation(count)
    rng = np.random.default_rng([seed, take])
    slot = (shuffled[take] + rng.uniform(0.3, 0.7)) / count * 2 - 1
    pitch = 2 ** (vary["pitch_oct"] * slot) if count > 1 else 1.0
    stretch = 1 + rng.uniform(-1, 1) * vary["time"] if count > 1 else 1.0
    placed = []
    for i, layer in enumerate(spec["layers"]):
        params = dict(layer.get("params", {}))
        if layer["type"] == "file":
            params["path"] = str(base / params["path"])

        def make(channel, layer=layer, i=i, params=params):
            source = np.random.default_rng([seed, take, i, channel])
            return GENERATORS[layer["type"]](source, pitch, stretch, **params)

        audio = _stereo(layer, make)
        gain, at = float(layer.get("gain_db", 0)), float(layer.get("at_ms", 0))
        if count > 1:
            gain += rng.uniform(-1, 1) * vary["gain_db"]
            if layer["role"] != "transient":
                at += rng.uniform(0, 1) * vary["offset_ms"]
        placed.append(np.pad(audio * 10 ** (gain / 20), ((int(max(at, 0) * SR / 1000), 0), (0, 0))))
    length = max(map(len, placed))
    layers = [np.pad(p, ((0, length - len(p)), (0, 0))) for p in placed]
    mix = sum(layers)
    scale = 0.8 / max(np.abs(mix).max(), 1e-12)
    return mix * scale, [x * scale for x in layers]


def render(spec: dict, out: str | Path, base: str | Path = ".", layers: bool = False) -> list[Report]:
    """Write every take to `out/<name>/<name>_NN.wav`, repaired and audited."""
    validate(spec)
    profile = get_profile(spec["category"])
    folder = Path(out) / spec["name"]
    rendered = [render_take(spec, take, Path(base)) for take in range(int(spec.get("variants", 4)))]
    finished = match_takes([fix_audio(mix, SR, profile)[0] for mix, _ in rendered], profile)
    for old in folder.glob(f"{spec['name']}_[0-9][0-9].wav"):  # an earlier render may have had more takes
        old.unlink()
    for take, (audio, (_, parts)) in enumerate(zip(finished, rendered)):
        write_wav(folder / f"{spec['name']}_{take + 1:02d}.wav", audio)
        if layers:
            for i, (layer, part) in enumerate(zip(spec["layers"], parts)):
                name = f"{i + 1}_{layer['role']}_{layer['type']}_{take + 1:02d}.wav"
                write_wav(Path(out) / f"{spec['name']}_layers" / name, part)
    return audit(folder, spec["category"], one_off=int(spec.get("variants", 4)) == 1)


# What to put in front of a smeared source, by category.
_GRAFTS = {
    "ui": [("transient", "click", 0, {"freq": 4200, "decay_ms": 14, "tone": 0.6})],
    "rhythm": [
        ("transient", "click", 0, {"freq": 3200, "decay_ms": 16}),
        ("body", "punch", -5, {"freq": 70, "start_hz": 260, "decay_ms": 140}),
    ],
    "slash": [
        ("transient", "click", 0, {"freq": 6000, "decay_ms": 20, "tone": 0.2}),
        ("body", "whoosh", -5, {"duration_ms": 220, "peak_at": 0.25}),
    ],
    "impact": [
        ("transient", "click", 0, {"freq": 2600, "decay_ms": 22, "tone": 0.25}),
        ("body", "punch", -3, {"freq": 52, "decay_ms": 240}),
    ],
    "footstep": [
        ("transient", "click", 0, {"freq": 1500, "decay_ms": 18, "tone": 0.15}),
        ("body", "punch", -7, {"freq": 85, "start_hz": 180, "decay_ms": 80}),
    ],
    "elemental": [("transient", "click", 0, {"freq": 3000, "decay_ms": 25, "tone": 0.2})],
}


def graft_spec(source: str | Path, category: str, variants: int = 4, seed: int = 1, name: str = "") -> dict:
    """Build a spec that keeps a neural clip's texture but replaces its attack with DSP."""
    source, category = Path(source).resolve(), get_profile(category).name
    if category not in _GRAFTS:
        raise ValueError(f"{category} does not need a grafted attack; use `anechoic fix`")
    audio, sr, _ = read_wav(source)
    if not len(audio) or np.abs(audio).max() < 1e-4:
        raise ValueError(f"{source}: no audible signal")
    layers = [
        {"role": role, "type": kind, "gain_db": gain, "params": params}
        for role, kind, gain, params in _GRAFTS[category]
    ]
    layers.append({
        "role": "tail", "type": "file", "gain_db": -7,
        "params": {
            "path": source.as_posix(), "origin": "neural", "fade_in_ms": 15, "high_hz": 13000,
            "start_ms": round(m.onset_index(audio - np.median(audio, axis=0)) / sr * 1000, 2),
        },
    })
    safe = "".join(c if c.isalnum() or c in "_-" else "_" for c in name or source.stem)
    return {"name": safe, "category": category, "seed": seed, "variants": variants, "layers": layers}
