"""Write a REAPER project with one track per layer and the takes laid out left to right."""

import re
from pathlib import Path

import soundfile as sf


def export(layers: str | Path, out: str | Path | None = None, gap: float = 0.5) -> Path:
    """`layers` is the folder written by `anechoic render --layers`."""
    folder = Path(layers).resolve()
    tracks: dict[str, dict[int, Path]] = {}
    for wav in sorted(folder.glob("*.wav")):
        match = re.fullmatch(r"(\d+_[a-z]+_[a-z]+)_(\d+)", wav.stem)
        if match:
            tracks.setdefault(match[1], {})[int(match[2])] = wav
    if not tracks:
        raise ValueError(f"no layer files in {folder}; run `anechoic render SPEC --layers` first")
    project = Path(out) if out else folder / f"{folder.name.removesuffix('_layers')}.rpp"
    lines = ['<REAPER_PROJECT 0.1 "7.0"', "  SAMPLERATE 48000 1 0"]
    for name, takes in tracks.items():
        lines += ["  <TRACK", f'    NAME "{name}"']
        position = 0.0
        for number, wav in sorted(takes.items()):
            seconds = sf.info(str(wav)).duration
            lines += [
                "    <ITEM", f"      POSITION {position:.6f}", f"      LENGTH {seconds:.6f}",
                f'      NAME "take {number}"', "      <SOURCE WAVE", f'        FILE "{wav.as_posix()}"',
                "      >", "    >",
            ]
            position += seconds + gap
        lines.append("  >")
    lines.append(">")
    project.parent.mkdir(parents=True, exist_ok=True)
    project.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return project
