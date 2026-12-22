"""MCP server exposing the same operations as the command line."""

import json
from pathlib import Path

from mcp.server import MCPServer

from . import fixer, linter, spec
from .export import unreal

server = MCPServer("anechoic")


def _summary(reports: list) -> dict:
    return {"passed": all(r.passed for r in reports), "reports": [r.to_dict() for r in reports]}


@server.tool()
def audit_audio(path: str, category: str, bpm: float | None = None, one_off: bool = False) -> dict:
    """Check a sound file, or a folder of round-robin takes, for slop. Read-only.

    category: ui, notify, rhythm, slash, impact, footstep, elemental, ambience or stem.
    """
    return _summary(linter.audit(path, category, bpm, one_off))


@server.tool()
def fix_audio(path: str, category: str, out: str | None = None, one_off: bool = False) -> dict:
    """Repair fixable findings into a separate folder (default: `fixed` beside the source)."""
    repaired, reports = fixer.fix(path, category, out, one_off=one_off)
    return {"repaired": repaired, **_summary(reports)}


@server.tool()
def deslop_audio(path: str, category: str, out: str, variants: int = 4, seed: int = 1) -> dict:
    """Replace an AI clip's smeared attack with a DSP transient and render round-robin takes.

    Returns the editable spec along with the audit.
    """
    built = spec.graft_spec(path, category, variants, seed)
    return {"spec": built, **_summary(spec.render(built, out))}


@server.tool()
def render_sound(spec_json: str, out: str, base: str = ".") -> dict:
    """Render a sound spec given as JSON text. Call list_sound_sources for layer types first."""
    return _summary(spec.render(json.loads(spec_json), Path(out), base))


@server.tool()
def list_sound_sources() -> dict:
    """Layer types and their parameters, for writing specs."""
    return spec.catalog()


@server.tool()
def list_rules() -> list[dict]:
    """Every rule the audit applies, and why."""
    return [vars(r) for r in linter.RULES.values()]


@server.tool()
def export_unreal(folder: str, target: str = "/Game/Audio/SFX", cooldown_ms: float = 60) -> str:
    """Write a Python script for Unreal Editor that imports the takes and builds a MetaSound."""
    return str(unreal.export(folder, target, cooldown_ms))


def main() -> None:
    server.run()


if __name__ == "__main__":
    main()
