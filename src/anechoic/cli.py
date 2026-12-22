"""Command line. Exit codes: 0 clean, 1 the audit failed, 2 bad input."""

import argparse
import json
import sys
from pathlib import Path

from . import SR, __version__, fixer, linter, loops, spec
from .export import reaper, unreal
from .profiles import PROFILES


def _print_reports(reports: list, as_json: bool, strict: bool) -> int:
    failed = [r for r in reports if not r.passed or strict and r.findings]
    if as_json:
        print(json.dumps({"passed": not failed, "reports": [r.to_dict() for r in reports]}, indent=2))
        return bool(failed)
    for r in reports:
        print(f"{'FAIL' if r in failed else 'ok  '}  {r.file}")
        for f in r.findings:
            hint = "  [fixable]" if f.fixable else ""
            print(f"      {f.rule} {f.name:<17} {f.severity:<5}  {f.message}{hint}")
    print(f"\n{len(reports) - len(failed)} of {len(reports)} checks passed")
    if any(f.fixable for r in failed for f in r.findings):
        print("Run `anechoic fix` to repair the fixable ones.")
    return bool(failed)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="anechoic", description="Slop detector and sound-as-code renderer.")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name, help, category=False, report=False):
        sub = commands.add_parser(name, help=help, description=help)
        if category:
            sub.add_argument("-c", "--category", required=True, choices=PROFILES)
        if report:
            sub.add_argument("--json", action="store_true", help="machine-readable output")
            sub.add_argument("--strict", action="store_true", help="fail on warnings too")
        return sub

    p = command("audit", "Check a sound, or a folder of takes, for slop", True, True)
    p.add_argument("path")
    p.add_argument("--bpm", type=float, help="check that loops are whole beats long")
    p.add_argument("--one-off", action="store_true", help="allow cues with a single take")

    p = command("fix", "Repair what can be repaired, into a separate folder", True, True)
    p.add_argument("path")
    p.add_argument("-o", "--out", help="output folder (default: 'fixed' beside the source)")
    p.add_argument("--in-place", action="store_true", help="overwrite the source files")
    p.add_argument("--bpm", type=float)
    p.add_argument("--one-off", action="store_true")

    p = command("deslop", "Graft a clean attack onto an AI clip and render takes", True, True)
    p.add_argument("path")
    p.add_argument("-o", "--out", default="build")
    p.add_argument("-n", "--variants", type=int, default=4)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--name", default="")

    p = command("render", "Render a JSON sound spec", report=True)
    p.add_argument("spec")
    p.add_argument("-o", "--out", default="build")
    p.add_argument("-n", "--variants", type=int)
    p.add_argument("--seed", type=int)
    p.add_argument("--layers", action="store_true", help="also write each layer as its own file")

    p = command("loop", "Cut a stem to an exact number of beats that loops cleanly", report=True)
    p.add_argument("path")
    p.add_argument("--bpm", type=float, required=True)
    p.add_argument("--beats", type=float, required=True)
    p.add_argument("--start-ms", type=float, default=0)
    p.add_argument("--pocket", action="store_true", help="dip 300 Hz and 3.2 kHz to leave room for SFX")
    p.add_argument("-c", "--category", choices=[k for k, v in PROFILES.items() if v.loop], default="stem")
    p.add_argument("-o", "--out", required=True, help="output WAV")

    p = command("export-unreal", "Write the script that imports takes into Unreal and builds a MetaSound")
    p.add_argument("path")
    p.add_argument("--target", default="Game/Audio/SFX", help="content path")
    p.add_argument("--cooldown-ms", type=float, default=60)
    p.add_argument("--max-voices", type=int, default=4)
    p.add_argument("--pitch", type=float, default=0.5, help="random pitch range in semitones")
    p.add_argument("-o", "--out")

    p = command("export-reaper", "Write a REAPER project from rendered layers")
    p.add_argument("path")
    p.add_argument("-o", "--out")

    p = command("rules", "List the rules")
    p.add_argument("--json", action="store_true")
    command("sounds", "List layer types and their parameters as JSON")
    return parser


def run(args) -> int:
    if args.command == "audit":
        reports = linter.audit(args.path, args.category, args.bpm, args.one_off)
    elif args.command == "fix":
        repaired, reports = fixer.fix(args.path, args.category, args.out, args.in_place, args.bpm, args.one_off)
        if not args.json:
            for file, rules in repaired.items():
                print(f"wrote {file}  repaired: {', '.join(rules) or 'nothing'}")
            print()
    elif args.command == "deslop":
        built = spec.graft_spec(args.path, args.category, args.variants, args.seed, args.name)
        path = Path(args.out) / f"{built['name']}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(built, indent=2) + "\n", encoding="utf-8")
        reports = spec.render(built, args.out)
        if not args.json:
            print(f"wrote {path}  (edit it and run `anechoic render` to change the sound)\n")
    elif args.command == "render":
        loaded = spec.load(args.spec)
        loaded |= {k: v for k in ("variants", "seed") if (v := getattr(args, k)) is not None}
        reports = spec.render(loaded, args.out, Path(args.spec).parent, args.layers)
    elif args.command == "loop":
        audio, sr, _ = linter.read_wav(Path(args.path))
        cut = loops.cut_loop(audio, sr, args.bpm, args.beats, args.start_ms, pocket=args.pocket)
        cut, _ = fixer.fix_audio(cut, SR, linter.get_profile(args.category))
        fixer.write_wav(Path(args.out), cut)
        reports = linter.audit(args.out, args.category, args.bpm)
    elif args.command == "export-unreal":
        print(unreal.export(args.path, args.target, args.cooldown_ms, args.max_voices, args.pitch, args.out))
        return 0
    elif args.command == "export-reaper":
        print(reaper.export(args.path, args.out))
        return 0
    elif args.command == "rules":
        if args.json:
            print(json.dumps([vars(r) for r in linter.RULES.values()], indent=2))
        else:
            for r in linter.RULES.values():
                print(f"{r.id}  {r.name:<18}{r.severity:<6} {'fixable' if r.fixable else '       '}  {r.why}")
        return 0
    else:
        print(json.dumps(spec.catalog(), indent=2))
        return 0
    return _print_reports(reports, args.json, args.strict)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    try:
        return int(run(_parser().parse_args(argv)))
    except (ValueError, TypeError, OSError, RuntimeError) as error:
        print(f"anechoic: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
