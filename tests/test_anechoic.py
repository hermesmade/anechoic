import ast
import asyncio
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from anechoic import SR, fixer, linter, loops, spec
from anechoic import measure as m
from anechoic.cli import main
from anechoic.export import reaper, unreal
from anechoic.profiles import PROFILES, get_profile

EXAMPLES = sorted((Path(__file__).parent.parent / "examples").glob("*.json"))
IMPACT = get_profile("impact")


@pytest.fixture(scope="module")
def clean():
    """A take that passes every rule; each test below breaks one thing."""
    example = spec.load(Path(__file__).parent.parent / "examples" / "heavy_impact.json")
    audio, _ = fixer.fix_audio(spec.render_take(example, 0)[0], SR, IMPACT)
    assert linter.lint(audio, SR, IMPACT).findings == []
    return audio


def noise(seconds, seed=0, channels=2):
    return np.random.default_rng(seed).standard_normal((int(seconds * SR), channels)) * 0.1


def fake_ai_clip():
    """What a diffusion render tends to look like: late, blurred attack, hiss, offset, 44.1 kHz."""
    sr = 44100
    t = np.arange(int(0.9 * sr)) / sr
    env = np.minimum(t / 0.035, 1) * np.exp(-5 * t)
    rng = np.random.default_rng(4)
    body = np.sin(2 * np.pi * 90 * t) * env + (0.4 * env + 0.12) * rng.standard_normal(len(t))
    return np.concatenate([np.zeros(int(0.03 * sr)), body * 0.4]) + 0.01, sr


# --- measurements -----------------------------------------------------------------------------


def test_loudness_matches_bs1770_reference():
    # EBU Tech 3341: a 1 kHz stereo sine at -23 dBFS reads -23 LUFS.
    t = np.arange(SR * 20) / SR
    sine = np.repeat((10 ** (-23 / 20) * np.sin(2 * np.pi * 1000 * t))[:, None], 2, axis=1)
    assert m.loudness(sine, SR, integrated=True) == pytest.approx(-23, abs=0.1)
    gated = np.vstack([sine, np.zeros_like(sine)])
    assert m.loudness(gated, SR, integrated=True) == pytest.approx(-23, abs=0.15)


def test_true_peak_sees_between_samples():
    t = np.arange(SR) / SR
    sine = np.sin(2 * np.pi * SR / 4 * t + np.pi / 4)[:, None]
    assert m.db(np.abs(sine).max()) == pytest.approx(-3.01, abs=0.01)
    assert m.true_peak_db(sine) == pytest.approx(0, abs=0.3)


# --- each rule fires on its own defect ----------------------------------------------------------


def test_format_rules(clean):
    assert {"F01", "F02"} <= linter.lint(clean, 44100, IMPACT, subtype="PCM_16").rules


@pytest.mark.parametrize(
    "rule, category, damage",
    [
        ("E01", "impact", lambda a: a + 0.01),
        ("E02", "impact", lambda a: np.vstack([np.zeros((960, 2)), a])),
        ("E03", "impact", lambda a: np.vstack([np.full((1, 2), 0.05), a])),
        ("E04", "impact", lambda a: a[:4000]),
        ("E05", "impact", lambda a: np.vstack([a, np.zeros((SR, 2))])),
        ("L01", "impact", lambda a: a * 0.3),
        ("L02", "impact", lambda a: a * 1.5),
        ("L03", "impact", lambda a: np.clip(a * 4, -0.8, 0.8)),
        ("L04", "impact", lambda a: a * 0),
        ("L04", "impact", lambda a: a * np.nan),
        ("S01", "impact", lambda a: a * np.minimum(np.arange(len(a)) / 1500, 1)[:, None] ** 2),
        ("S02", "impact", lambda a: a + 0.05 * np.diff(noise(1, 1)[: len(a) + 1], axis=0)),
        ("S04", "impact", lambda a: a * [1, -1]),
        ("S05", "impact", lambda a: np.sign(a) * 0.3),
        ("M02", "stem", lambda a: np.linspace(-0.3, 0.3, SR)[:, None] * np.ones(2)),
    ],
)
def test_rule_fires(clean, rule, category, damage):
    assert rule in linter.lint(damage(clean), SR, get_profile(category)).rules


def test_bandwidth_wall():
    spectrum = np.fft.rfft(noise(1, channels=1)[:, 0])
    spectrum[np.fft.rfftfreq(SR, 1 / SR) > 16000] = 0
    walled = np.fft.irfft(spectrum)[:, None]
    assert "S03" in linter.lint(walled, SR, get_profile("ambience")).rules
    assert "S03" not in linter.lint(noise(1), SR, get_profile("ambience")).rules


def test_off_grid_loop():
    exact = loops.beat_samples(128, 16)
    stem = get_profile("stem")
    assert "M01" not in linter.lint(noise(10)[:exact], SR, stem, bpm=128).rules
    assert "M01" in linter.lint(noise(10)[: exact + 300], SR, stem, bpm=128).rules


def test_set_rules(clean):
    assert linter.lint_set([clean], SR, IMPACT, "x").rules == {"V01"}
    copies = linter.lint_set([clean, clean * 0.9, clean, clean], SR, IMPACT, "x")
    assert copies.rules == {"V02"}
    assert "V03" in linter.lint_set([clean, clean * 0.5] * 2, SR, IMPACT, "x").rules
    bright = np.diff(noise(0.5, 3), axis=0)
    assert "V04" in linter.lint_set([clean, bright] * 2, SR, IMPACT, "x").rules


# --- repairs ------------------------------------------------------------------------------------


def test_fix_leaves_clean_audio_alone(clean):
    fixed, rules = fixer.fix_audio(clean, SR, IMPACT)
    assert rules == [] and np.array_equal(fixed, clean)


def test_fix_repairs_everything_marked_fixable():
    audio, sr = fake_ai_clip()
    before = linter.lint(audio, sr, IMPACT, subtype="FLOAT")
    assert {"F01", "F02", "E01", "E02", "S01", "S02"} <= before.rules
    fixed, _ = fixer.fix_audio(audio, sr, IMPACT, "FLOAT")
    after = linter.lint(fixed, SR, IMPACT)
    assert not [f for f in after.findings if f.fixable]
    assert "S01" in after.rules  # honest: a blurred attack cannot be repaired, only replaced


def test_fix_folder_keeps_sources_and_can_run_twice(tmp_path):
    audio, sr = fake_ai_clip()
    source = tmp_path / "hit.wav"
    sf.write(source, audio, sr)
    original = source.read_bytes()
    for _ in range(2):
        repaired, _ = fixer.fix(tmp_path, "impact", one_off=True)
        assert list(repaired) == [str(tmp_path / "fixed" / "hit.wav")]
    assert source.read_bytes() == original


def test_loop_seam_repair_keeps_length():
    stem = get_profile("stem")
    audio = np.linspace(-0.3, 0.3, SR)[:, None] + 0.1 * np.sin(np.arange(SR) / 20)[:, None]
    fixed, _ = fixer.fix_audio(audio, SR, stem)
    assert len(fixed) == SR
    assert "M02" not in linter.lint(fixed, SR, stem).rules


def test_cut_loop_wraps_into_what_followed():
    t = np.arange(SR * 3) / SR
    source = np.sin(2 * np.pi * 101.3 * t)[:, None]
    loop = loops.cut_loop(source, SR, bpm=120, beats=4)
    assert len(loop) == 2 * SR
    assert m.seam_jump(loop) < 2
    with pytest.raises(ValueError, match="beats"):
        loops.cut_loop(source, SR, bpm=120, beats=8)


# --- specs --------------------------------------------------------------------------------------


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.stem)
def test_examples_pass_their_own_audit(path, tmp_path):
    reports = spec.render(spec.load(path), tmp_path)
    assert [f.message for r in reports for f in r.findings] == []
    assert len(reports) == 5


def test_render_is_repeatable_and_seeded():
    example = spec.load(EXAMPLES[0])
    first = spec.render_take(example, 1)[0]
    assert np.array_equal(first, spec.render_take(example, 1)[0])
    assert m.similarity(first, spec.render_take(example | {"seed": 99}, 1)[0]) < 0.98


@pytest.mark.parametrize(
    "change, message",
    [
        ({"category": "boom"}, "unknown category"),
        ({"name": "../escape"}, "name may only"),
        ({"colour": 1}, "unknown colour"),
        ({"layers": [{"role": "body", "type": "punch"}]}, "need a transient"),
        ({"layers": [{"role": "transient", "type": "click", "params": {"fre": 1}}]}, "unknown fre"),
        ({"layers": [{"role": "transient", "type": "file", "params": {"origin": "neural"}}]}, "cannot be the transient"),
        ({"layers": [{"role": "tail", "type": "file", "params": {"path": "a.wav"}}]}, "must declare origin"),
    ],
)
def test_bad_specs_are_explained(change, message):
    good = {"name": "x", "category": "impact", "layers": [{"role": "transient", "type": "click"}]}
    spec.validate(good)
    with pytest.raises(ValueError, match=message):
        spec.validate(good | change)


@pytest.mark.parametrize("category", [n for n in PROFILES if n in spec._GRAFTS])
def test_deslop_turns_a_blurred_clip_into_passing_takes(category, tmp_path):
    audio, sr = fake_ai_clip()
    sf.write(tmp_path / "ai clip.wav", audio, sr)
    built = spec.graft_spec(tmp_path / "ai clip.wav", category)
    reports = spec.render(built, tmp_path / "out")
    assert [f.message for r in reports for f in r.findings if f.severity == "error"] == []


# --- front ends ---------------------------------------------------------------------------------


def test_cli_exit_codes_and_json(tmp_path, capsys):
    assert main(["render", str(EXAMPLES[0]), "-o", str(tmp_path), "--layers"]) == 0
    name = EXAMPLES[0].stem
    category = json.loads(EXAMPLES[0].read_text())["category"]
    capsys.readouterr()
    assert main(["audit", str(tmp_path / name), "-c", category, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["passed"] is True
    audio, sr = fake_ai_clip()
    sf.write(tmp_path / "bad.wav", audio, sr)
    assert main(["audit", str(tmp_path / "bad.wav"), "-c", "impact"]) == 1
    assert main(["audit", str(tmp_path / "missing.wav"), "-c", "impact"]) == 2


def test_exports(tmp_path):
    example = spec.load(EXAMPLES[0])
    spec.render(example, tmp_path, layers=True)
    script = unreal.export(tmp_path / example["name"], "/Game/Audio/Test/")
    tree = ast.parse(script.read_text(encoding="utf-8"))
    config = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign))
    assert config["target"] == "/Game/Audio/Test" and len(config["waves"]) == 4 and config["stereo"]
    project = reaper.export(tmp_path / f"{example['name']}_layers").read_text(encoding="utf-8")
    assert project.count("<TRACK") == len(example["layers"])
    assert project.count("<ITEM") == 4 * len(example["layers"])
    assert sum(line.strip().startswith("<") for line in project.splitlines()) == sum(
        line.strip() == ">" for line in project.splitlines()
    )


def test_mcp_server_lists_and_runs_tools():
    pytest.importorskip("mcp")
    from anechoic.mcp_server import server

    names = {t.name for t in asyncio.run(server.list_tools())}
    assert {"audit_audio", "fix_audio", "deslop_audio", "render_sound", "export_unreal"} <= names
