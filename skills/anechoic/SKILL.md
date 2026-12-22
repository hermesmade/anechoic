---
name: anechoic
description: Design, audit and repair game audio so it does not sound AI-generated. Use when creating, editing, reviewing or importing sound effects, UI sounds, footsteps, impacts, rhythm feedback, ambience or music stems for a game, or when AI-generated audio sounds soft, hissy, repetitive or late.
---

# anechoic

AI sound effects give themselves away in a few measurable ways: a blurred attack, hiss in the tail, dead air
before the hit, and one static file played over and over. Fix those before arguing about taste.

You cannot hear the result. The audit can prove a file is broken; it cannot prove it sounds good. After
rendering, tell the user which files to listen to and ask what to change.

## Setup

Check `anechoic --version`. If it is missing:
`uv tool install "git+https://github.com/hermesmade/anechoic"` (or `pip install` the same URL).

## Rules

1. No raw neural clip as the attack of a hit, slash, footstep, click or beat. Use DSP or a recording for the
   transient; neural audio may supply the tail or bed.
2. Any cue the player hears repeatedly gets at least 4 takes. The engine varies them further.
3. No sound enters the project's content folder until `anechoic audit` exits 0 for its category.
4. Report warnings and unfixable findings to the user. Do not switch category or add `--one-off` to make a
   failure go away.

## Pick the path

| You have | Do |
| --- | --- |
| Nothing yet | Write a spec, then `anechoic render spec.json -o build` |
| An AI clip for a hit or click | `anechoic deslop clip.wav -c impact -o build`, then edit the spec it writes |
| Finished files to check | `anechoic audit folder -c slash` |
| Findings marked fixable | `anechoic fix folder -c slash` (writes to `fixed/`, sources untouched) |
| A music stem to loop | `anechoic loop stem.wav --bpm 128 --beats 16 -o loop.wav` |

Categories: `ui` (clicks, hovers), `notify` (notifications, stingers), `rhythm`, `slash`, `impact`,
`footstep`, `elemental`, `ambience`, `stem`. Add `--json` for machine-readable output.
`anechoic rules` explains every rule.

## Specs

```json
{
  "name": "shield_block", "category": "impact", "seed": 1, "variants": 4,
  "layers": [
    {"role": "transient", "type": "click", "params": {"freq": 3200, "decay_ms": 18}},
    {"role": "body", "type": "punch", "gain_db": -4, "params": {"freq": 70, "decay_ms": 180}},
    {"role": "tail", "type": "modal", "gain_db": -9, "at_ms": 4, "params": {"material": "metal", "freq": 620}}
  ]
}
```

- `role`: `transient`, `body` or `tail`. `type`: run `anechoic sounds` for every type and its parameters.
- Layers also take `at_ms`, `gain_db`, `pan` (-1 to 1) and `width` (0 to 1).
- `vary` sets the drift between takes: `pitch_oct`, `time`, `gain_db`, `offset_ms`.
- Use a recording or neural texture with type `file` and params `path` (relative to the spec) and
  `origin` (`recorded` or `neural`).

Start from the physical event: what hits what, how hard, how big, and what keeps moving afterwards. Contact is
the transient, mass is the body, debris and ringing are the tail. Bigger means lower and longer.

Turning feedback into edits:

| They say | Change |
| --- | --- |
| Too thin | Add or raise `punch`; lower its `freq` |
| Too harsh | Lower the click's `freq` and gain, or modal `hardness` |
| Too long, muddy | Shorten tail `decay_ms`; lower the tail's `gain_db` |
| Feels synthetic | Add quiet `grains` or a recorded layer; raise `vary`; lower `tone` |
| Lacks impact | Shorten the click; delay the tail by 5-15 ms |

Keep specs in version control next to the game. The WAVs are build output.

## Into the engine

- Unreal: `anechoic export-unreal build/shield_block --target Game/Audio/SFX/Combat` writes a Python script.
  The user runs it in the editor with Tools > Execute Python Script. It imports the takes and builds a
  MetaSound with random take, random pitch, a cooldown and a voice cap.
- Unity, Godot, Wwise, FMOD: import the takes into a random container with no immediate repeats, plus
  about ±0.5 semitone of pitch and a retrigger cooldown.
- REAPER: `anechoic render spec.json --layers`, then `anechoic export-reaper build/shield_block_layers`.
