# anechoic

A slop detector for game audio, and a way to make sounds that pass it. Built for coding agents, usable by hand.

[Impeccable](https://github.com/pbakaus/impeccable) showed that you can catch AI-looking interfaces with plain
deterministic rules. anechoic tries the same idea on sound effects. It measures the things that make generated
audio sound generated, such as blurred attacks, hiss in the tail, late onsets and one file repeated forever. It
repairs what can be repaired and re-synthesises what can't.

It runs on a CPU with NumPy and SciPy. There are no models, accounts or network calls.

![Waveform and spectrogram of a simulated AI impact before and after anechoic deslop](docs/deslop.png)

```console
$ anechoic audit explosion.wav -c impact
FAIL  explosion.wav
      F01 sample-rate       error  44100 Hz, expected 48000 Hz  [fixable]
      E02 leading-silence   error  30.0 ms before the onset, limit 2.0 ms  [fixable]
      S01 smeared-attack    error  attack takes 24.0 ms, limit 8 ms; graft a transient with `anechoic deslop`
      S02 hf-hiss           error  35% of tail energy is above 14 kHz, limit 18%  [fixable]
```

## Install

```sh
uv tool install "git+https://github.com/hermesmade/anechoic"
```

`pip install "git+https://github.com/hermesmade/anechoic"` works too. Needs Python 3.10 or newer.

**Claude Code** (adds the skill):

```
/plugin marketplace add hermesmade/anechoic
/plugin install anechoic@anechoic
```

**Codex, Cursor and others:** point your agent at [skills/anechoic/SKILL.md](skills/anechoic/SKILL.md).

**MCP** (optional, same features as the command line):

```json
{
  "mcpServers": {
    "anechoic": {
      "command": "uvx",
      "args": ["--from", "anechoic[mcp] @ git+https://github.com/hermesmade/anechoic", "anechoic-mcp"]
    }
  }
}
```

## Use

```sh
anechoic audit sounds/slash -c slash        # check a file or a folder of takes; exit code 1 on failure
anechoic fix sounds/slash -c slash          # repair into sounds/slash/fixed, sources untouched
anechoic deslop ai_boom.wav -c impact       # put a clean attack on an AI clip and render 4 takes
anechoic render examples/sword_slash.json   # build a sound from a spec
anechoic loop drums.wav --bpm 128 --beats 16 -o drums_loop.wav
anechoic rules                              # every rule, and why it exists
```

`audit` returns an exit code and supports `--json`, so it can gate a commit or a CI job.

### Sound as code

A sound is a small JSON file: a transient, a body and a tail, each made by a synth or loaded from a recording.
The same seed gives the same sound, and every render produces round-robin takes that differ in pitch, timing,
balance and noise.

```json
{
  "name": "beat_hit", "category": "rhythm", "seed": 5, "variants": 4,
  "layers": [
    {"role": "transient", "type": "click", "params": {"freq": 3400, "decay_ms": 14}},
    {"role": "body", "type": "punch", "gain_db": -4, "params": {"freq": 72, "decay_ms": 150}}
  ]
}
```

`anechoic sounds` lists the sources: `click`, `punch`, `modal` (metal, glass, crystal, wood, stone), `whoosh`,
`noise`, `grains`, `chime` and `file`. Neural clips are welcome as tails and beds. A spec that uses one as the
attack is rejected. [examples/](examples) has six specs to start from.

### Engines

- **Unreal:** `anechoic export-unreal build/sword_slash --target Game/Audio/SFX` writes a Python script to run in
  the editor. It imports the takes and builds a MetaSound with random take, random pitch, a cooldown and a voice cap.
- **REAPER:** `anechoic render SPEC --layers`, then `anechoic export-reaper build/NAME_layers` for a project with
  one track per layer.
- **Everything else:** the output is ordinary 48 kHz, 24-bit WAV.

## What it checks

| Group | Rules |
| --- | --- |
| Format | sample rate, bit depth |
| Edges | DC offset, leading silence, edge clicks, chopped tails, trailing silence |
| Level | loudness (BS.1770), true peak, clipping, silence |
| Slop | smeared attack, high-frequency hiss, bandwidth wall, phase-cancelling stereo, flat dynamics |
| Loops | off-grid length, seam jumps |
| Takes | too few, duplicates, uneven loudness, mismatched brightness |

Limits depend on the category: `ui`, `notify`, `rhythm`, `slash`, `impact`, `footstep`, `elemental`, `ambience`
or `stem`. They live in [profiles.py](src/anechoic/profiles.py).

One-shots are measured by their loudest 400 ms, since integrated loudness is undefined for shorter sounds. A
sound that is too quiet passes if it is already at its peak ceiling, so a tiny click is never crushed to hit a number.

## Limits

- Passing means nothing measurable is wrong. It doesn't mean the sound is good. Listen to it.
- The rules find defects, not authorship. A recording by a person can fail and a clean AI clip can pass.
- The limits were set using synthetic defects and ordinary system sounds, not a labelled set of AI clips. If one
  is wrong for real material, please open an issue with the file.
- The Unreal script follows the documented UE 5.7 Python API and has been tested against a stub, not in a
  running editor. The REAPER export has not been opened in REAPER yet. Reports are welcome.
- Tests run on Linux and Windows. macOS should work but is untested so far.
- anechoic does not generate neural audio. Bring your own clips.

## Contributing

See [AGENTS.md](AGENTS.md) for the layout and how to add a rule or a sound source.

## License

MIT. Sounds you render are yours.
