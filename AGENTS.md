# anechoic

- **Using it on a game's audio:** follow `skills/anechoic/SKILL.md`.
- **Working on this repo:** `pip install -e ".[dev,mcp]"`, then `ruff check .` and `pytest -q`.

Layout, all under `src/anechoic/`: `measure.py` (measurements), `linter.py` (rules), `fixer.py` (repairs),
`synth.py` (sound sources), `spec.py` (specs, takes, deslop), `profiles.py` (category targets),
`loops.py`, `export/`, `cli.py`, `mcp_server.py`.

- A new rule needs an entry in `RULES`, a check in `lint` or `lint_set`, and a test that breaks a clean sound.
- A new sound source is one function in `synth.py`, added to `GENERATORS`. Use only the `rng` it is given, so
  renders stay repeatable.
- Mark a rule fixable only if `fix` can make it pass. A repair must leave clean audio untouched.
