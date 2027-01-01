# Guide for coding agents (and people in a hurry)

## What this repository is

An add-on kit and a lab notebook for running MiniMax H3 (an open-weight video model with sound) on a four-chip
Tenstorrent QuietBox, on top of the H3 pipeline that ships in tt-metal. Most files here are the record of
experiments. To make a clip you need only `kit/`.

## First command

```bash
pip install pytest && python -m pytest tests -q
```

Expected: every test passes in a few seconds, on any machine, with no Tenstorrent hardware. These tests prove that
every file parses, every link in the docs resolves, the five main README timings equal `results/` and no machine-specific path slipped in. They do **not**
prove the code is right on a chip. Run `tests` exactly as written: a bare `pytest` also collects files that need a
chip.

## What needs what

| Folder | What it is | Needs |
|---|---|---|
| `tests/` | The no-hardware checks | CPU only |
| `kit/` | **The part to use.** `qb_make.sh` makes one clip; `qb_fast30.sh` runs the benchmark scenes | 4 Blackhole chips, tt-metal v0.84.0 with the patch, the H3 weights and an adapter |
| `patches/` | The one patch to apply to tt-metal | |
| `docs/SWITCHES.md` | Every setting the kit reads | |
| `docs/NOTEBOOK.md` | What was tried, what worked, what did not, with numbers | |
| `experiments/` | The dated scripts behind the notebook. A record, not an interface; many assume earlier steps | chips |
| `tools/` | Scoring and helper scripts used by the experiments | mostly CPU |
| `results/` | Raw timings behind the README tables | |

The model and adapter weights are not in this repository. Downloading them is the user's call: ask first.

## Rules

- Start with `kit/qb_make.sh --dry-run ...`. It prints the settings and touches no chip.
- The kit scripts take a shared chip lock and stop if `tt-smi` does not see four healthy chips. They never reset a
  card, and neither should you unasked.
- Run one chip job at a time. A clip run holds all four chips.
- Applying `patches/tt-metal-v0.84.0-h3-4chip.patch` changes the user's tt-metal tree. Ask before applying it.
- Do not run scripts in `experiments/` to "try the project". Use `kit/`.
- A fast clip is not a good clip. Nothing here scores picture quality automatically; a person has to watch the
  result before anyone calls it good.
- The first clip at a new length compiles programs and is much slower than the next one.

## Changing things

- The chip code cannot be tested without a chip. If you change it, rerun `kit/qb_fast30.sh fixed6 <name>` on the QuietBox before quoting any number.
- Numbers in the README are measurements. Do not edit one without a new measurement, and say what it was measured on.
- Keep machine-specific paths, host names and addresses out of every file; `tests/test_repo.py` checks for them.
- Never commit model weights or run outputs.
- Formatting: black, line length 120.
