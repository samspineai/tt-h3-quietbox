# Changelog

## Unreleased

- README: say what the 41 second headline covers and give the one-request figure; speech-to-text sentence now gives
  the score, the tool and how many clips; one-scene rows marked. No measured number changed.
- `kit/qb_h3_bench.py`: the `placement` string and the `cold` flag in new result files come from the real settings.
  Older result files keep the stale values (see `results/README.md`).

## 0.1.1

- Checks that run without Tenstorrent hardware (`python -m pytest tests -q`) and a CI workflow that runs them.
- `AGENTS.md`: what to run first, what needs hardware, and the rules for chip runs.
- Contributing and security notes.
- No change to the code that runs on the chips or to any measured number.

## 0.1.0

- First public release.
