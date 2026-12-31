"""The headline timings in the README must equal the mean over the rows of the result file they name."""

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")
RUNS = ["f6_ctl", "f6_snd", "f6b_s0t10", "c8_s4", "st8"]


@pytest.mark.parametrize("run", RUNS)
def test_seconds_per_clip_is_in_readme(run):
    rows = json.loads((ROOT / "results" / f"{run}.results.json").read_text())["rows"]
    mean = sum(r["request_seconds"] for r in rows) / len(rows)
    assert f"`results/{run}.results.json`" in README
    line = next(l for l in README.splitlines() if f"results/{run}.results.json" in l)
    assert f"{mean:.1f}" in line, f"{run}: mean is {mean:.1f} s, README line says: {line}"


def test_named_result_files_exist():
    import re

    for name in set(re.findall(r"`(results/[\w.]+\.json)`", README)):
        assert (ROOT / name).exists(), name
