#!/usr/bin/env python3
"""12-20: pull runs from the TT box and score them against the default clips (stage2/local).
usage: score_runs.py <run> [<run> ...]   -> prints a table, writes <run>/scores.jsonl"""
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from score30 import scores

BOX = __import__("os").environ.get("QB_BOX_RUNS", "user@quietbox:h3kit/runs")
SCENES = ["teddy", "pirates", "robotchef", "penguin", "spacecat", "rooftop"]
base = {json.loads(l)["scene"]: json.loads(l) for l in (HERE / "local" / "scores.jsonl").read_text().splitlines()}


def pull(run):
    d = HERE / run
    d.mkdir(exist_ok=True)
    subprocess.run(["scp", "-q", f"{BOX}/{run}/results.json", str(d / "results.json")], check=True)
    rows = {r["case"]: r for r in json.loads((d / "results.json").read_text())["rows"]}
    for s in SCENES:
        if f"fx-{s}" in rows and not (d / f"fx-{s}.mp4").exists():
            subprocess.run(["scp", "-q", f"{BOX}/{run}/fx-{s}-0.mp4", str(d / f"fx-{s}.mp4")], check=True)
    return rows


def main(runs):
    print(f"{'scene':10s} {'run':12s} {'s':>5s} {'denoise':>7s} {'drift':>6s} {'motion':>6s} {'sharp':>6s} {'voice':>5s} {'match':>5s}")
    data = {r: pull(r) for r in runs}
    out = {r: [] for r in runs}
    for s in SCENES:
        if not any(f"fx-{s}" in data[r] for r in runs):
            continue
        b = base[s]
        print(f"{s:10s} {'default':12s} {b['seconds']:5.1f} {'':>7s} {b['drift']:6.1f} {b['motion']:6.2f} {b['sharp']:6.0f} {b['voice']:5.2f}")
        for r in runs:
            row = data[r].get(f"fx-{s}")
            if not row:
                continue
            d = scores(str(HERE / r / f"fx-{s}.mp4"), str(HERE / "locks" / f"{s}_lock.wav"), teacher=str(HERE / "local" / f"fx-{s}.mp4"))
            st = row["stages_seconds"]
            rec = dict(scene=s, run=r, seconds=row["request_seconds"], stages=st, **d)
            out[r].append(rec)
            print(f"{s:10s} {r:12s} {row['request_seconds']:5.1f} {st['_denoise']:7.1f} {d['drift']:6.1f} {d['motion']:6.2f} {d['sharp']:6.0f} {d['voice']:5.2f} {d['match_psnr']:5.1f}")
    for r in runs:
        (HERE / r / "scores.jsonl").write_text("".join(json.dumps(x) + "\n" for x in out[r]))
        if out[r]:
            n = len(out[r])
            print(f"MEAN {r:12s} {sum(x['seconds'] for x in out[r]) / n:5.1f} s over {n} scenes; drift {sum(x['drift'] for x in out[r]) / n:.1f}, sharp {sum(x['sharp'] for x in out[r]) / n:.0f}, voice {sum(x['voice'] for x in out[r]) / n:.2f}")


if __name__ == "__main__":
    main(sys.argv[1:])
