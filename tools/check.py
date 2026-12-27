#!/usr/bin/env python3
"""12-21: pull a chained scene run from the TT box and check it.
usage: check.py <run on the box, e.g. sc_pir_t8d> <prefix pir|chef> [N=6]
  pulls results.json + the clips into out/<run>/<prefix>N.mp4
  words    speech-to-text on each clip against the script lines for that clip (share of script words heard, in order)
  joins    last frame of clip n next to the first frame of clip n+1, with their mean difference (0-255)
  colour   mean brightness / saturation of each clip's first and last frame (drift down the chain shows here)
  writes out/<run>/joins.jpg, out/<run>/contact.jpg (a frame every 5 s), out/<run>/check.json"""
import difflib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

os.environ.setdefault("HF_HUB_OFFLINE", "1")
HERE = Path(__file__).parent
BOX = __import__("os").environ.get("QB_BOX_RUNS", "user@quietbox:h3kit/runs")
run, prefix = sys.argv[1], sys.argv[2]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 6
D = HERE / "out" / run
D.mkdir(parents=True, exist_ok=True)
subprocess.run(["scp", "-q", f"{BOX}/{run}/results.json", str(D / "results.json")], check=True)
res = json.loads((D / "results.json").read_text())
rows = {r["case"]: r for r in res["rows"]}
print("rows", len(rows), "errors", [(e["case"], e["error"][:160]) for e in res.get("errors", [])])
ids = [f"{prefix}{i}" for i in range(1, N + 1) if f"{prefix}{i}" in rows]
for i in ids:
    if not (D / f"{i}.mp4").exists():
        subprocess.run(["scp", "-q", f"{BOX}/{run}/{i}-0.mp4", str(D / f"{i}.mp4")], check=True)


def frame(mp4, which):
    out = D / f"_{Path(mp4).stem}_{which}.png"
    if which == "first":
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(mp4), "-frames:v", "1", str(out)], check=True)
    else:
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-sseof", "-0.3", "-i", str(mp4), "-update", "1", str(out)], check=True)
    return Image.open(out).convert("RGB")


def stats(im):
    hsv = np.asarray(im.convert("HSV"), np.float32)
    return round(float(hsv[..., 2].mean()), 1), round(float(hsv[..., 1].mean()), 1)


def words(wav):
    import mlx_whisper

    out = mlx_whisper.transcribe(str(wav), path_or_hf_repo="mlx-community/whisper-large-v3-turbo", language="en", condition_on_previous_text=False)
    return re.findall(r"[a-z']+", out["text"].lower()), out["text"].strip()


report, pairs, firsts, lasts = [], [], {}, {}
for i in ids:
    mp4 = D / f"{i}.mp4"
    firsts[i], lasts[i] = frame(mp4, "first"), frame(mp4, "last")
    wav = D / f"{i}.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(mp4), "-ac", "1", "-ar", "16000", str(wav)], check=True)
    script = " ".join(l["text"] for l in json.loads((HERE / f"{i}_timeline.json").read_text())["lines"])
    sw = re.findall(r"[a-z']+", script.lower())
    hw, text = words(wav)
    kept = sum(b.size for b in difflib.SequenceMatcher(None, sw, hw, autojunk=False).get_matching_blocks()) / max(1, len(sw))
    r = rows[i]
    report.append({"id": i, "seconds": round(r["request_seconds"], 1), "bed_seconds": round(r.get("bed", {}).get("seconds", 0), 1), "forwards": r["forwards"],
                   "start_picture": r.get("image"), "words": round(kept, 3), "first": stats(firsts[i]), "last": stats(lasts[i]), "heard": text})
    print(f"{i}: {r['request_seconds']:.1f} s (bed {r.get('bed', {}).get('seconds', 0):.1f}), words {kept:.0%}, first frame bright/sat {stats(firsts[i])}, last {stats(lasts[i])}")
for a, b in zip(ids, ids[1:]):
    x, y = np.asarray(lasts[a], np.float32), np.asarray(firsts[b], np.float32)
    diff = float(np.abs(x - y).mean())
    pairs.append({"join": f"{a}>{b}", "mean_abs_diff": round(diff, 1)})
    print(f"join {a} > {b}: mean difference {diff:.1f} of 255")
if len(ids) > 1:
    w, h = lasts[ids[0]].size
    sheet = Image.new("RGB", (w * 2, h * (len(ids) - 1)))
    for k, (a, b) in enumerate(zip(ids, ids[1:])):
        sheet.paste(lasts[a], (0, k * h))
        sheet.paste(firsts[b], (w, k * h))
    sheet.save(D / "joins.jpg", quality=88)
# contact sheet: a frame every 5 s, one row per clip
tiles = []
for i in ids:
    row = D / f"_{i}_row.png"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(D / f"{i}.mp4"), "-vf", "fps=1/5,scale=320:192,tile=7x1", "-frames:v", "1", "-update", "1", str(row)], check=True)
    tiles.append(Image.open(row).convert("RGB"))
if tiles:
    sheet = Image.new("RGB", (tiles[0].width, sum(t.height for t in tiles)))
    y = 0
    for t in tiles:
        sheet.paste(t, (0, y)); y += t.height
    sheet.save(D / "contact.jpg", quality=85)
(D / "check.json").write_text(json.dumps({"run": run, "clips": report, "joins": pairs}, indent=1))
print("total chip seconds", round(sum(c["seconds"] for c in report), 1), "mean words", round(sum(c["words"] for c in report) / max(1, len(report)), 3))
