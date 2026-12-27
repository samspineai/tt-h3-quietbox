"""12-20 sound check for the soft voice lock.

  python3 snd_eval.py <scene> <reference run (hard lock)> <run> [<run> ...]

Per run, against the hard-locked reference clip of the same scene:
  words   share of the reference's words (speech-to-text on both) that the run still says, in order
  env     loudness-over-time match with the reference voice (1.0 = same timing)
  gaps    loudness in the reference's silent gaps, in dB under the run's own speech level (hard lock = silence)
  hits    short loud events inside those gaps (a rough count of foley-like sounds)
Also writes <scene>_snd_<run>.png spectrograms and one stacked sheet to look at.
"""
import difflib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.io import wavfile

os.environ.setdefault("HF_HUB_OFFLINE", "1")
HERE = Path(__file__).parent
BOX = __import__("os").environ.get("QB_BOX_RUNS", "user@quietbox:h3kit/runs")
SR = 16000
FR = 320  # 20 ms


def clip(run, scene):
    d = HERE / run
    d.mkdir(exist_ok=True)
    mp4 = d / f"fx-{scene}.mp4"
    if not mp4.exists():
        subprocess.run(["scp", "-q", f"{BOX}/{run}/fx-{scene}-0.mp4", str(mp4)], check=True)
    wav = d / f"fx-{scene}.wav"
    if not wav.exists():
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(mp4), "-ac", "1", "-ar", str(SR), str(wav)], check=True)
    return mp4, wav


def env(wav):
    sr, x = wavfile.read(wav)
    x = x.astype(np.float32) / 32768.0
    n = len(x) // FR * FR
    return np.sqrt((x[:n].reshape(-1, FR) ** 2).mean(1) + 1e-12)


def words(wav):
    import mlx_whisper

    out = mlx_whisper.transcribe(str(wav), path_or_hf_repo="mlx-community/whisper-large-v3-turbo", language="en",
                                 condition_on_previous_text=False)  # else it can loop a made-up line over a silent ending
    return re.findall(r"[a-z']+", out["text"].lower()), out["text"].strip()


def main(scene, ref, runs):
    _, rwav = clip(ref, scene)
    renv = env(rwav)
    rwords, rtext = words(rwav)
    speech = renv > 0.1 * np.percentile(renv, 95)
    gaps = renv < 0.01 * np.percentile(renv, 95)
    print(f"reference {ref}: {len(rwords)} words, silent gaps {gaps.mean() * 100:.0f}% of the clip")
    print(f"{'run':12s} {'words':>6s} {'env':>5s} {'gaps dB':>8s} {'hits':>5s}  heard")
    rows = []
    for run in [ref] + runs:
        _, wav = clip(run, scene)
        e = env(wav)
        m = min(len(e), len(renv))
        w, text = words(wav)
        kept = sum(b.size for b in difflib.SequenceMatcher(None, rwords, w, autojunk=False).get_matching_blocks()) / max(1, len(rwords))
        corr = float(np.corrcoef(e[:m], renv[:m])[0, 1])
        sp = np.sqrt((e[:m][speech[:m]] ** 2).mean())
        g = e[:m][gaps[:m]]
        gdb = 20 * np.log10(np.sqrt((g ** 2).mean()) / sp + 1e-9)
        hits = int(((g[1:] > 4 * np.median(g)) & (g[:-1] <= 4 * np.median(g)) & (g[1:] > 0.05 * sp)).sum())
        rows.append(dict(run=run, scene=scene, words=kept, env=corr, gaps_db=float(gdb), hits=hits, text=text, gap_share=float(gaps.mean())))
        print(f"{run:12s} {kept * 100:5.0f}% {corr:5.2f} {gdb:8.1f} {hits:5d}  {text[:110]}")
        png = HERE / f"{scene}_snd_{run}.png"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(wav), "-lavfi", "showspectrumpic=s=1500x220:legend=0:scale=log:fscale=lin:stop=8000", str(png)], check=True)
    (HERE / f"{scene}_snd_scores.json").write_text(json.dumps(rows, indent=1))
    from PIL import Image, ImageDraw

    ims = [Image.open(HERE / f"{scene}_snd_{r['run']}.png").convert("RGB") for r in rows]
    W, H = ims[0].size
    sheet = Image.new("RGB", (W, (H + 22) * len(ims)), "white")
    d = ImageDraw.Draw(sheet)
    for i, (im, r) in enumerate(zip(ims, rows)):
        d.text((6, i * (H + 22) + 4), f"{r['run']}   words kept {r['words'] * 100:.0f}%   gaps {r['gaps_db']:.0f} dB   (0 to 8 kHz, 30.7 s)", fill="black")
        sheet.paste(im, (0, i * (H + 22) + 22))
    out = HERE / f"{scene}_snd_sheet.jpg"
    sheet.save(out, quality=88)
    print("sheet", out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
