"""12-20: check sound beds (sounds-only pre-pass) for the two faults seen: voice-like sounds and drop-outs.

  python3 bed_check.py <bed run> [<bed run> ...]
voice   speech-to-text confidence on the bed alone (avg log prob of its best segment; above about -1.0 = it hears
        something voice-like, below -2 = it is guessing at noise)
quiet   share of the clip where the bed is under 10% of its own typical loudness (a drop-out)
Writes <run>_spec_sheet.jpg (spectrograms, 0 to 8 kHz).
"""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.io import wavfile

os.environ.setdefault("HF_HUB_OFFLINE", "1")
HERE = Path(__file__).parent
BOX = __import__("os").environ.get("QB_BOX_RUNS", "user@quietbox:h3kit/runs")
SCENES = ["teddy", "pirates", "robotchef", "penguin", "spacecat", "rooftop"]


def main(runs):
    import mlx_whisper
    from PIL import Image, ImageDraw

    for run in runs:
        d = HERE / run
        d.mkdir(exist_ok=True)
        ims = []
        for s in SCENES:
            mp4, wav = d / f"fx-{s}.mp4", d / f"fx-{s}.wav"
            if not mp4.exists():
                r = subprocess.run(["scp", "-q", f"{BOX}/{run}/fx-{s}-0.mp4", str(mp4)])
                if r.returncode:
                    continue
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(mp4), "-ac", "1", "-ar", "16000", str(wav)], check=True)
            sr, x = wavfile.read(wav)
            x = x.astype(np.float32) / 32768
            e = np.sqrt((x[: len(x) // 1600 * 1600].reshape(-1, 1600) ** 2).mean(1))  # 100 ms
            quiet = float((e < 0.1 * np.median(e)).mean())
            out = mlx_whisper.transcribe(str(wav), path_or_hf_repo="mlx-community/whisper-large-v3-turbo", language="en")
            lp = max([g["avg_logprob"] for g in out["segments"]] or [-9.0])
            print(f"{run:8s} {s:10s} voice {lp:5.2f}  quiet {quiet * 100:3.0f}%  rms {np.sqrt((x ** 2).mean()):.4f}  heard: {out['text'].strip()[:60]!r}")
            png = d / f"{s}_spec.png"
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(wav), "-lavfi", "showspectrumpic=s=1500x180:legend=0:scale=log:fscale=lin:stop=8000", str(png)], check=True)
            ims.append((s, Image.open(png).convert("RGB"), lp, quiet))
        if not ims:
            continue
        W, H = ims[0][1].size
        sheet = Image.new("RGB", (W, (H + 20) * len(ims)), "white")
        dr = ImageDraw.Draw(sheet)
        for i, (s, im, lp, quiet) in enumerate(ims):
            dr.text((6, i * (H + 20) + 4), f"{run} bed alone: {s}   voice {lp:.2f}   quiet {quiet * 100:.0f}%   (0 to 8 kHz, 30.7 s)", fill="black")
            sheet.paste(im, (0, i * (H + 20) + 20))
            (d / f"{s}_spec.png").unlink()
        sheet.save(HERE / f"{run}_spec_sheet.jpg", quality=88)


if __name__ == "__main__":
    main(sys.argv[1:])
