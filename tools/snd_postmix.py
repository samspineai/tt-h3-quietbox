"""12-20: add the model's own sound bed under a finished clip.

  python3 snd_postmix.py <main run> <bed run> <out run> [bed dB under speech, default 18]

Per scene: the picture and voice of <main run> stay untouched; the bed (sounds-only pre-pass, group sndbed) is set
<dB> under the clip's own speech loudness and added; the picture stream is copied, not re-encoded.
"""
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
BOX = __import__("os").environ.get("QB_BOX_RUNS", "user@quietbox:h3kit/runs")
SCENES = ["teddy", "pirates", "robotchef", "penguin", "spacecat", "rooftop"]
SR = 32000


def clip(run, scene):
    d = HERE / run
    d.mkdir(exist_ok=True)
    mp4 = d / f"fx-{scene}.mp4"
    if not mp4.exists():
        subprocess.run(["scp", "-q", f"{BOX}/{run}/fx-{scene}-0.mp4", str(mp4)], check=True)
    return mp4


def audio(mp4):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(mp4), "-f", "f32le", "-ac", "2", "-ar", str(SR), "-"], check=True, capture_output=True).stdout
    return np.frombuffer(raw, dtype=np.float32).reshape(-1, 2).copy()


def main(main_run, bed_run, out_run, db=18.0):
    out = HERE / out_run
    out.mkdir(exist_ok=True)
    for s in SCENES:
        m, b = clip(main_run, s), clip(bed_run, s)
        v, bed = audio(m), audio(b)
        n = v.shape[0]
        bed = bed[:n] if bed.shape[0] >= n else np.concatenate([bed, np.zeros((n - bed.shape[0], 2), np.float32)])
        fr = 640
        env = np.sqrt((v[: n // fr * fr].reshape(-1, fr, 2) ** 2).mean((1, 2)))
        speech = np.sqrt((env[env > 0.1 * np.percentile(env, 95)] ** 2).mean())
        gain = speech * 10 ** (-db / 20) / max(float(np.sqrt((bed ** 2).mean())), 1e-9)
        gain = min(gain, 4.0)  # a quiet bed (a still room) is never boosted more than 4x, so it stays quiet
        mix = v + gain * bed
        peak = float(np.abs(mix).max())
        if peak > 0.98:
            mix *= 0.98 / peak
        raw = out / f"fx-{s}.f32"
        raw.write_bytes(mix.astype(np.float32).tobytes())
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(m), "-f", "f32le", "-ar", str(SR), "-ac", "2", "-i", str(raw),
                        "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", str(out / f"fx-{s}.mp4")], check=True)
        raw.unlink()
        print(f"{s:10s} speech rms {speech:.4f}  bed gain {gain:.2f}  peak {peak:.2f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]) if len(sys.argv) > 4 else 18.0)
