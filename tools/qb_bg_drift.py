"""Background drift score for a talking-teddy clip (12-18): how much the room changes over 30 s.

Takes 1 frame per second, keeps the left and right quarters of the frame (the room; the teddy sits in the middle),
shrinks them to 32x48 gray, and compares each second against second 1. Score = mean absolute difference (0-255) over
seconds 10-30; lower = steadier room. Prints the per-second curve too."""
import subprocess
import sys

import numpy as np


def frames(path, w=160, h=96):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vf", f"fps=1,scale={w}:{h},format=gray", "-f", "rawvideo", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w).astype(np.float32)


def sides(f):
    w = f.shape[-1]
    return np.concatenate([f[..., : w // 4], f[..., -w // 4:]], axis=-1)


def score(path):
    s = sides(frames(path))
    ref = s[1]
    d = np.abs(s - ref).mean(axis=(1, 2))
    return float(d[10:30].mean()), [round(float(x), 1) for x in d]


if __name__ == "__main__":
    for p in sys.argv[1:]:
        m, curve = score(p)
        print(f"{m:6.1f}  {p}\n        {curve}")
