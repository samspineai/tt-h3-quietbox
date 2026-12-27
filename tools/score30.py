"""Fixed-scene scores (12-19) for one 30 s clip, always computed the same way.

  drift   room change: left/right quarters, each second vs second 1, mean over s10-30 (qb_bg_drift.py; lower = steadier)
  motion  mean absolute change between frames 1/8 s apart, 160x96 gray, 0-255 (catches frozen or jittery video)
  sharp   mean Laplacian variance of 640x384 gray frames, 1 per second (catches blur)
  voice   correlation of the clip's sound envelope (10 ms) with our locked voice track (did the dialogue survive)
  match   (optional) PSNR vs a reference clip of the same scene and seed, 160x96 gray, 4 frames per second

usage: score30.py <clip.mp4> [--lock voice.wav] [--teacher teacher.mp4]   -> one JSON line
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from qb_bg_drift import score as drift_score  # noqa: E402


def gray(path, fps, w, h):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vf", f"fps={fps},scale={w}:{h},format=gray", "-f", "rawvideo", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w).astype(np.float32)


def sound(path, sr=32000):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32)


def envelope(a, hop=320):
    return np.abs(a[: len(a) // hop * hop]).reshape(-1, hop).mean(1)


def scores(clip, lock=None, teacher=None):
    out = {"clip": Path(clip).name, "drift": round(drift_score(str(clip))[0], 2)}
    f8 = gray(clip, 8, 160, 96)
    out["motion"] = round(float(np.abs(np.diff(f8, axis=0)).mean()), 2)
    f1 = gray(clip, 1, 640, 384)
    out["sharp"] = round(float(np.mean([cv2.Laplacian(f, cv2.CV_32F).var() for f in f1])), 1)
    if lock:
        a, b = envelope(sound(clip)), envelope(sound(lock))
        n = min(len(a), len(b))
        out["voice"] = round(float(np.corrcoef(a[:n], b[:n])[0, 1]), 3)
    if teacher:
        s, t = gray(clip, 4, 160, 96), gray(teacher, 4, 160, 96)
        n = min(len(s), len(t))
        mse = ((s[:n] - t[:n]) ** 2).mean(axis=(1, 2))
        out["match_psnr"] = round(float(np.mean(10 * np.log10(255.0 ** 2 / np.maximum(mse, 1e-6)))), 2)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("--lock")
    ap.add_argument("--teacher")
    a = ap.parse_args()
    print(json.dumps(scores(a.clip, a.lock, a.teacher)))
