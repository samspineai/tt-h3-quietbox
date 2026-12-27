#!/usr/bin/env python3
"""12-21: join a chained scene's 6 clips into one video.
Clip n+1 starts ON the last frame of clip n, so its first frame (and the matching 1/24 s of sound) is dropped at each
join. The sound gets a 0.12 s fade out / fade in at each join (only the sound bed is there: the voice starts 0.5 s in and
ends about 0.9 s before the end of every clip). One re-encode at high quality.
usage: join.py <folder with <prefix>1..N .mp4> <prefix> <out.mp4> [N=6]
MATCH=1 in the environment: colour match down the chain. The model redraws its start picture a touch more saturated than
it was given (about +4% per join, measured 12-21), which builds up over 5 joins. Each clip's first frame is the SAME
picture as the previous clip's last frame, so a per-channel gain + offset that maps one onto the other (mean and spread)
is measured at every join and applied, accumulated, to the later clip."""
import os
import subprocess
import sys
from pathlib import Path

d, prefix, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
n = int(sys.argv[4]) if len(sys.argv) > 4 else 6
FR, FADE, DUR = 1 / 24, 0.12, 736 / 24
clips = [d / f"{prefix}{i}.mp4" for i in range(1, n + 1)]
assert all(c.exists() for c in clips), [c.name for c in clips if not c.exists()]


def frame(mp4, which):
    import numpy as np
    from PIL import Image

    tmp = Path(out).with_suffix(f".{which}.png")
    cmd = ["-i", str(mp4), "-frames:v", "1"] if which == "first" else ["-sseof", "-0.3", "-i", str(mp4), "-update", "1"]
    subprocess.run(["ffmpeg", "-v", "error", "-y", *cmd, str(tmp)], check=True)
    x = np.asarray(Image.open(tmp).convert("RGB"), np.float64).reshape(-1, 3)
    tmp.unlink()
    return x.mean(0), x.std(0)


lut = [None] * n  # per clip: (gain[3], offset[3]) or None
if os.environ.get("MATCH") == "1":
    G, O = [1.0, 1.0, 1.0], [0.0, 0.0, 0.0]
    for i in range(1, n):
        (ma, sa), (mb, sb) = frame(clips[i - 1], "last"), frame(clips[i], "first")
        g = [float(sa[c] / sb[c]) for c in range(3)]
        o = [float(ma[c] - g[c] * mb[c]) for c in range(3)]
        O = [G[c] * o[c] + O[c] for c in range(3)]
        G = [G[c] * g[c] for c in range(3)]
        lut[i] = (list(G), list(O))
        print(f"match {clips[i].stem}: join gain {[round(x, 3) for x in g]} offset {[round(x, 1) for x in o]}; total gain {[round(x, 3) for x in G]} offset {[round(x, 1) for x in O]}")
ins, parts, labels = [], [], ""
for i, c in enumerate(clips):
    ins += ["-i", str(c)]
    first, last = i == 0, i == n - 1
    v = f"[{i}:v]" + ("null" if first else "trim=start_frame=1,setpts=PTS-STARTPTS")
    if lut[i]:
        g, o = lut[i]
        v += ",format=gbrp,lutrgb=" + ":".join(f"{ch}='clip({g[k]:.5f}*val+({o[k]:.3f}),0,255)'" for k, ch in enumerate("rgb")) + ",format=yuv420p"
    v += f"[v{i}]"
    a = [] if first else [f"atrim=start={FR:.6f}", "asetpts=PTS-STARTPTS", f"afade=t=in:st=0:d={FADE}"]
    length = DUR - (0 if first else FR)
    a += [f"atrim=end={length:.6f}"]
    if not last:
        a += [f"afade=t=out:st={length - FADE:.6f}:d={FADE}"]
    parts += [v, f"[{i}:a]" + ",".join(a) + f"[a{i}]"]
    labels += f"[v{i}][a{i}]"
fc = ";".join(parts) + f";{labels}concat=n={n}:v=1:a=1[v][a]"
cmd = ["ffmpeg", "-v", "error", "-y", *ins, "-filter_complex", fc, "-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-preset", "slow", "-crf", "16",
       "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", out]
subprocess.run(cmd, check=True)
probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration,size", "-of", "default=nw=1", out], capture_output=True, text=True).stdout
print(out, probe.replace("\n", " "), "expected about", round(n * DUR - (n - 1) * FR, 2), "s")
