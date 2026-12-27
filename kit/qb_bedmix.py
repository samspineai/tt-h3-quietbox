"""Mix a sound bed under a voice track for the audio lock (12-20).

  python3 qb_bedmix.py <voice wav, 32 kHz stereo> <bed clip (mp4 or wav)> <out wav> [bed dB under speech, default 18]

The bed comes from the model's own "sounds only" pre-pass (group sndbed). It is trimmed / padded to the voice's
length, set so its loudness sits <dB> under the voice's speech loudness, added, and peak-limited. Host only.
The output goes through qb_lock_encode.py like any voice track.
"""
import subprocess
import sys

import numpy as np
import soundfile as sf

voice, sr = sf.read(sys.argv[1], always_2d=True, dtype="float32")
assert sr == 32000 and voice.shape[1] == 2, (sr, voice.shape)
db = float(sys.argv[4]) if len(sys.argv) > 4 else 18.0
raw = subprocess.run(
    ["ffmpeg", "-v", "error", "-i", sys.argv[2], "-f", "f32le", "-ac", "2", "-ar", "32000", "-"],
    check=True, capture_output=True,
).stdout
bed = np.frombuffer(raw, dtype=np.float32).reshape(-1, 2)
n = voice.shape[0]
bed = bed[:n] if bed.shape[0] >= n else np.concatenate([bed, np.zeros((n - bed.shape[0], 2), np.float32)])
fr = 640  # 20 ms
env = np.sqrt((voice[: n // fr * fr].reshape(-1, fr, 2) ** 2).mean((1, 2)))
speech = np.sqrt((env[env > 0.1 * np.percentile(env, 95)] ** 2).mean())
bed_rms = np.sqrt((bed ** 2).mean())
gain = speech * 10 ** (-db / 20) / max(bed_rms, 1e-9)
mix = voice + gain * bed
peak = float(np.abs(mix).max())
if peak > 0.98:
    mix *= 0.98 / peak
sf.write(sys.argv[3], mix, sr, subtype="FLOAT")
print(f"voice speech rms {speech:.4f}, bed rms {bed_rms:.4f}, bed gain {gain:.3f} ({db:.0f} dB under speech), peak {peak:.3f}, {n} samples")
