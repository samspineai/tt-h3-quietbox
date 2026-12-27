"""Turn a voice track into H3 audio rows for the audio lock (12-17).

Host only (CPU, diffusers' reference H3 audio VAE), no chips. Same recipe as TT's ref2va soundtrack path
(pipelines/minimax_h3/references.py encode_references): posterior MEAN, per-channel normalization with the audio
VAE config's latents_mean / latents_std, channel-major rows (whole left channel, then whole right).

  python3 qb_lock_encode.py <32 kHz stereo wav, length = latents * 800 samples> <out .pt>
Also decodes the rows back and reports how close the round trip is to the input (a packing / scaling check).
"""
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from diffusers import AutoencoderKLMiniMaxH3Audio

HOP = 800
snap = sorted(Path(Path.home(), ".cache/huggingface/hub/models--MiniMaxAI--MiniMax-H3/snapshots").iterdir())[-1]
cfg = json.loads((snap / "audio_vae" / "config.json").read_text())
vae = AutoencoderKLMiniMaxH3Audio.from_pretrained(snap / "audio_vae", torch_dtype=torch.float32).eval()

wav, sr = sf.read(sys.argv[1], always_2d=True, dtype="float32")
assert sr == 32000 and wav.shape[1] == 2 and wav.shape[0] % HOP == 0, (sr, wav.shape)
n = wav.shape[0] // HOP
x = torch.from_numpy(wav.T.copy())[:, None]  # (2, 1, samples): stereo channels as a batch of two
with torch.no_grad():
    lat = vae.encode(x).latent_dist.mode()  # (2, C, T)
print("latents", tuple(lat.shape), "expected T", n)
lat = lat[:, :, :n].transpose(1, 2)  # (2, T, C)
C = cfg["latent_channels"]
mean = torch.tensor(cfg["latents_mean"], dtype=torch.float32).view(1, 1, -1)
std = torch.tensor(cfg["latents_std"], dtype=torch.float32).view(1, 1, -1)
rows = ((lat - mean) / std).reshape(-1, C).contiguous()
torch.save({"rows": rows, "num_audio_latents": n, "source": str(sys.argv[1])}, sys.argv[2])
print("rows", tuple(rows.shape), "mean %.3f std %.3f" % (rows.mean(), rows.std()))

with torch.no_grad():  # round trip check
    back = rows.reshape(2, n, C) * std + mean
    y = vae.decode(back.transpose(1, 2)).sample.squeeze(1).numpy()  # (2, samples)
m = min(y.shape[1], wav.shape[0])
def env(a):
    a = np.abs(a[: m // 320 * 320]).reshape(-1, 320).mean(1)
    return a
corr = np.corrcoef(env(wav[:, 0]), env(y[0]))[0, 1]
print("round trip envelope corr %.3f, rms in %.4f out %.4f" % (corr, np.sqrt((wav ** 2).mean()), np.sqrt((y ** 2).mean())))
