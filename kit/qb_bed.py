"""Sound bed for the voice-locked clips (12-20).

The voice lock freezes the whole sound track, so the clips had our voice and nothing else. With QB_BED=1 a case
that has a "bed" prompt (an EMPTY scene + its sounds, nobody speaks) gets a pre-pass by the same model: a tiny
throwaway picture (QB_BED_SIZE; 256 = one decoder tile), same length, no voice lock, picture decode skipped.
Its sound is then mixed UNDER the finished clip's sound. The clip's picture and voice are not touched.

  QB_BED=1            on (the default in qb_fast30.sh since 12-20); a case without "bed" stays voice only
  QB_BED_DB=20.5      bed loudness under the clip's speech loudness, in dB (first try was 18)
  QB_BED_MAX_GAIN=3   a quiet bed (a still room) is never boosted more than this (first try 4, same 25% cut)
  QB_BED_SIZE=256     edge of the pre-pass picture
Per case: "bed" = the sounds-only prompt, "bed_seed" = its seed (default: the case seed + 10000).
Imported by qb_h3_bench.py; nothing in tt-metal is edited.
"""
import os
import time

import numpy as np
import torch

ON = os.environ.get("QB_BED", "0") == "1"
DB = float(os.environ.get("QB_BED_DB", "20.5"))
MAX_GAIN = float(os.environ.get("QB_BED_MAX_GAIN", "3.0"))
SIZE = int(os.environ.get("QB_BED_SIZE", "256"))
STATS = {}
_skip = {"on": False}


def install_pipe(pipe, log) -> None:
    if not ON:
        return
    inner = pipe._decode_video

    def decode_video(*a, **kw):
        if _skip["on"]:  # the bed's picture is thrown away: one blank frame in the pipeline's output shape
            if pipe.vae_output_type == "yuv420":
                return np.zeros((1, SIZE * 3 // 2, SIZE), np.uint8)
            return torch.zeros((1, 3, 1, SIZE, SIZE))
        return inner(*a, **kw)

    pipe._decode_video = decode_video
    log(f"sound bed on: {SIZE}x{SIZE} sounds-only pre-pass per case with a bed prompt, mixed {DB:.1f} dB under the voice (max gain {MAX_GAIN:g})")


def make(pipe, case, kw, log):
    """Run the sounds-only pre-pass for this case. Returns its sound (2, samples) or None."""
    STATS.clear()
    if not ON:
        return None
    if not case.get("bed"):
        log(f"sound bed: {case['id']} has no bed prompt, voice only")
        return None
    import qb_lock

    seed = int(case.get("bed_seed", case["seed"] + 10000))
    t = time.perf_counter()
    qb_lock.BYPASS["on"] = True
    _skip["on"] = True
    try:
        out = pipe(case["bed"], num_frames=kw["num_frames"], height=SIZE, width=SIZE, num_inference_steps=kw["num_inference_steps"], seed=seed)
    finally:
        qb_lock.BYPASS["on"] = False
        _skip["on"] = False
    bed = out.audio[0].detach().float().cpu().clone()
    STATS.update(seconds=time.perf_counter() - t, seed=seed, size=SIZE)
    log(f"sound bed: pre-pass for {case['id']} took {STATS['seconds']:.1f} s")
    return bed


def mix(voice, bed, sr, log):
    """voice, bed: (2, samples). The bed is set DB under the voice's speech loudness (never boosted more than
    MAX_GAIN), added, and peak-limited. Same rule as tools/snd_postmix.py, which made the first test clips."""
    v = voice.detach().float().cpu()
    n = v.shape[-1]
    b = bed[..., :n] if bed.shape[-1] >= n else torch.nn.functional.pad(bed, (0, n - bed.shape[-1]))
    fr = int(sr) // 50  # 20 ms
    env = (v[:, : n // fr * fr].reshape(v.shape[0], -1, fr) ** 2).mean((0, 2)).sqrt()
    speech = float((env[env > 0.1 * torch.quantile(env, 0.95)] ** 2).mean().sqrt())
    bed_rms = float((b ** 2).mean().sqrt())
    gain = min(speech * 10 ** (-DB / 20) / max(bed_rms, 1e-9), MAX_GAIN)
    out = v + gain * b
    peak = float(out.abs().max())
    if peak > 0.98:
        out = out * (0.98 / peak)
    STATS.update(db=DB, gain=gain, speech_rms=speech, bed_rms=bed_rms, peak=peak)
    log(f"sound bed: mixed at gain {gain:.2f} (speech rms {speech:.4f}, bed rms {bed_rms:.4f}, peak {peak:.2f})")
    return out.to(voice.dtype)
