"""Audio lock for MiniMax-H3 on TT (12-17). Imported by qb_h3_bench.py; nothing in tt-metal is edited.

  QB_AUDIO_LOCK=a.pt[,b.pt]   rows files from qb_lock_encode.py. A request whose soundtrack has the same row
                              count as one of them gets it locked:
    1. the starting audio rows are our track's clean rows (the video noise is drawn exactly as before, so the
       picture starts from the same noise as an unlocked run at that seed);
    2. the audio rows sit at timestep 1.0 (clean, H3's t = 1 - sigma) every step, like ref2va's reference
       soundtrack rows (MINIMAX_H3_AUDIO_CONDITION_TIMESTEP), and at endpoint 1.0 on the Turbo path;
    3. the audio update is multiplied by 0, so the rows never move and the decoded soundtrack is our track
       (through the audio VAE).
This matches the common ComfyUI lip-sync setup (audio_denoise 0).

12-20 SOFT LOCK. The model's own sound head is idle under
the hard lock. QB_AUDIO_SOFT="s0,s1,..." gives the audio noise level (sigma, 0 = clean) at each forward:
    0      that forward is hard locked (clean rows, no update), as above;
    > 0    the rows sit at that noise level and the model's update is applied, so it may add its own sound
           (room tone, foley) on top of our voice. The rows start as (1 - s0) * voice + s0 * noise, with the
           noise the request drew anyway (the picture noise is untouched). Forward i moves the rows from s_i
           to s_(i+1) (0 after the last). A level that goes UP between forwards (e.g. "0,0,0.5" = hard lock
           for two forwards, then release) re-noises the current rows on the host before that forward.
No extra model work: the audio rows are in every forward either way.
"""
import os

import torch

PATHS = [p for p in os.environ.get("QB_AUDIO_LOCK", "").split(",") if p]
SOFT = [float(x) for x in os.environ.get("QB_AUDIO_SOFT", "").split(",") if x != ""]
STATS = {}
TRACKS = {}  # rows shape -> (path, rows); replaced per case by use()
BYPASS = {"on": False}  # 12-20: qb_bed.py sets this around its sounds-only pre-pass, which must run unlocked


def use(paths) -> None:
    """12-18: per-case soundtrack (several 30 s scenes share one row shape, so the case picks its own file)."""
    TRACKS.clear()
    for p in paths:
        d = torch.load(p)
        TRACKS[tuple(d["rows"].shape)] = (p, d["rows"].float())


class _Locked:
    """The real audio scheduler with every step clean and frozen."""

    def __init__(self, inner):
        self._inner = inner
        self.timesteps = torch.ones_like(inner.timesteps)

    def step_coefficient(self, i: int) -> float:
        return 0.0

    def __getattr__(self, name):
        return getattr(self._inner, name)


class _Soft:
    """Audio schedule from QB_AUDIO_SOFT: per-forward noise level, 0 = hard locked for that forward."""

    def __init__(self, inner, levels):
        n = int(inner.timesteps.numel())
        if len(levels) != n:
            raise ValueError(f"QB_AUDIO_SOFT has {len(levels)} levels but the request runs {n} forwards")
        self._inner = inner
        self.levels = list(levels)
        self.timesteps = torch.tensor([1.0 - s for s in levels], dtype=torch.float32)
        self.sigmas = torch.tensor(list(levels) + [0.0], dtype=torch.float32)

    def next_level(self, i: int) -> float:
        """Where forward i lands: the next forward's level if that one is lower, else clean."""
        s = self.levels[i]
        nxt = self.levels[i + 1] if i + 1 < len(self.levels) else 0.0
        return nxt if nxt < s else 0.0

    def step_coefficient(self, i: int) -> float:
        s = self.levels[i]
        return 0.0 if s == 0.0 else s - self.next_level(i)

    def endpoints(self) -> torch.Tensor:
        return torch.tensor([1.0 - self.next_level(i) for i in range(len(self.levels))], dtype=torch.float32)

    def __getattr__(self, name):
        return getattr(self._inner, name)


def install(pipe, log) -> None:
    if not PATHS:
        return
    import models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 as P

    use(PATHS)
    active = {"on": False}
    soft = {}
    orig_draw = P.draw_request_latents

    def draw(*a, **kw):
        cond, video, audio = orig_draw(*a, **kw)
        if BYPASS["on"]:
            return cond, video, audio
        hit = TRACKS.get(tuple(audio.shape))
        active["on"] = hit is not None
        if hit is None:
            log(f"audio lock: no track with {tuple(audio.shape)} rows, this request is NOT locked")
            STATS.clear()
            return cond, video, audio
        STATS.update(track=hit[0], rows=list(audio.shape))
        log(f"audio lock: {hit[0]} -> {tuple(audio.shape)} audio rows")
        if SOFT:
            soft.update(voice=hit[1].clone(), noise=audio.clone())
            s0 = SOFT[0]
            STATS.update(soft=list(SOFT))
            log(f"audio SOFT lock: levels {SOFT} (0 = hard locked forward)")
            return cond, video, (1.0 - s0) * hit[1] + s0 * audio
        return cond, video, hit[1].clone()

    P.draw_request_latents = draw
    orig_build = pipe._build_schedulers

    def build_checked(*a, **kw):
        s, audio_s = orig_build(*a, **kw)
        if BYPASS["on"]:
            return s, audio_s
        if SOFT:
            return s, _Soft(audio_s, SOFT)
        return (s, _Locked(audio_s)) if PATHS else (s, audio_s)

    # _build_schedulers runs before the draw in __call__, so it cannot see whether this request matched a track.
    # Lock the schedule for every request; the bench only runs lock cases with QB_AUDIO_LOCK set, and an
    # unmatched request fails loudly below instead of silently generating a frozen-noise soundtrack.
    pipe._build_schedulers = build_checked
    orig_endpoints = pipe._step_endpoints

    def endpoints(s, audio_s):
        e = orig_endpoints(s, audio_s)
        if e is None or BYPASS["on"]:
            return e
        if SOFT:
            return e[0], audio_s.endpoints()
        return e[0], torch.ones_like(e[1])

    pipe._step_endpoints = endpoints
    orig_denoise = pipe._denoise

    def denoise(*a, **kw):
        if BYPASS["on"]:
            return orig_denoise(*a, **kw)
        if not active["on"]:
            raise RuntimeError("audio lock is set but this request matched no track (its audio would be frozen noise)")
        return orig_denoise(*a, **kw)

    pipe._denoise = denoise
    if SOFT:
        import ttnn
        from models.tt_dit.utils.tensor import local_device_to_torch

        orig_before = pipe._before_step

        def before_step(transformer, i):
            orig_before(transformer, i)
            if i > 0 and SOFT[i] > 0.0 and SOFT[i] > SOFT[i - 1] and active["on"] and not BYPASS["on"]:
                # the rows on the chips are clean here (hard locked so far, or fully denoised by an earlier
                # release); lift them to this forward's noise level with the request's own audio noise
                caps = pipe.arena_caps
                n = soft["noise"].shape[0]
                cur = local_device_to_torch(pipe._tt_audio.value).reshape(-1, soft["noise"].shape[-1])[:n].float()
                rows = (1.0 - SOFT[i]) * cur + SOFT[i] * soft["noise"]
                pipe._tt_audio.update(
                    pipe._pad_host_rows(rows, caps.audio_rows).reshape(1, 1, caps.audio_rows, -1),
                    traced=False,
                    dtype=ttnn.bfloat16,
                    device=pipe.mesh_device,
                )
                log(f"audio SOFT lock: rows re-noised to {SOFT[i]} before forward {i + 1}")

        pipe._before_step = before_step
    log(f"audio lock installed: {', '.join(f'{p} {s}' for s, (p, _) in TRACKS.items())}")
