"""Sketch small, finish big for MiniMax-H3 Turbo on TT (12-18). Imported by qb_h3_bench.py; nothing in tt-metal is edited.

A case with "sketch": k runs as two passes instead of eight full-size steps:
  1. all 8 Turbo steps at half width and half height (a quarter of the picture rows), giving a clean small clip;
  2. that clip's latents enlarged 2x (bilinear), re-noised with fresh noise to the Turbo grid point k steps from
     the end, and the last k Turbo steps run at full size.
This is the usual two-stage recipe (half-size stage 1, latent upscale, short full-size stage 2) without a learned
upscaler. The soundtrack is finished in pass 1 (or locked by qb_lock) and held clean and fixed in pass 2.

12-18 first result: enlarging the latents directly ("sketch_up": "latent") ruins the picture with a scale-like
pattern at the patch size (H3's 16x latents are texture codes; blending them makes new textures). "sketch_up":
"pixel" instead decodes the small clip to frames, enlarges the frames (bicubic) and re-encodes them with H3's own
video encoder. That encoder is only built for ref2va, so QB_SKETCH_PIXEL=1 builds it for this t2va pipeline too
(the VAE alone is told ref2va; the pipeline stays t2va).
"""
import os
import time

import torch
import torch.nn.functional as F

STATS = {}

if os.environ.get("QB_SKETCH_PIXEL") == "1":
    from models.tt_dit.models.vae.minimax_h3.vae_minimax_h3 import MiniMaxH3Vae as _Vae

    _vae_init = _Vae.__init__

    def _init_with_video_encoder(self, *a, **kw):
        kw["task"] = "ref2va"  # only decides whether the video encoder is built
        _vae_init(self, *a, **kw)

    _Vae.__init__ = _init_with_video_encoder


def _locked(inner):
    import qb_lock  # its clean-and-frozen audio scheduler, reused for pass 2

    return qb_lock._Locked(inner)


def call_for(pipe, case, log):
    """The callable for one case: the pipeline itself, or the two-pass version when it has "sketch": k."""
    k, up_mode = case.get("sketch"), case.get("sketch_up", "latent")
    if not k:
        STATS.clear()
        return pipe
    import ttnn
    import models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 as P
    from models.tt_dit.pipelines.minimax_h3.packing import (
        audio_latent_num_frames,
        build_packed_sequence,
        patchify_video_latents,
        unpatchify_video_tokens,
        video_latent_num_frames,
    )
    from models.tt_dit.pipelines.minimax_h3.policy import align_num_frames
    from models.tt_dit.pipelines.minimax_h3.scheduler import MiniMaxH3Scheduler
    from models.tt_dit.pipelines.minimax_h3.conditioning import keyframe_condition_rows, sample_posterior

    def sync():
        ttnn.synchronize_device(pipe.mesh_device)

    def enlarge_pixels(small_rows, nlf, small_h, small_w, big_h, big_w):
        """Small clip -> frames -> bicubic 2x -> H3's video encoder -> clean full-size rows."""
        t0 = time.perf_counter()
        # the decoder works in fixed tiles (16x16 latents); a sketch smaller than one tile (640x384 -> 320x192) is
        # padded by repeating its edge rows/columns, decoded, and cropped back
        _, unit_h, unit_w = pipe._vae.decode_unit_shape()
        dec_h, dec_w, rows = max(small_h, unit_h), max(small_w, unit_w), small_rows
        if (dec_h, dec_w) != (small_h, small_w):
            lat = unpatchify_video_tokens(small_rows, nlf, small_h, small_w, pipe.vae_config.latent_channels, pipe.patch_size).float()
            rows = patchify_video_latents(F.pad(lat, (0, dec_w - small_w, 0, dec_h - small_h, 0, 0), mode="replicate"), pipe.patch_size)
        ratio = pipe.vae_config.spatial_compression_ratio
        small = pipe._decode_video(pipe._vae, rows, nlf, dec_h, dec_w, 0)[..., : small_h * ratio, : small_w * ratio]
        sync()
        t1 = time.perf_counter()
        b, c, f, h, w = small.shape
        frames = small.float().permute(0, 2, 1, 3, 4).reshape(b * f, c, h, w)
        big = torch.cat([F.interpolate(frames[i:i + 64], scale_factor=2, mode="bicubic", align_corners=False)
                         for i in range(0, b * f, 64)]).clamp_(0, 1)
        pixels = big.mul_(255).round_().to(torch.uint8).reshape(b, f, c, 2 * h, 2 * w).permute(0, 2, 1, 3, 4).contiguous()
        t2 = time.perf_counter()
        latents = sample_posterior(pipe._vae.encode(pixels))  # raw uint8: this VAE normalizes on device
        sync()
        assert latents.shape[2:] == (nlf, big_h, big_w), (tuple(latents.shape), nlf, big_h, big_w)
        rows = keyframe_condition_rows(latents, pipe.vae_config.latents_mean, pipe.vae_config.latents_std, pipe.patch_size)
        t3 = time.perf_counter()
        STATS.update(small_decode_s=round(t1 - t0, 2), upscale_s=round(t2 - t1, 2), encode_s=round(t3 - t2, 2))
        pipe._log(f"pixel enlarge: decode {t1 - t0:.1f}s, bicubic {t2 - t1:.1f}s, encode {t3 - t2:.1f}s")
        return rows

    def run(prompt, *, num_frames, height, width, num_inference_steps, seed, **extra):
        assert not extra, f"sketch path is text-to-video only, got {sorted(extra)}"
        pipe.last_program_cache_misses = {}
        height, width = pipe._resolve_explicit_canvas(height, width)
        ratio, patch = pipe.vae_config.spatial_compression_ratio, pipe.patch_size
        chans = pipe.vae_config.latent_channels
        num_frames = align_num_frames(num_frames)
        nlf, nal = video_latent_num_frames(num_frames), audio_latent_num_frames(num_frames)
        big_h, big_w = height // ratio, width // ratio
        small_h, small_w = big_h // 2, big_w // 2
        assert small_h % patch[1] == 0 and small_w % patch[2] == 0, (small_h, small_w, patch)

        prompt_embeds, tags = pipe.encode_prompt(prompt, keyframes=[])
        s1, a1 = pipe._build_schedulers(num_inference_steps)  # qb_lock's wrapper locks the audio when set
        gen = torch.Generator().manual_seed(seed)
        _, small_rows, audio_rows = P.draw_request_latents(  # module attribute: qb_lock's patched draw
            gen, condition_latent_shapes=(), latent_channels=chans, num_latent_frames=nlf, latent_height=small_h,
            latent_width=small_w, num_audio_latents=nal, audio_latent_channels=pipe.audio_config["latent_channels"],
            patch_size=patch,
        )
        transformer = pipe._prepare_transformer()
        if pipe.dynamic_length and pipe.resident_kv_gather_pair:
            pipe._bind_kv_gather_pair(transformer)

        # pass 1: every Turbo step at half size. _denoise frees the prompt it is given, so it gets a copy.
        layout = build_packed_sequence(tags, nlf, small_h, small_w, nal, patch, ())
        pipe._log(f"sketch pass 1: {small_w * ratio}x{small_h * ratio}, {len(s1.timesteps)} steps")
        small_rows, audio_rows = pipe._denoise(transformer, layout, ttnn.clone(prompt_embeds), small_rows, audio_rows, s1, a1)

        # enlarge the clean sketch 2x and re-noise it to the grid point k steps from the end
        if up_mode == "pixel":
            up = unpatchify_video_tokens(enlarge_pixels(small_rows, nlf, small_h, small_w, big_h, big_w),
                                         nlf, big_h, big_w, chans, patch).float()
            transformer = pipe._prepare_transformer()  # the VAE stages evicted it
        else:
            lat = unpatchify_video_tokens(small_rows, nlf, small_h, small_w, chans, patch).float()
            b, c, t = lat.shape[:3]
            up = F.interpolate(lat.permute(0, 2, 1, 3, 4).reshape(b * t, c, small_h, small_w), size=(big_h, big_w),
                               mode="bilinear", align_corners=False)
            up = up.reshape(b, t, c, big_h, big_w).permute(0, 2, 1, 3, 4)
        sig = s1.sigmas[-(k + 1):].clone()
        noise = torch.randn(up.shape, generator=gen, dtype=torch.float32)
        big_rows = patchify_video_latents((1.0 - sig[0]) * up + sig[0] * noise, patch)

        # pass 2: the last k Turbo steps at full size; the soundtrack is already clean and stays fixed
        s2 = MiniMaxH3Scheduler(shift=pipe.video_shift)
        s2.set_timesteps(sigmas=sig)
        a_inner = MiniMaxH3Scheduler(shift=pipe.audio_shift)
        a_inner.set_timesteps(sigmas=sig)  # only its length matters once locked
        layout = build_packed_sequence(tags, nlf, big_h, big_w, nal, patch, ())
        pipe._log(f"sketch pass 2: {width}x{height}, {k} steps from sigma {float(sig[0]):.4f}")
        big_rows, audio_rows = pipe._denoise(transformer, layout, prompt_embeds, big_rows, audio_rows, s2, _locked(a_inner))

        video = pipe._decode_video(pipe._vae, big_rows, nlf, big_h, big_w, 0)
        audio = pipe._decode_audio(pipe._prepare_audio_decoder(), audio_rows, nal, 0)
        STATS.update(enlarge=up_mode, finish_steps=k, sketch=f"{small_w * ratio}x{small_h * ratio}", renoise_sigma=round(float(sig[0]), 4))
        return P.MiniMaxH3Output(video=video, audio=audio, sampling_rate=pipe.audio_sampling_rate,
                                 num_frames=video.shape[2], video_format="rgb_float")

    STATS.clear()
    log(f"sketch small, finish big: enlarge in {up_mode} space, last {k} steps at full size")
    return run
