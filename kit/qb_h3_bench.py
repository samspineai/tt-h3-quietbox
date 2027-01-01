#!/usr/bin/env python3
"""MiniMax-H3 on QuietBox: 4 Blackhole chips as a 4x1 ring, TP=4, stages evicted between uses unless QB_CORESIDENT=1.

One process per group: open the mesh, build the pipeline once, then for every case run one cold
request and `repeats` warm requests. Each request is timed end to end (wall clock, device synced),
split into stages, exported to mp4, and appended to results.json right away so a crash keeps
what finished.

Usage: qb_h3_bench.py <cases.json> <group_id> <out_dir>
"""
import functools
import glob
import json
import os
import sys
import time
import traceback
from pathlib import Path

CASES, GROUP, OUT = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)
SPEC = next(g for g in json.loads(os.path.expandvars(CASES.read_text()))["groups"] if g["id"] == GROUP)
RESULTS = OUT / "results.json"


def write_json(path, value):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)


def log(msg):
    print(f"[qb {time.strftime('%H:%M:%S')}] {msg}", flush=True)


class Timings:
    """Same idea as the September bench: wrap stage methods, sync the device around each, report exclusive time."""

    def __init__(self, sync):
        self.sync, self.events, self.stack = sync, [], []

    def reset(self):
        self.events, self.stack = [], []

    def wrap(self, obj, name):
        if not hasattr(obj, name):
            log(f"no stage method {name}, not timed")
            return
        original = getattr(obj, name)

        @functools.wraps(original)
        def measured(*args, **kwargs):
            self.sync()
            start = time.perf_counter()
            index = len(self.events)
            self.events.append({"label": name, "parent": self.stack[-1] if self.stack else None})
            self.stack.append(index)
            try:
                return original(*args, **kwargs)
            finally:
                self.sync()
                self.events[index]["seconds"] = time.perf_counter() - start
                self.stack.pop()

        setattr(obj, name, measured)

    def disjoint(self):
        out = {}
        for i, e in enumerate(self.events):
            own = e.get("seconds", 0.0) - sum(c.get("seconds", 0.0) for c in self.events if c["parent"] == i)
            out[e["label"]] = out.get(e["label"], 0.0) + own
        return out


def main():
    import torch  # noqa: F401
    import ttnn
    from PIL import Image

    from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
    from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_turbo import MiniMaxH3TurboPipeline
    from models.tt_dit.pipelines.minimax_h3.policy import align_num_frames
    if os.environ.get("QB_MAX_FRAMES"):  # 12-17: lift TT's 15 s serving limit (362 frames)
        import models.tt_dit.pipelines.minimax_h3.policy as h3_policy
        h3_policy.MINIMAX_H3_MAX_NUM_FRAMES = int(os.environ["QB_MAX_FRAMES"])
    from models.tt_dit.utils.video import Audio, export_video_audio, export_video_audio_yuv
    import qb_local  # 12-17 neighbor-only attention (env QB_LOCAL_CHUNK / QB_LOCAL_CTX); no-op otherwise
    import qb_prof  # 12-18 per-op time breakdown (env QB_PROF_REP); no-op otherwise
    qb_prof.install()  # before qb_local, so the windowed attention's inner calls are timed too
    qb_local.install_sdpa()  # before the attention timer, so the timer measures the whole chunked attention
    import qb_attn_patch  # 12-17 attention experiments (env QB_TIME_ATTN / QB_LOCAL_TILES); no-op otherwise
    qb_attn_patch.install()
    import qb_quant  # 12-17 8-bit test (env QB_QUANT); no-op otherwise
    import qb_lock  # 12-17 audio lock (env QB_AUDIO_LOCK); no-op otherwise
    import qb_sketch  # 12-18 sketch small, finish big (case field "sketch": k); no-op otherwise
    import qb_vae  # 12-19 decoder square size (env QB_VAE_TILE); no-op otherwise
    qb_vae.install(log)
    import qb_optime  # 12-19 per-op chip time (QB_OPTIME=1); no-op otherwise
    qb_optime.install(log)
    import qb_resident  # 12-20 keep stages on the chips (QB_CORESIDENT / QB_TE8); no-op otherwise
    qb_resident.install_class(MiniMaxH3Pipeline, log)
    import qb_fis  # 12-20 frame skipping inside the denoiser (QB_FIS=stride); no-op otherwise
    qb_fis.install(log)
    import qb_bed  # 12-20 sound bed under the voice (QB_BED=1): sounds-only pre-pass + mix; no-op otherwise
    # yuv420 needs the device stitch, which needs one chip per VAE tile (896x512 = 15 tiles, 4 chips): use uint8 here
    vae_out = os.environ.get("QB_VAE_OUT", "uint8")
    only_cases = set(filter(None, os.environ.get("QB_CASES", "").split(",")))  # test runs: limit cases
    max_reps = int(os.environ.get("QB_REPS", "99"))  # test runs: limit runs per case (cold + warm)

    snaps = sorted(glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--MiniMaxAI--MiniMax-H3/snapshots/*/")))
    if not snaps:
        raise SystemExit("no MiniMax-H3 snapshot in the HF cache")
    weights = Path(snaps[-1])
    # the real setting, not a fixed string: files written before 2027-01-01 say "stages evicted" whatever was set
    coresident = bool(qb_resident.pipeline_kwargs().get("coresident", False))
    stage_note = f"stages {'kept on the chips' if coresident else 'evicted'} (coresident={coresident})"
    results = {"group": GROUP, "about": SPEC.get("about"), "weights": str(weights), "placement": f"4x1 ring, TP=4 axis 0, SP=1, {os.environ.get('QB_LINKS', '2')} link(s), {stage_note}, VAE out {vae_out}", "rows": [], "errors": []}
    if RESULTS.exists():  # a rerun keeps earlier rows
        results = json.loads(RESULTS.read_text())
        results.setdefault("errors", [])

    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING, ttnn.FabricReliabilityMode.STRICT_INIT)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(4, 1), l1_small_size=65536)
    avail_links = ttnn.get_num_links(mesh, cluster_axis=0)  # 12-18: usable Ethernet links per hop on the TP ring
    log(f"usable links on axis 0: {avail_links}")
    if int(os.environ.get("QB_LINKS", "2")) > avail_links:
        raise SystemExit(f"QB_LINKS={os.environ.get('QB_LINKS', '2')} but only {avail_links} usable link(s); not running")
    log(f"mesh open: {mesh.shape}, {mesh.get_num_devices()} chips")
    try:
        t0 = time.perf_counter()
        common = dict(mesh_device=mesh, weights_dir=weights, task="t2va", coresident=False, vae_output_type=vae_out)
        common.update(qb_resident.pipeline_kwargs())  # 12-20: QB_CORESIDENT=1 keeps every stage on the chips
        if os.environ.get("QB_AUDIO_ROWS"):  # 12-17: 30 s needs a bigger audio arena (15 s default is 1216 rows)
            from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3ArenaCaps
            common["arena_caps"] = MiniMaxH3ArenaCaps(audio_rows=int(os.environ["QB_AUDIO_ROWS"]))
            log(f"arena caps: {common['arena_caps']}")
        if os.environ.get("QB_VSA_SPARSITY"):  # 12-17: TT's video sparse attention, training-free (gate weights zero)
            from models.tt_dit.models.transformers.minimax_h3.vsa_prepass import MiniMaxH3VSAConfig
            common["vsa_config"] = MiniMaxH3VSAConfig(sparsity=float(os.environ["QB_VSA_SPARSITY"]))
            log(f"VSA: {common['vsa_config']}, local window: {os.environ.get('QB_LOCAL_TILES')}")
        common.update(qb_quant.pipeline_kwargs())
        if True:  # 12-18: 2 Ethernet links per chip pair (QuietBox 2 map); DEFAULT 2 since 12-18, QB_LINKS=1 for the old preset
            common["num_links"] = int(os.environ.get("QB_LINKS", "2"))
            log(f"num_links override: {common['num_links']}")
        turbo = SPEC.get("turbo")
        if turbo:
            pipe = MiniMaxH3TurboPipeline.create_pipeline(
                **common, lora_path=turbo["lora"], video_shift=turbo["video_shift"], audio_shift=turbo["audio_shift"]
            )
        else:
            pipe = MiniMaxH3Pipeline.create_pipeline(**common)
        results["construct_seconds"] = time.perf_counter() - t0
        log(f"pipeline built in {results['construct_seconds']:.1f} s")
        write_json(RESULTS, results)

        # 12-20: QB_SIGMA_IDX="0,2,3" keeps only those points of the adapter's own trained noise grid (plus the final 0),
        # so fewer steps still land on noise levels the 4-step adapter was trained at (a plain shorter grid does not).
        sigma_idx = [int(i) for i in os.environ.get("QB_SIGMA_IDX", "").split(",") if i != ""]
        if sigma_idx:
            inner_schedulers = pipe._build_schedulers

            def build_schedulers(n):
                out = inner_schedulers(n)
                for sch in out:
                    full = [float(x) for x in sch.sigmas]
                    sch.set_timesteps(sigmas=[full[i] for i in sigma_idx] + [0.0])
                log(f"sigma subset {sigma_idx}: video {[round(float(x), 3) for x in out[0].sigmas]}, audio {[round(float(x), 3) for x in out[1].sigmas]}")
                return out

            pipe._build_schedulers = build_schedulers
        qb_quant.install(pipe, log)  # before the stage timers, so they wrap its reload hook
        qb_lock.install(pipe, log)
        qb_local.install_pipe(pipe, log)
        qb_optime.install_pipe(pipe, log)
        qb_resident.install_pipe(pipe, log)
        qb_fis.install_pipe(pipe, log)
        qb_prof.install_pipe(pipe, log)
        timing = Timings(lambda: ttnn.synchronize_device(mesh))
        for name in ("encode_prompt", "_denoise", "_decode_video", "_decode_audio", "_prepare_transformer", "_prepare_text_encoder", "_prepare_audio_decoder"):
            timing.wrap(pipe, name)
        qb_bed.install_pipe(pipe, log)  # after the timers: a skipped bed picture decode costs and counts nothing
        cur = {"timed": False}
        if os.environ.get("QB_TIME_ATTN") == "1":  # attention timing only inside the denoiser, only for 'a*' cases
            inner_denoise = pipe._denoise

            def denoise_attn(*a, **kw):
                qb_attn_patch.ATTN.update(seconds=0.0, calls=0, on=cur["timed"])
                try:
                    return inner_denoise(*a, **kw)
                finally:
                    qb_attn_patch.ATTN["on"] = False

            pipe._denoise = denoise_attn

        done = {(r["case"], r["repeat"]) for r in results["rows"]}
        seen_shapes = set()  # "cold" = first request at this clip length and size in this process (not just repeat 0)
        for case in SPEC["cases"]:
            if only_cases and case["id"] not in only_cases:
                continue
            nf = align_num_frames(int(os.environ.get("QB_NUM_FRAMES", case["num_frames"])))  # 12-19: QB_NUM_FRAMES overrides the case length (conveyor tick runs)
            steps = int(os.environ.get("QB_STEPS", case["steps"]))  # 12-20: QB_STEPS overrides the scheduler points (forwards = points - 1)
            kw = dict(num_frames=nf, height=case["height"], width=case["width"], num_inference_steps=steps, seed=case["seed"])
            if case.get("image"):
                kw["image"] = Image.open(case["image"]).convert("RGB").resize((case["width"], case["height"]), Image.LANCZOS)
            for rep in range(min(case.get("repeats", 1) + 1, max_reps)):
                if (case["id"], rep) in done:
                    continue
                try:
                    cur["timed"] = case["id"].startswith("a")
                    timing.reset()
                    profiling = qb_prof.start(rep)
                    if case.get("lock"):  # 12-18: this case's own soundtrack
                        qb_lock.use([case["lock"]])
                    if case.get("image_from"):  # 12-21 chained scene: start on the last frame of an earlier case of this run
                        src = OUT / f"{case['image_from']}-last.png"
                        kw["image"] = Image.open(src).convert("RGB").resize((case["width"], case["height"]), Image.LANCZOS)
                        log(f"{case['id']}: start picture = last frame of {case['image_from']} ({src.name})")
                    ttnn.synchronize_device(mesh)
                    started = time.time()
                    t = time.perf_counter()
                    bed = qb_bed.make(pipe, case, kw, log)  # 12-20: sounds-only pre-pass, inside the timed request
                    out = qb_sketch.call_for(pipe, case, log)(case["prompt"], **kw)
                    wave = out.audio[0] if bed is None else qb_bed.mix(out.audio[0], bed, out.sampling_rate, log)
                    ttnn.synchronize_device(mesh)
                    request = time.perf_counter() - t
                    prof = qb_prof.stop() if profiling else None
                    mp4 = OUT / f"{case['id']}-{rep}.mp4"
                    te = time.perf_counter()
                    audio = Audio(waveform=wave, sampling_rate=out.sampling_rate)
                    if vae_out == "yuv420" and os.environ.get("QB_CRF"):  # 12-21: finer file compression for clips people watch (TT's exporter is crf 23 veryfast)
                        export_yuv_crf(out.video, str(mp4), out.fps, audio, int(os.environ["QB_CRF"]))
                    elif vae_out == "yuv420":
                        export_video_audio_yuv(out.video, str(mp4), fps=out.fps, audio=audio)
                    else:  # uint8 decode returns [0, 1]; the exporter takes [-1, 1]
                        export_video_audio(out.video * 2 - 1, str(mp4), fps=out.fps, audio=audio)
                    export_s = time.perf_counter() - te
                    if os.environ.get("QB_SAVE_LAST") == "1":  # 12-21: the clip's last frame, lossless, for the next clip of a chain
                        try:
                            import av
                            import numpy as np

                            assert vae_out == "yuv420", "QB_SAVE_LAST needs QB_VAE_OUT=yuv420"
                            av.VideoFrame.from_ndarray(np.ascontiguousarray(np.asarray(out.video[-1])), format="yuv420p").to_image().save(OUT / f"{case['id']}-last.png")
                        except Exception as exc:  # the clip itself is written; the next clip of the chain will stop on the missing picture
                            log(f"{case['id']}: last frame NOT saved: {exc!r}")
                    cold = (nf, case["height"], case["width"]) not in seen_shapes
                    seen_shapes.add((nf, case["height"], case["width"]))
                    stages = timing.disjoint()
                    stages["other"] = request - sum(stages.values())
                    row = {
                        "case": case["id"], "repeat": rep, "cold": cold, "request_seconds": request, "export_seconds": export_s,
                        "stages_seconds": stages, "num_frames": nf, "video_seconds": nf / out.fps, "width": case["width"], "height": case["height"],
                        "scheduler_points": steps, "forwards": len(sigma_idx) or steps - 1, "sigma_idx": sigma_idx or None, "seed": case["seed"], "prompt": case["prompt"],
                        "image": case.get("image") or case.get("image_from"), "mp4": mp4.name, "started": started, "finished": time.time(),
                    }
                    if cur["timed"]:
                        row["attn_seconds"], row["attn_calls"] = qb_attn_patch.ATTN["seconds"], qb_attn_patch.ATTN["calls"]
                    if os.environ.get("QB_VSA_SPARSITY"):
                        row["vsa_sparsity"] = float(os.environ["QB_VSA_SPARSITY"])
                    row["links"] = int(os.environ.get("QB_LINKS", "2"))
                    if qb_local.STATS:
                        row["local"] = dict(qb_local.STATS)
                    if qb_lock.STATS:
                        row["audio_lock"] = dict(qb_lock.STATS)
                    if prof:
                        row["prof"] = prof
                        row["links"] = int(os.environ.get("QB_LINKS", "2"))
                    if qb_vae.STATS:
                        row["vae"] = dict(qb_vae.STATS)
                    if qb_optime.ON:
                        row["optime"] = dict(qb_optime.STATS)
                    if qb_fis.STATS:
                        row["fis"] = dict(qb_fis.STATS)
                    if qb_bed.STATS:
                        row["bed"] = dict(qb_bed.STATS)
                    if qb_resident.STATS:
                        row["resident"] = dict(qb_resident.STATS)
                    if qb_sketch.STATS:
                        row["sketch"] = dict(qb_sketch.STATS)
                    if qb_quant.STATS:
                        row["quant"] = dict(qb_quant.STATS)
                    if qb_attn_patch.LOCAL:
                        row["local"] = dict(qb_attn_patch.LOCAL)
                    results["rows"].append(row)
                    write_json(RESULTS, results)
                    log(f"{case['id']} rep {rep}: {request:.1f} s request, export {export_s:.1f} s, stages {json.dumps({k: round(v, 1) for k, v in stages.items()})}")
                except Exception as exc:  # keep going; a broken device shows up on the next request too
                    results["errors"].append({"case": case["id"], "repeat": rep, "error": repr(exc), "trace": traceback.format_exc()[-4000:], "py_frames": "".join(traceback.format_tb(exc.__traceback__))[-6000:]})
                    write_json(RESULTS, results)
                    log(f"{case['id']} rep {rep} FAILED: {exc!r}")
                    break
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
        log("mesh closed")


def export_yuv_crf(yuv_planar, path, fps, audio, crf, preset="medium"):
    """TT's export_video_audio_yuv (models/tt_dit/utils/video.py) with the x264 quality set by us; same audio path."""
    import av
    from models.tt_dit.utils import video as V

    t, h32, width = yuv_planar.shape
    container = av.open(path, mode="w")
    stream = container.add_stream("libx264", rate=int(fps))
    stream.width, stream.height, stream.pix_fmt = width, h32 * 2 // 3, "yuv420p"
    stream.options = {"preset": preset, "crf": str(crf)}
    stream.thread_type = "AUTO"
    audio_stream = V._add_audio_stream(container, audio)
    for frame_array in yuv_planar:
        for packet in stream.encode(av.VideoFrame.from_ndarray(frame_array, format="yuv420p")):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)
    if audio is not None and audio_stream is not None:
        V._mux_audio(container, audio_stream, audio)
    container.close()


if __name__ == "__main__":
    main()
