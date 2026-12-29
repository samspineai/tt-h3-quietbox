#!/usr/bin/env python3
"""Make one clip with MiniMax H3 on a 4-chip QuietBox. Run it through qb_make.sh, which takes the chip lock and
enters the tt-metal Python environment first.

  qb_make.sh --prompt "A woman on a sofa looks into the camera and says clearly, \"Hello there.\"" --seconds 15
  qb_make.sh --prompt-file scene.txt --seconds 30 --voice voice.wav --bed "An empty kitchen. A fridge hums. Nobody speaks."

Sound, two ways:
  no --voice   H3 makes the voice and the room sound itself. Put the spoken words in the prompt, in quotes.
               Good up to 15 s, the longest clip the model was built for. At 30 s the words garble.
  --voice F    Your own recording is held fixed as the soundtrack and the picture is drawn to match it.
               This is how the 30 s clips are made. --bed adds a quiet sounds-only track under the voice.

Every option only sets what the notebook's runs set by hand (see docs/SWITCHES.md). Settings you export yourself
(QB_LINKS, QB_FIS, QB_CRF, QB_PROF_REP and so on) are passed through unchanged.
"""
import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

FPS = 24
FRAMES = {5: 124, 10: 243, 15: 362, 30: 736}  # clip lengths the pipeline takes: 5.2, 10.1, 15.1 and 30.7 s
NATIVE_MAX = 362  # tt-metal's own limit; longer clips need QB_MAX_FRAMES and a bigger sound buffer
AUDIO_HOP = 800  # samples of 32 kHz sound per sound latent
LOOKS = {
    # name: adapter file, scheduler points, which of the adapter's trained noise levels to run
    "fast": ("minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors", 5, "0,1,3"),
    "better": ("minimax_h3_fl2v_turbo_8step_v1.0_768p_bf16.safetensors", 9, "0,2,5,7"),
}
TESTED_SIZE = (640, 384)


def audio_latents(frames: int) -> int:
    return math.ceil(frames * 40 / FPS)  # 40 sound latents per second


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--prompt", help="the scene. For speech, put the words in quotes inside it")
    g.add_argument("--prompt-file", help="a text file holding the prompt")
    p.add_argument("--seconds", type=int, choices=sorted(FRAMES), default=15, help="clip length (default 15)")
    p.add_argument("--voice", help="your own soundtrack (wav or flac, any rate). The picture is drawn to match it")
    p.add_argument("--bed", help="with --voice: a sounds-only prompt (an EMPTY scene, its sounds, nobody speaks), mixed quietly under the voice")
    p.add_argument("--look", choices=sorted(LOOKS), default="fast", help="fast = 4-step adapter, 3 steps (default). better = 8-step adapter, 4 steps: sharper, more movement, slower")
    p.add_argument("--attention", choices=["auto", "full", "window"], default="auto",
                   help="auto (default) = full attention up to 15 s, neighbor window with a full first step at 30 s")
    p.add_argument("--seed", type=int, default=1, help="starting noise (default 1). Same seed and settings give the same clip")
    p.add_argument("--image", help="a start picture; the clip begins on it. Slower: weights are swapped per stage")
    p.add_argument("--size", default="640x384", help="WIDTHxHEIGHT (default 640x384, the only size tested with these settings)")
    p.add_argument("--takes", type=int, default=1, help="how many clips to make, seeds counting up from --seed (default 1)")
    p.add_argument("--name", default="clip", help="output folder name under $QB_H3_HOME/runs (default clip)")
    p.add_argument("--dry-run", action="store_true", help="write the case file, print the settings, do not touch the chips")
    return p.parse_args()


def prepare_voice(src: Path, frames: int, out_dir: Path, kit: Path) -> Path:
    """Any wav/flac -> 32 kHz stereo of exactly the clip's sound length -> H3 sound rows (CPU, about 10 to 40 s)."""
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly

    x, sr = sf.read(str(src), always_2d=True, dtype="float32")
    if x.shape[1] == 1:
        x = np.repeat(x, 2, axis=1)
    x = x[:, :2]
    if sr != 32000:
        g = math.gcd(32000, sr)
        x = resample_poly(x, 32000 // g, sr // g, axis=0).astype(np.float32)
    n = audio_latents(frames) * AUDIO_HOP
    if len(x) > n:
        print(f"[make] voice track is {len(x) / 32000:.1f} s, clip is {frames / FPS:.1f} s: the end of the track is cut off")
    x = x[:n] if len(x) >= n else np.pad(x, ((0, n - len(x)), (0, 0)))
    wav, rows = out_dir / "voice_32k.wav", out_dir / "voice_rows.pt"
    sf.write(str(wav), x, 32000, subtype="FLOAT")
    subprocess.run([sys.executable, str(kit / "qb_lock_encode.py"), str(wav), str(rows)], check=True)
    return rows


def main():
    a = parse()
    kit = Path(os.environ.get("QB_H3_HOME") or Path(__file__).resolve().parent)
    assets = os.environ.get("QB_H3_ASSETS")
    if not assets:
        sys.exit("set QB_H3_ASSETS to the folder that holds the few-step adapter files")
    prompt = a.prompt if a.prompt else Path(a.prompt_file).read_text().strip()
    try:
        width, height = (int(v) for v in a.size.lower().split("x"))
    except ValueError:
        sys.exit("--size must look like 640x384")
    if a.bed and not a.voice:
        sys.exit("--bed goes with --voice. Without --voice the model makes the room sound itself")
    frames = FRAMES[a.seconds]
    adapter, points, sigma_idx = LOOKS[a.look]
    if not (Path(assets) / adapter).exists():
        sys.exit(f"adapter not found: {Path(assets) / adapter}")
    out = kit / "runs" / a.name
    out.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    env.update(QB_KEEP_CANVAS="1", TT_METAL_OPERATION_TIMEOUT_SECONDS=env.get("TT_METAL_OPERATION_TIMEOUT_SECONDS", "300"))
    env.setdefault("QB_QUANT", "w8")
    env["QB_SIGMA_IDX"] = sigma_idx
    for k in ("QB_AUDIO_LOCK", "QB_AUDIO_SOFT", "QB_MAX_FRAMES", "QB_AUDIO_ROWS", "QB_NUM_FRAMES", "QB_STEPS", "QB_CASES"):
        env.pop(k, None)  # this script decides these
    if frames > NATIVE_MAX:
        env.update(QB_MAX_FRAMES=str(frames), QB_AUDIO_ROWS=str(-(-2 * audio_latents(frames) // 32) * 32))
    window = a.attention == "window" or (a.attention == "auto" and frames > NATIVE_MAX)
    env.update(QB_LOCAL_CHUNK="31" if window else "0", QB_LOCAL_CTX="31" if window else "0")
    env.setdefault("QB_LOCAL_DENSE_STEPS", "1")
    notes = []
    if (width, height) == TESTED_SIZE:
        env.update(QB_VAE_LOCAL="1", QB_VAE_OUT="yuv420")  # decode, stitch and color conversion on the chips
    else:
        env.update(QB_VAE_LOCAL="0", QB_VAE_OUT="uint8")  # the older decode path, stitched on the host
        notes.append("size other than 640x384: untested with these settings; using the older decode path (stitched on the host)")
    if (width, height) == TESTED_SIZE and not a.image:
        env.update(QB_CORESIDENT="1", QB_TE8="1")  # all weights stay on the chips between clips
    else:
        env.update(QB_CORESIDENT="0", QB_TE8="0")  # stages swap in and out: slower, but leaves room for the start picture
        notes.append("start picture or other size: weights are swapped per stage (slower)")
    env["QB_BED"] = "1" if a.bed else "0"
    if not a.voice and frames > NATIVE_MAX:
        notes.append("no --voice at 30 s: the model's own speech garbles past 15 s (62 percent of words kept in our test)")

    cases = []
    for t in range(a.takes):
        c = {"id": f"take{t + 1}", "prompt": prompt, "width": width, "height": height, "num_frames": frames, "steps": points,
             "seed": a.seed + t, "repeats": 0}
        if a.image:
            c["image"] = str(Path(a.image).resolve())
        if a.bed:
            c["bed"] = a.bed
        cases.append(c)
    if a.voice:
        rows = out / "voice_rows.pt" if a.dry_run else prepare_voice(Path(a.voice), frames, out, kit)
        for c in cases:
            c["lock"] = str(rows)
        env["QB_AUDIO_LOCK"] = str(rows)  # qb_lock.py installs the lock only when this is set; the case's "lock" alone does nothing
    group = {"id": "make", "about": f"qb_make.py: {a.seconds} s, look {a.look}, {'own voice' if a.voice else 'model sound'}",
             "turbo": {"lora": str(Path(assets) / adapter), "video_shift": 6.0, "audio_shift": 3.0}, "cases": cases}
    case_file = out / "make_cases.json"
    case_file.write_text(json.dumps({"groups": [group]}, indent=1))

    shown = {k: env[k] for k in sorted(env) if k.startswith("QB_") and k not in ("QB_H3_HOME", "QB_H3_ASSETS", "QB_CHIP_LOCK")}
    print(f"[make] {a.takes} x {frames / FPS:.1f} s, {width}x{height}, look {a.look}, "
          f"{'full attention' if not window else 'neighbor window, full first step'}, "
          f"{'your voice track' + (' + sound bed' if a.bed else '') if a.voice else 'sound by the model'}")
    for n in notes:
        print(f"[make] note: {n}")
    print(f"[make] settings: {json.dumps(shown)}")
    if a.dry_run:
        print(f"[make] dry run: wrote {case_file}")
        return
    results = out / "results.json"
    if results.exists():  # the bench skips cases it already finished; a new request must not be skipped
        results.rename(out / f"results_{int(results.stat().st_mtime)}.json")
    rc = subprocess.run([sys.executable, str(kit / "qb_h3_bench.py"), str(case_file), "make", str(out)], env=env).returncode
    done = json.loads(results.read_text()) if results.exists() else {"rows": [], "errors": []}
    unlocked = [r["mp4"] for r in done["rows"] if a.voice and not r.get("audio_lock")]
    for r in done["rows"]:
        print(f"[make] {out / r['mp4']}: {r['video_seconds']:.1f} s clip made in {r['request_seconds']:.1f} s")
    if unlocked:
        print(f"[make] FAILED: --voice was given but these clips did not use it (the model made its own sound): {', '.join(unlocked)}")
        sys.exit(1)
    for e in done.get("errors", []):
        print(f"[make] {e['case']} FAILED: {e['error'][:300]}")
    sys.exit(rc or (1 if done.get("errors") or not done["rows"] else 0))


if __name__ == "__main__":
    main()
