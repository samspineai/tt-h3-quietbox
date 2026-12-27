#!/usr/bin/env python3
"""12-21: add the two 3 minute scenes to cases.json as chained groups (clip n starts on the last frame of clip n-1).
Groups scene_<pir|chef>_<t4|t8|full>: same prompts, voice tracks and seeds, three step settings.
usage: mk_cases.py <cases.json>   (run next to scenes.json and the *_prompt.txt / *_bed.txt files)"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
A = "${QB_H3_ASSETS}/"
MODES = {
    "t4": ({"lora": A + "minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors", "video_shift": 6.0, "audio_shift": 3.0}, 5),
    "t8": ({"lora": A + "minimax_h3_fl2v_turbo_8step_v1.0_768p_bf16.safetensors", "video_shift": 6.0, "audio_shift": 3.0}, 9),
    "full": (None, 50),
}
p = Path(sys.argv[1])
d = json.loads(p.read_text())
d["groups"] = [g for g in d["groups"] if not g["id"].startswith("scene_")]
index = json.loads((HERE / "scenes.json").read_text())
for sid, title in (("pir", "pirate duel"), ("chef", "robot chef")):
    for mode, (turbo, steps) in MODES.items():
        cases = []
        for r in (x for x in index if x["scene"] == sid):
            c = {"id": r["id"], "width": 640, "height": 384, "num_frames": 736, "steps": steps, "seed": r["seed"], "repeats": 0,
                 "lock": f"${QB_H3_HOME}/lock/scene3/{r['id']}_rows.pt", "prompt": (HERE / f"{r['id']}_prompt.txt").read_text(),
                 "bed": (HERE / f"{r['id']}_bed.txt").read_text(), "bed_seed": r["bed_seed"]}
            if r["n"] > 1:
                c["image_from"] = f"{sid}{r['n'] - 1}"
            cases.append(c)
        d["groups"].append({"id": f"scene_{sid}_{mode}",
                            "about": f"12-21: {title}, 6 clips of 30.7 s chained end to start (case image_from + QB_SAVE_LAST=1), step setting {mode}. Built by tools/mk_cases.py.",
                            "turbo": turbo, "cases": cases})
p.write_text(json.dumps(d, indent=1, ensure_ascii=False))
print("groups", len(d["groups"]), [g["id"] for g in d["groups"] if g["id"].startswith("scene_")])
