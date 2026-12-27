#!/usr/bin/env python3
"""Sample all 4 chips' telemetry with tt-smi about once a second into a jsonl file until killed.

Usage: qb_power.py <out.jsonl>
Each line: {"t": unix time, "chips": [{"power", "board_power", "temp", "aiclk"}, ...]}. Raw strings are kept
as floats; whether board_power is per chip or per board is sorted out in the report, not here.
"""
import json
import os
import subprocess
import sys
import time

OUT = sys.argv[1]
SMI = os.path.expanduser("~/.local/bin/tt-smi")


def num(v):
    try:
        return float(str(v).strip())
    except ValueError:
        return None


with open(OUT, "a") as f:
    while True:
        t = time.time()
        try:
            raw = subprocess.run([SMI, "-s", "--snapshot_no_tty"], capture_output=True, text=True, timeout=20).stdout
            snap = json.loads(raw[raw.index("{"):])
            chips = [
                {
                    "power": num(d["telemetry"].get("power")),
                    "board_power": num(d["telemetry"].get("board_power")),
                    "temp": num(d["telemetry"].get("asic_temperature")),
                    "aiclk": num(d["telemetry"].get("aiclk")),
                }
                for d in snap["device_info"]
            ]
            f.write(json.dumps({"t": t, "chips": chips}) + "\n")
        except Exception as exc:  # a missed sample is fine; keep sampling
            f.write(json.dumps({"t": t, "error": repr(exc)[:300]}) + "\n")
        f.flush()
        time.sleep(max(0.0, 1.0 - (time.time() - t)))
