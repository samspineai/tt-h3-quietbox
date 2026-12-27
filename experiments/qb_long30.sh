#!/bin/bash
# QuietBox: one 30.7 s H3 clip (cases.json group "long30", 736 frames), past the 15 s limit.
# 12-17 try 2: audio arena raised to 2464 rows (30.7 s needs 2454; the 15 s default is 1216). Takes the shared chip lock; stops (no card reset) if tt-smi does not see 4 chips.
# Log: qb_h3/queue.log
K=${QB_H3_HOME:?set QB_H3_HOME to the kit folder}
LOG=$K/queue.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
exec 9>${QB_CHIP_LOCK:-/tmp/tt_chips.lock}
flock 9
say "long30: have chip lock"
cd $TT_METAL_HOME || exit 1
source python_env/bin/activate
export TT_METAL_HOME=$TT_METAL_HOME PYTHONPATH=$TT_METAL_HOME TT_DIT_CACHE_DIR=${TT_DIT_CACHE_DIR:-$HOME/tt_dit_cache} QB_KEEP_CANVAS=1 QB_MAX_FRAMES=736 QB_AUDIO_ROWS=2464
chips_ok() { timeout 60 tt-smi -s --snapshot_no_tty 2>/dev/null | python3 -c 'import sys,json; r=sys.stdin.read(); d=json.loads(r[r.index("{"):]); sys.exit(0 if len(d["device_info"])==4 else 1)'; }
chips_ok || { say "STOP before long30: tt-smi does not see 4 healthy chips. Not resetting; needs a look."; exit 1; }
mkdir -p $K/runs/long30
python3 $K/qb_power.py $K/runs/long30/power.jsonl 9>&- &
PW=$!
say "GROUP long30 START"
timeout 5400 python3 $K/qb_h3_bench.py $K/cases.json long30 $K/runs/long30 >> $K/runs/long30.log 2>&1
rc=$?
kill $PW 2>/dev/null
say "GROUP long30 EXIT=$rc rows=$(python3 -c "import json;d=json.load(open('$K/runs/long30/results.json'));print(len(d['rows']),'errors',len(d['errors']))" 2>/dev/null)"
say "LONG30_DONE"
