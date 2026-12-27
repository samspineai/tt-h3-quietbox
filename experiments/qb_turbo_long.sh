#!/bin/bash
# QuietBox: Turbo 8-step speed test on the long clips (cases.json group "turbo_long").
# Starts after the 30 s run (qb_long30.sh) ends. Audio arena raised for the 30 s case. Takes the shared chip lock; stops (no card reset) if tt-smi does not see 4 chips.
# Log: qb_h3/queue.log
K=${QB_H3_HOME:?set QB_H3_HOME to the kit folder}
LOG=$K/queue.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
W=$(cat $K/qb_long30.pid 2>/dev/null)
say "turbo_long: waiting for the 30 s run (pid $W)"
while [ -n "$W" ] && kill -0 $W 2>/dev/null; do sleep 15; done
exec 9>${QB_CHIP_LOCK:-/tmp/tt_chips.lock}
flock 9
say "turbo_long: have chip lock"
cd $TT_METAL_HOME || exit 1
source python_env/bin/activate
export TT_METAL_HOME=$TT_METAL_HOME PYTHONPATH=$TT_METAL_HOME TT_DIT_CACHE_DIR=${TT_DIT_CACHE_DIR:-$HOME/tt_dit_cache} QB_KEEP_CANVAS=1 QB_MAX_FRAMES=736 QB_AUDIO_ROWS=2464
chips_ok() { timeout 60 tt-smi -s --snapshot_no_tty 2>/dev/null | python3 -c 'import sys,json; r=sys.stdin.read(); d=json.loads(r[r.index("{"):]); sys.exit(0 if len(d["device_info"])==4 else 1)'; }
chips_ok || { say "STOP before turbo_long: tt-smi does not see 4 healthy chips. Not resetting; needs a look."; exit 1; }
mkdir -p $K/runs/turbo_long
python3 $K/qb_power.py $K/runs/turbo_long/power.jsonl 9>&- &
PW=$!
say "GROUP turbo_long START"
timeout 3600 python3 $K/qb_h3_bench.py $K/cases.json turbo_long $K/runs/turbo_long >> $K/runs/turbo_long.log 2>&1
rc=$?
kill $PW 2>/dev/null
say "GROUP turbo_long EXIT=$rc rows=$(python3 -c "import json;d=json.load(open('$K/runs/turbo_long/results.json'));print(len(d['rows']),'errors',len(d['errors']))" 2>/dev/null)"
say "TURBO_LONG_DONE"
