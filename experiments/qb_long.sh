#!/bin/bash
# QuietBox: H3 14.4 s clips (cases.json group "long") once the sheet chip jobs (after_wan.sh, pid 127517) end.
# Takes the shared chip lock; stops (no card reset) if tt-smi does not see 4 chips. Log: qb_h3/queue.log
K=${QB_H3_HOME:?set QB_H3_HOME to the kit folder}
LOG=$K/queue.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
say "long: waiting for the sheet chip jobs"
while kill -0 127517 2>/dev/null; do sleep 20; done
exec 9>${QB_CHIP_LOCK:-/tmp/tt_chips.lock}
flock 9
say "long: have chip lock"
cd $TT_METAL_HOME || exit 1
source python_env/bin/activate
export TT_METAL_HOME=$TT_METAL_HOME PYTHONPATH=$TT_METAL_HOME TT_DIT_CACHE_DIR=${TT_DIT_CACHE_DIR:-$HOME/tt_dit_cache} QB_KEEP_CANVAS=1
chips_ok() { timeout 60 tt-smi -s --snapshot_no_tty 2>/dev/null | python3 -c 'import sys,json; r=sys.stdin.read(); d=json.loads(r[r.index("{"):]); sys.exit(0 if len(d["device_info"])==4 else 1)'; }
chips_ok || { say "STOP before long: tt-smi does not see 4 healthy chips. Not resetting; needs a look."; exit 1; }
mkdir -p $K/runs/long
python3 $K/qb_power.py $K/runs/long/power.jsonl 9>&- &
PW=$!
say "GROUP long START"
timeout 14400 python3 $K/qb_h3_bench.py $K/cases.json long $K/runs/long >> $K/runs/long.log 2>&1
rc=$?
kill $PW 2>/dev/null
say "GROUP long EXIT=$rc rows=$(python3 -c "import json;d=json.load(open('$K/runs/long/results.json'));print(len(d['rows']),'errors',len(d['errors']))" 2>/dev/null)"
say "LONG_DONE"
