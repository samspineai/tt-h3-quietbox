#!/bin/bash
# QuietBox: audio-locked teddy: Kokoro track held as H3's soundtrack. 15 s Turbo (mechanics check),
# then 30 s Turbo, then 30 s full. Waits for the 8-bit run. Shared chip lock; stops (no card reset) if tt-smi does
# not see 4 chips.
K=${QB_H3_HOME:?set QB_H3_HOME to the kit folder}
LOG=$K/queue.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
W=$(cat $K/qb_q8.pid 2>/dev/null)
say "lock: waiting for the 8-bit run (pid $W)"
while [ -n "$W" ] && kill -0 $W 2>/dev/null; do sleep 15; done
exec 9>${QB_CHIP_LOCK:-/tmp/tt_chips.lock}
flock 9
say "lock: have chip lock"
cd $TT_METAL_HOME || exit 1
source python_env/bin/activate
export TT_METAL_HOME=$TT_METAL_HOME PYTHONPATH=$TT_METAL_HOME TT_DIT_CACHE_DIR=${TT_DIT_CACHE_DIR:-$HOME/tt_dit_cache} QB_KEEP_CANVAS=1 QB_MAX_FRAMES=736 QB_AUDIO_ROWS=2464
export QB_AUDIO_LOCK=$K/lock/teddy15_rows.pt,$K/lock/teddy30_rows.pt
chips_ok() { timeout 60 tt-smi -s --snapshot_no_tty 2>/dev/null | python3 -c 'import sys,json; r=sys.stdin.read(); d=json.loads(r[r.index("{"):]); sys.exit(0 if len(d["device_info"])==4 else 1)'; }
python3 $K/qb_power.py $K/runs/lock_power.jsonl 9>&- &
PW=$!
trap 'kill $PW 2>/dev/null' EXIT
run() {  # run <group> <out dir> <env...>
  local grp=$1 out=$2; shift 2
  chips_ok || { say "STOP before lock $out: tt-smi does not see 4 healthy chips. Not resetting; needs a look."; exit 1; }
  mkdir -p $K/runs/$out
  say "lock $out START ($grp $*)"
  env "$@" timeout 3600 python3 $K/qb_h3_bench.py $K/cases.json $grp $K/runs/$out >> $K/runs/$out.log 2>&1
  local rc=$?
  say "lock $out EXIT=$rc rows=$(python3 -c "import json;d=json.load(open('$K/runs/$out/results.json'));print(len(d['rows']),'errors',len(d['errors']))" 2>/dev/null)"
}
run lock_turbo lock_turbo QB_CASES=lock15-turbo-teddy
grep -q '"lock15-turbo-teddy"' $K/runs/lock_turbo/results.json 2>/dev/null && python3 -c "import json,sys;d=json.load(open('$K/runs/lock_turbo/results.json'));sys.exit(0 if d['rows'] else 1)" || { say "STOP lock: the 15 s check failed, not running 30 s"; exit 1; }
run lock_turbo lock_turbo QB_CASES=lock30-turbo-teddy
run lock_full lock_full
say "LOCK_DONE"
