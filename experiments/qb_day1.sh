#!/bin/bash
# QuietBox 12-18: day-1 test of the TT-native report: per-op time breakdown of a 30 s 640x384 H3 Turbo
# request, with 1 chip-to-chip link (our preset) and then 2 (the QuietBox 2 link map has 2 per chip pair).
# Shared chip lock; stops (no card reset) if tt-smi does not see 4 chips.
K=${QB_H3_HOME:?set QB_H3_HOME to the kit folder}
LOG=$K/queue.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
exec 9>${QB_CHIP_LOCK:-/tmp/tt_chips.lock}
flock 9
say "day1: have chip lock"
cd $TT_METAL_HOME || exit 1
source python_env/bin/activate
export TT_METAL_HOME=$TT_METAL_HOME PYTHONPATH=$TT_METAL_HOME TT_DIT_CACHE_DIR=${TT_DIT_CACHE_DIR:-$HOME/tt_dit_cache} QB_KEEP_CANVAS=1 QB_MAX_FRAMES=736 QB_AUDIO_ROWS=2464
export QB_QUANT=w8 QB_LOCAL_CHUNK=31 QB_LOCAL_CTX=31 TT_METAL_OPERATION_TIMEOUT_SECONDS=300
LOCK=$K/lock/teddy15_rows.pt,$K/lock/teddy30_rows.pt
chips_ok() { timeout 60 tt-smi -s --snapshot_no_tty 2>/dev/null | python3 -c 'import sys,json; r=sys.stdin.read(); d=json.loads(r[r.index("{"):]); sys.exit(0 if len(d["device_info"])==4 else 1)'; }
python3 $K/qb_power.py $K/runs/day1_power.jsonl 9>&- &
PW=$!
trap 'kill $PW 2>/dev/null' EXIT
run() {  # run <group> <out dir> <env...>
  local grp=$1 out=$2; shift 2
  chips_ok || { say "STOP before day1 $out: tt-smi does not see 4 healthy chips. Not resetting; needs a look."; exit 1; }
  mkdir -p $K/runs/$out
  say "day1 $out START ($grp $*)"
  env "$@" timeout 3600 python3 $K/qb_h3_bench.py $K/cases.json $grp $K/runs/$out >> $K/runs/$out.log 2>&1
  local rc=$?
  say "day1 $out EXIT=$rc rows=$(python3 -c "import json;d=json.load(open('$K/runs/$out/results.json'));print(len(d['rows']),'errors',len(d['errors']))" 2>/dev/null)"
}
run prof640 day1_l1 QB_AUDIO_LOCK=$LOCK QB_PROF_REP=2
run prof640 day1_l2 QB_AUDIO_LOCK=$LOCK QB_PROF_REP=2 QB_LINKS=2
say "DAY1_DONE"
