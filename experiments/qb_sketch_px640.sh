#!/bin/bash
# QuietBox 12-18: H3 sketch small, finish big with the enlarge done on frames (decode, bicubic, re-encode), landscape
# 640x384 then 896x512, same 30 s own-voice teddy. 640x384 rerun (sketch padded to one decoder tile). Waits for qb_sketch_px.sh on the chip lock.
# Shared chip lock; stops (no card reset) if tt-smi does not see 4 chips.
K=${QB_H3_HOME:?set QB_H3_HOME to the kit folder}
LOG=$K/queue.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
exec 9>${QB_CHIP_LOCK:-/tmp/tt_chips.lock}
flock 9
say "sketch_px640: have chip lock"
cd $TT_METAL_HOME || exit 1
source python_env/bin/activate
export TT_METAL_HOME=$TT_METAL_HOME PYTHONPATH=$TT_METAL_HOME TT_DIT_CACHE_DIR=${TT_DIT_CACHE_DIR:-$HOME/tt_dit_cache} QB_KEEP_CANVAS=1 QB_MAX_FRAMES=736 QB_AUDIO_ROWS=2464
export QB_QUANT=w8 QB_LOCAL_CHUNK=31 QB_LOCAL_CTX=31
LOCK=$K/lock/teddy15_rows.pt,$K/lock/teddy30_rows.pt
chips_ok() { timeout 60 tt-smi -s --snapshot_no_tty 2>/dev/null | python3 -c 'import sys,json; r=sys.stdin.read(); d=json.loads(r[r.index("{"):]); sys.exit(0 if len(d["device_info"])==4 else 1)'; }
python3 $K/qb_power.py $K/runs/sketch_px640_power.jsonl 9>&- &
PW=$!
trap 'kill $PW 2>/dev/null' EXIT
run() {  # run <group> <out dir> <env...>
  local grp=$1 out=$2; shift 2
  chips_ok || { say "STOP before sketch $out: tt-smi does not see 4 healthy chips. Not resetting; needs a look."; exit 1; }
  mkdir -p $K/runs/$out
  say "sketch $out START ($grp $*)"
  env "$@" timeout 3600 python3 $K/qb_h3_bench.py $K/cases.json $grp $K/runs/$out >> $K/runs/$out.log 2>&1
  local rc=$?
  say "sketch $out EXIT=$rc rows=$(python3 -c "import json;d=json.load(open('$K/runs/$out/results.json'));print(len(d['rows']),'errors',len(d['errors']))" 2>/dev/null)"
}
run sketch_px640 sketch_px640 QB_AUDIO_LOCK=$LOCK QB_SKETCH_PIXEL=1
say "SKETCH_PX640_DONE"
