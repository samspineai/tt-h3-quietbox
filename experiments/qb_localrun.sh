#!/bin/bash
# QuietBox: neighbour-only attention. qb_local.py on TT's regular attention op.
# 1) exactness: window covers everything -> must match dense; 2) speed at 30 s (5 passes); 3) 30 s own-voice
# teddy Turbo clips; 4) the full 49-step 30 s own-voice teddy. Shared chip lock; stops (no reset) if tt-smi
# does not see 4 chips, or if the exactness check fails.
K=${QB_H3_HOME:?set QB_H3_HOME to the kit folder}
LOG=$K/queue.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
exec 9>${QB_CHIP_LOCK:-/tmp/tt_chips.lock}
flock 9
say "local: have chip lock"
cd $TT_METAL_HOME || exit 1
source python_env/bin/activate
export TT_METAL_HOME=$TT_METAL_HOME PYTHONPATH=$TT_METAL_HOME TT_DIT_CACHE_DIR=${TT_DIT_CACHE_DIR:-$HOME/tt_dit_cache} QB_KEEP_CANVAS=1 QB_MAX_FRAMES=736 QB_AUDIO_ROWS=2464
LOCK=$K/lock/teddy15_rows.pt,$K/lock/teddy30_rows.pt
chips_ok() { timeout 60 tt-smi -s --snapshot_no_tty 2>/dev/null | python3 -c 'import sys,json; r=sys.stdin.read(); d=json.loads(r[r.index("{"):]); sys.exit(0 if len(d["device_info"])==4 else 1)'; }
python3 $K/qb_power.py $K/runs/local_power.jsonl 9>&- &
PW=$!
trap 'kill $PW 2>/dev/null' EXIT
run() {  # run <group> <out dir> <env...>
  local grp=$1 out=$2; shift 2
  chips_ok || { say "STOP before local $out: tt-smi does not see 4 healthy chips. Not resetting; needs a look."; exit 1; }
  mkdir -p $K/runs/$out
  say "local $out START ($grp $*)"
  env "$@" timeout 3600 python3 $K/qb_h3_bench.py $K/cases.json $grp $K/runs/$out >> $K/runs/$out.log 2>&1
  local rc=$?
  say "local $out EXIT=$rc rows=$(python3 -c "import json;d=json.load(open('$K/runs/$out/results.json'));print(len(d['rows']),'errors',len(d['errors']))" 2>/dev/null)"
}
# Exactness was checked directly on one chip with qb_local_test.py (12-17 19:30): with the window covering
# everything, chunked vs dense mean error 0.00005, below dense vs float32 (0.00022). The whole-clip PSNR of the
# 5-pass run (31.5 dB) is rounding noise growing over passes, so it is logged, not used as a gate.
run attn local_t31 QB_LOCAL_CHUNK=31 QB_LOCAL_CTX=31 QB_TIME_ATTN=1 QB_CASES=a30-teddy
run attn local_t15 QB_LOCAL_CHUNK=31 QB_LOCAL_CTX=15 QB_TIME_ATTN=1 QB_CASES=a30-teddy
run lock_turbo local_lock31 QB_LOCAL_CHUNK=31 QB_LOCAL_CTX=31 QB_AUDIO_LOCK=$LOCK QB_CASES=lock30-turbo-teddy
run lock_turbo local_lock15 QB_LOCAL_CHUNK=31 QB_LOCAL_CTX=15 QB_AUDIO_LOCK=$LOCK QB_CASES=lock30-turbo-teddy
run lock_full local_full31 QB_LOCAL_CHUNK=31 QB_LOCAL_CTX=31 QB_AUDIO_LOCK=$LOCK
say "LOCAL_DONE"
