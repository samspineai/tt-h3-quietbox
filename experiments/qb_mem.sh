#!/bin/bash
# (copy of qb_fast30.sh) QuietBox 12-18: DEFAULT fast 30 s H3 (since 12-18): 4-step Turbo v1.3, full attention on step 1 then +-31 window (qb_local defaults),
# 8-bit, 2 links (bench default), per-case Kokoro voice lock (case "lock"). Usage: qb_fast30.sh <group> <out dir>
# Shared chip lock; stops (no card reset) if tt-smi does not see 4 chips.
K=${QB_H3_HOME:?set QB_H3_HOME to the kit folder}
LOG=$K/queue.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
exec 9>${QB_CHIP_LOCK:-/tmp/tt_chips.lock}
flock 9
say "fast30: have chip lock"
cd $TT_METAL_HOME || exit 1
source python_env/bin/activate
export TT_METAL_HOME=$TT_METAL_HOME PYTHONPATH=$TT_METAL_HOME TT_DIT_CACHE_DIR=${TT_DIT_CACHE_DIR:-$HOME/tt_dit_cache} QB_KEEP_CANVAS=1 QB_MAX_FRAMES=736 QB_AUDIO_ROWS=2464
export QB_QUANT=w8 QB_LOCAL_CHUNK=31 QB_LOCAL_CTX=31 TT_METAL_OPERATION_TIMEOUT_SECONDS=300
# 12-19 DEFAULT: the decoder finishes on the chips (each chip decodes + stitches one time slice, colour on chip);
# about 4 s faster per 30 s clip, same pictures. Override with QB_VAE_LOCAL=0 QB_VAE_OUT= for the old CPU stitch.
export QB_VAE_OUT=${QB_VAE_OUT-yuv420} QB_VAE_LOCAL=${QB_VAE_LOCAL-1}
chips_ok() { timeout 60 tt-smi -s --snapshot_no_tty 2>/dev/null | python3 -c 'import sys,json; r=sys.stdin.read(); d=json.loads(r[r.index("{"):]); sys.exit(0 if len(d["device_info"])==4 else 1)'; }
python3 $K/qb_power.py $K/runs/fast30_power.jsonl 9>&- &
PW=$!
trap 'kill $PW 2>/dev/null' EXIT
run() {  # run <group> <out dir> <env...>
  local grp=$1 out=$2; shift 2
  chips_ok || { say "STOP before fast30 $out: tt-smi does not see 4 healthy chips. Not resetting; needs a look."; exit 1; }
  mkdir -p $K/runs/$out
  say "fast30 $out START ($grp $*)"
  env "$@" timeout 7200 python3 $K/qb_h3_bench.py $K/cases.json $grp $K/runs/$out >> $K/runs/$out.log 2>&1
  local rc=$?
  say "fast30 $out EXIT=$rc rows=$(python3 -c "import json;d=json.load(open('$K/runs/$out/results.json'));print(len(d['rows']),'errors',len(d['errors']))" 2>/dev/null)"
}
# 12-20 test 3: cheaper first step (window + thin whole-clip memory instead of full attention). Check the memory cut first.
python3 $K/qb_memcheck.py > $K/runs/memcheck.log 2>&1 9>&-
rc=$?; say "memcheck EXIT=$rc $(grep "memcheck: out" $K/runs/memcheck.log | cut -c1-120)"
if [ $rc -ne 0 ]; then say "MEM_DONE (memcheck failed, no runs)"; exit 1; fi
D="QB_AUDIO_LOCK=$QB_H3_HOME/lock/fun30/pirates_rows.pt QB_CASES=fx-teddy,fx-pirates,fx-spacecat"
run fixed6 mem_d0 $D QB_LOCAL_DENSE_STEPS=0
run fixed6 mem_s4c31 $D QB_LOCAL_MEM_STRIDE=4 QB_LOCAL_MEM_CTX=31
run fixed6 mem_s4c8 $D QB_LOCAL_MEM_STRIDE=4 QB_LOCAL_MEM_CTX=8
run fixed6 mem_s8c8 $D QB_LOCAL_MEM_STRIDE=8 QB_LOCAL_MEM_CTX=8
say "MEM_DONE"
