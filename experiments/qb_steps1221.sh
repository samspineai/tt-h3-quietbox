#!/bin/bash
# QuietBox 12-21: same 30.7 s scenes, seeds and voice
# tracks as the default (3 steps, runs/f6_ctl), with more denoising steps. Picture only (QB_BED=0: the sound bed does not
# change the picture). st4 = all 4 steps of the 4-step adapter; st8 = the 8-step adapter, full attention on its first 2
# steps (same noise range as step 1 of the 4-step one); stfull = the full model, 49 steps, full attention on every step.
# Shared chip lock; stops (no card reset) if tt-smi does not see 4 chips.
K=${QB_H3_HOME:?set QB_H3_HOME to the kit folder}
LOG=$K/queue.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
exec 9>${QB_CHIP_LOCK:-/tmp/tt_chips.lock}
flock 9
say "steps1221: have chip lock"
cd $TT_METAL_HOME || exit 1
source python_env/bin/activate
export TT_METAL_HOME=$TT_METAL_HOME PYTHONPATH=$TT_METAL_HOME TT_DIT_CACHE_DIR=${TT_DIT_CACHE_DIR:-$HOME/tt_dit_cache} QB_KEEP_CANVAS=1 QB_MAX_FRAMES=736 QB_AUDIO_ROWS=2464
export QB_QUANT=w8 QB_LOCAL_CHUNK=31 QB_LOCAL_CTX=31 TT_METAL_OPERATION_TIMEOUT_SECONDS=300
export QB_VAE_OUT=yuv420 QB_VAE_LOCAL=1 QB_BED=0
chips_ok() { timeout 60 tt-smi -s --snapshot_no_tty 2>/dev/null | python3 -c 'import sys,json; r=sys.stdin.read(); d=json.loads(r[r.index("{"):]); sys.exit(0 if len(d["device_info"])==4 else 1)'; }
python3 $K/qb_power.py $K/runs/steps1221_power.jsonl 9>&- &
PW=$!
trap 'kill $PW 2>/dev/null' EXIT
run() {  # run <group> <out dir> <env...>
  local grp=$1 out=$2; shift 2
  chips_ok || { say "STOP before steps1221 $out: tt-smi does not see 4 healthy chips. Not resetting; needs a look."; exit 1; }
  mkdir -p $K/runs/$out
  say "steps1221 $out START ($grp $*)"
  env "$@" timeout 7200 python3 $K/qb_h3_bench.py $K/cases.json $grp $K/runs/$out >> $K/runs/$out.log 2>&1
  local rc=$?
  say "steps1221 $out EXIT=$rc rows=$(python3 -c "import json;d=json.load(open('$K/runs/$out/results.json'));print(len(d['rows']),'errors',len(d['errors']))" 2>/dev/null)"
}
L="QB_AUDIO_LOCK=$QB_H3_HOME/lock/fun30/pirates_rows.pt"
run fixed6    st4    $L QB_CORESIDENT=1 QB_TE8=1 QB_SIGMA_IDX=
run steps8    st8    $L QB_CORESIDENT=1 QB_TE8=1 QB_SIGMA_IDX= QB_LOCAL_DENSE_STEPS=2
run stepsfull stfull $L QB_CORESIDENT=0 QB_TE8=0 QB_SIGMA_IDX= QB_LOCAL_DENSE_STEPS=99
say "STEPS1221_DONE"
