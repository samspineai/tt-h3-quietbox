#!/bin/bash
# QuietBox 12-22: the 8-step look for less time. Same 6 scenes, seeds and voice tracks as
# runs/st8 (8-step adapter, 92.8 s per 30 s clip, the look the steps test liked) and runs/f6_ctl (default, 41.1 s).
# Picture only (QB_BED=0: the sound bed does not change the picture).
# The 8-step adapter's noise grid (shift 6): idx 0..7 = 1, .977, .947, .909, .857, .783, .667, .462 (then 0).
#   c8_s6 = 6 of the 8 levels (drop .977 and .909; first forward covers 1 -> .947, so full attention on 1 forward)
#   c8_s5 = 5 of 8 (1, .947, .857, .667, .462)
#   c8_s4 = 4 of 8 (1, .947, .783, .462): is it the adapter or the number of steps?
#   c8_f2 = all 8 steps, frame skipping (every 3rd frame, first 2 + last 10 layers plain) in the 2 full-attention steps
#   c8_f4 = all 8 steps, frame skipping in the first 4 steps (2 full attention + 2 windowed)
# usage: qb_c8_1222.sh [arm ...]   (default: all five, in this order). Shared chip lock; stops (no card reset) if
# tt-smi does not see 4 chips.
K=${QB_H3_HOME:?set QB_H3_HOME to the kit folder}
LOG=$K/queue.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
exec 9>${QB_CHIP_LOCK:-/tmp/tt_chips.lock}
flock 9
say "c8_1222: have chip lock (arms: ${*:-all})"
cd $TT_METAL_HOME || exit 1
source python_env/bin/activate
export TT_METAL_HOME=$TT_METAL_HOME PYTHONPATH=$TT_METAL_HOME TT_DIT_CACHE_DIR=${TT_DIT_CACHE_DIR:-$HOME/tt_dit_cache} QB_KEEP_CANVAS=1 QB_MAX_FRAMES=736 QB_AUDIO_ROWS=2464
export QB_QUANT=w8 QB_LOCAL_CHUNK=31 QB_LOCAL_CTX=31 TT_METAL_OPERATION_TIMEOUT_SECONDS=300
export QB_VAE_OUT=yuv420 QB_VAE_LOCAL=1 QB_BED=${QB_BED:-0} QB_CORESIDENT=1 QB_TE8=1
export QB_AUDIO_LOCK=$QB_H3_HOME/lock/fun30/pirates_rows.pt
chips_ok() { timeout 60 tt-smi -s --snapshot_no_tty 2>/dev/null | python3 -c 'import sys,json; r=sys.stdin.read(); d=json.loads(r[r.index("{"):]); sys.exit(0 if len(d["device_info"])==4 else 1)'; }
python3 $K/qb_power.py $K/runs/c8_1222_power.jsonl 9>&- &
PW=$!
trap 'kill $PW 2>/dev/null' EXIT
run() {  # run <group> <out dir> <env...>
  local grp=$1 out=$2; shift 2
  chips_ok || { say "STOP before c8_1222 $out: tt-smi does not see 4 healthy chips. Not resetting; needs a look."; exit 1; }
  mkdir -p $K/runs/$out
  say "c8_1222 $out START ($grp $*)"
  env "$@" timeout 5400 python3 $K/qb_h3_bench.py $K/cases.json $grp $K/runs/$out >> $K/runs/$out.log 2>&1
  local rc=$?
  say "c8_1222 $out EXIT=$rc rows=$(python3 -c "import json;d=json.load(open('$K/runs/$out/results.json'));print(len(d['rows']),'errors',len(d['errors']))" 2>/dev/null)"
}
FIS="QB_FIS=3 QB_FIS_TAIL=10"
arm() {
  case $1 in
    c8_s6) run steps8 c8_s6 QB_SIGMA_IDX=0,2,4,5,6,7 QB_LOCAL_DENSE_STEPS=1 ;;
    c8_s5) run steps8 c8_s5 QB_SIGMA_IDX=0,2,4,6,7 QB_LOCAL_DENSE_STEPS=1 ;;
    c8_s4) run steps8 c8_s4 QB_SIGMA_IDX=0,2,5,7 QB_LOCAL_DENSE_STEPS=1 ;;
    c8_f2) run steps8 c8_f2 QB_SIGMA_IDX= QB_LOCAL_DENSE_STEPS=2 $FIS QB_FIS_STEPS=0,1 ;;
    c8_f4) run steps8 c8_f4 QB_SIGMA_IDX= QB_LOCAL_DENSE_STEPS=2 $FIS QB_FIS_STEPS=0,1,2,3 ;;
    # round 2 (12-22): combinations, set after looking at round 1
    c8_s6f) run steps8 c8_s6f QB_SIGMA_IDX=0,2,4,5,6,7 QB_LOCAL_DENSE_STEPS=1 $FIS QB_FIS_STEPS=0 ;;
    c8_s5f) run steps8 c8_s5f QB_SIGMA_IDX=0,2,4,6,7 QB_LOCAL_DENSE_STEPS=1 $FIS QB_FIS_STEPS=0 ;;
    c8_s4f) run steps8 c8_s4f QB_SIGMA_IDX=0,2,5,7 QB_LOCAL_DENSE_STEPS=1 $FIS QB_FIS_STEPS=0 ;;
    # round 2: 3 of the 8 levels (c8_s3 = the default's own levels 1, .947, .667; c8_s3b = 1, .909, .462), and the
    # doubled-character check on new starting noises (group c8seeds: pirates + rooftop x 3 seeds)
    c8_s3) run steps8 c8_s3 QB_SIGMA_IDX=0,2,6 QB_LOCAL_DENSE_STEPS=1 ;;
    c8_s3b) run steps8 c8_s3b QB_SIGMA_IDX=0,3,7 QB_LOCAL_DENSE_STEPS=1 ;;
    sd_s4) run c8seeds sd_s4 QB_SIGMA_IDX=0,2,5,7 QB_LOCAL_DENSE_STEPS=1 ;;
    sd_s3) run c8seeds sd_s3 QB_SIGMA_IDX=0,2,6 QB_LOCAL_DENSE_STEPS=1 ;;
    sd_st8) run c8seeds sd_st8 QB_SIGMA_IDX= QB_LOCAL_DENSE_STEPS=2 ;;
    *) say "c8_1222: unknown arm $1" ;;
  esac
}
for a in ${@:-c8_s6 c8_f2 c8_s5 c8_s4 c8_f4}; do arm $a; done
say "C8_1222_DONE (${*:-all})"
