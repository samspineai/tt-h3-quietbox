#!/bin/bash
# QuietBox 12-18: DEFAULT fast 30 s H3 (since 12-18): Turbo v1.3 (3 of its 4 steps since 12-20), full attention on step 1 then +-31 window (qb_local defaults),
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
# 12-20 DEFAULT: the weights stay on the chips between clips (text model in 8-bit so it all
# fits, peak 30.4 of 34.2 GB per chip) and 3 steps on the adapter's trained noise levels (1, 0.947, 0.667) replace 4:
# 41.4 s per 30 s clip on the 6 test scenes (was 56-57 s), picture about the same. Old behaviour: QB_CORESIDENT=0 QB_TE8=0 QB_SIGMA_IDX=
# Clips much longer than 30 s may not fit with everything loaded (then set QB_CORESIDENT=0).
export QB_CORESIDENT=${QB_CORESIDENT-1} QB_TE8=${QB_TE8-1} QB_SIGMA_IDX=${QB_SIGMA_IDX-0,1,3}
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
# 12-20 frame skipping, round 2 on one scene (pirates): (1) my code path with rows left in place = is it the plain model
# bit for bit? (2) which choice keeps the picture: skip in the middle step only, in the first step only, every 2nd frame,
# or more plain layers; (3) a plain run that measures how well layer updates can be rebuilt from every n-th frame.
D="QB_AUDIO_LOCK=$QB_H3_HOME/lock/fun30/pirates_rows.pt QB_CASES=fx-pirates"
run fixed6 eq_id $D QB_LOCAL_CHUNK=0 QB_FIS=1 QB_FIS_DENSE_LAST=0 QB_FIS_IDENTITY=1
run fixed6 fis3_s1 $D QB_FIS=3 QB_FIS_STEPS=1
run fixed6 fis3_s0 $D QB_FIS=3 QB_FIS_STEPS=0
run fixed6 fis2 $D QB_FIS=2
run fixed6 fis3_h5t10 $D QB_FIS=3 QB_FIS_HEAD=5 QB_FIS_TAIL=10
run fixed6 fis_probe $D QB_FIS_PROBE=1
say "FIS2_DONE"
