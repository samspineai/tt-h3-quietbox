#!/bin/bash
# QuietBox 12-21:
# each scene = 6 clips of 30.7 s in ONE process, clip n starting on the last frame of clip n-1 (lossless, QB_SAVE_LAST=1),
# our voice track locked per clip, sound bed on. usage: qb_scene1221.sh <t4|t8|t8d|full> [scenes, default "pir chef"]
#   t4   = default fast setting (4-step adapter, 3 of its steps)      t8 = 8-step adapter, full attention on its first 2 steps
#   full = full model, 49 steps, full attention on the first 12 (same noise range), weights not kept resident
# A rerun continues a chain where it stopped (finished clips and their last frames stay in the run folder).
# Shared chip lock; stops (no card reset) if tt-smi does not see 4 chips.
MODE=${1:-t8}; SCENES=${2:-pir chef}
K=${QB_H3_HOME:?set QB_H3_HOME to the kit folder}
LOG=$K/queue.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
exec 9>${QB_CHIP_LOCK:-/tmp/tt_chips.lock}
flock 9
say "scene1221 $MODE: have chip lock"
cd $TT_METAL_HOME || exit 1
source python_env/bin/activate
export TT_METAL_HOME=$TT_METAL_HOME PYTHONPATH=$TT_METAL_HOME TT_DIT_CACHE_DIR=${TT_DIT_CACHE_DIR:-$HOME/tt_dit_cache} QB_KEEP_CANVAS=1 QB_MAX_FRAMES=736 QB_AUDIO_ROWS=2464
export QB_QUANT=w8 QB_LOCAL_CHUNK=31 QB_LOCAL_CTX=31 TT_METAL_OPERATION_TIMEOUT_SECONDS=300
export QB_VAE_OUT=yuv420 QB_VAE_LOCAL=1 QB_BED=1 QB_SAVE_LAST=1 QB_CRF=17 QB_AUDIO_LOCK=$QB_H3_HOME/lock/scene3/pir1_rows.pt
case $MODE in
  t4)   export QB_CORESIDENT=1 QB_TE8=1 QB_SIGMA_IDX=0,1,3 ;;
  t8)   export QB_CORESIDENT=1 QB_TE8=1 QB_SIGMA_IDX= QB_LOCAL_DENSE_STEPS=2 ;;
  t8d)  export QB_CORESIDENT=0 QB_TE8=0 QB_SIGMA_IDX= QB_LOCAL_DENSE_STEPS=99 ;;  # 8 steps, full attention on every step (steadiest characters).
        # 12-21 16:23: with QB_CORESIDENT=1 a clip WITH a start picture ran out of chip memory at step 1 (198 MB wanted, 47 MB free),
        # so chained clips let the stages swap (stock eviction). QB_TE8=1 needs QB_CORESIDENT=1 (16:27: an evicted 8-bit text
        # encoder cannot reload from the bf16 cache: "dtype mismatch"), so both are off here; clip 1 of each scene was made resident.
  full) export QB_CORESIDENT=0 QB_TE8=0 QB_SIGMA_IDX= QB_LOCAL_DENSE_STEPS=12 ;;
  *) echo "mode?"; exit 2 ;;
esac
chips_ok() { timeout 60 tt-smi -s --snapshot_no_tty 2>/dev/null | python3 -c 'import sys,json; r=sys.stdin.read(); d=json.loads(r[r.index("{"):]); sys.exit(0 if len(d["device_info"])==4 else 1)'; }
python3 $K/qb_power.py $K/runs/scene1221_power.jsonl 9>&- &
PW=$!
trap 'kill $PW 2>/dev/null' EXIT
for s in $SCENES; do
  out=sc_${s}_$MODE
  grp=scene_${s}_${MODE%d}
  chips_ok || { say "STOP before scene1221 $out: tt-smi does not see 4 healthy chips. Not resetting; needs a look."; exit 1; }
  mkdir -p $K/runs/$out
  say "scene1221 $out START"
  timeout 14400 python3 $K/qb_h3_bench.py $K/cases.json $grp $K/runs/$out >> $K/runs/$out.log 2>&1
  say "scene1221 $out EXIT=$? rows=$(python3 -c "import json;d=json.load(open('$K/runs/$out/results.json'));print(len(d['rows']),'errors',len(d['errors']))" 2>/dev/null)"
done
say "SCENE1221_${MODE}_DONE"
