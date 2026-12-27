#!/bin/bash
# QuietBox 12-21: chain test. Clip 2 starts on the last frame of the
# default pirates clip (runs/f6_snd), clip 3 on the last frame of clip 2, clip 4 on the last frame of clip 3.
# Default fast setting (qb_fast30.sh values: 3 steps, weights resident, sound bed). One process per clip, because the
# next clip's start picture only exists once the clip before it is written.
# Shared chip lock (waits behind any running test); stops (no card reset) if tt-smi does not see 4 chips.
K=${QB_H3_HOME:?set QB_H3_HOME to the kit folder}
LOG=$K/queue.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
exec 9>${QB_CHIP_LOCK:-/tmp/tt_chips.lock}
flock 9
say "chain1221: have chip lock"
cd $TT_METAL_HOME || exit 1
source python_env/bin/activate
export TT_METAL_HOME=$TT_METAL_HOME PYTHONPATH=$TT_METAL_HOME TT_DIT_CACHE_DIR=${TT_DIT_CACHE_DIR:-$HOME/tt_dit_cache} QB_KEEP_CANVAS=1 QB_MAX_FRAMES=736 QB_AUDIO_ROWS=2464
export QB_QUANT=w8 QB_LOCAL_CHUNK=31 QB_LOCAL_CTX=31 TT_METAL_OPERATION_TIMEOUT_SECONDS=300
export QB_VAE_OUT=yuv420 QB_VAE_LOCAL=1 QB_CORESIDENT=1 QB_TE8=1 QB_SIGMA_IDX=0,1,3 QB_BED=1
export QB_AUDIO_LOCK=$QB_H3_HOME/lock/fun30/pirates_rows.pt
chips_ok() { timeout 60 tt-smi -s --snapshot_no_tty 2>/dev/null | python3 -c 'import sys,json; r=sys.stdin.read(); d=json.loads(r[r.index("{"):]); sys.exit(0 if len(d["device_info"])==4 else 1)'; }
last() { ffmpeg -v error -y -sseof -0.5 -i "$1" -update 1 "$2" 9>&-; }  # the clip's last frame
OUT=${1:-chain1}
mkdir -p $K/chain $K/runs/$OUT
last $K/runs/f6_snd/fx-pirates-0.mp4 $K/chain/pirates_k1.png || { say "chain1221 STOP: no start frame"; exit 1; }
for i in 2 3 4; do
  chips_ok || { say "STOP before chain1221 clip $i: tt-smi does not see 4 healthy chips. Not resetting; needs a look."; exit 1; }
  say "chain1221 $OUT clip $i START"
  QB_CASES=ch-pirates-$i timeout 3600 python3 $K/qb_h3_bench.py $K/cases.json chain1221 $K/runs/$OUT >> $K/runs/$OUT.log 2>&1
  say "chain1221 $OUT clip $i EXIT=$? rows=$(python3 -c "import json;d=json.load(open('$K/runs/$OUT/results.json'));print(len(d['rows']),'errors',len(d['errors']))" 2>/dev/null)"
  [ -s $K/runs/$OUT/ch-pirates-$i-0.mp4 ] || { say "chain1221 STOP: clip $i was not written"; break; }
  last $K/runs/$OUT/ch-pirates-$i-0.mp4 $K/chain/pirates_k$i.png
done
say "CHAIN1221_DONE"
