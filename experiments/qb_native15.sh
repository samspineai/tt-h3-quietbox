#!/bin/bash
# QuietBox 12-28: 15.1 s clips with NO voice lock and NO sound bed, so H3 makes the voice and the room sound itself.
# Same fast recipe otherwise (4-step v1.3 adapter, 8-bit, weights resident, decoder on the chips). Group native15.
# usage: qb_native15.sh <variant> [<variant> ...]
#   full  = full attention, 3 of the adapter's 4 steps (what qb_make.sh uses up to 15 s)
#   win   = the 30 s neighbor window (full attention on step 1 only), 3 steps
#   full4 = full attention, all 4 steps
#   or name:ENV=..+ENV=.. for an ad hoc variant
# Shared chip lock; stops (no card reset) if tt-smi does not see 4 chips or a run ends on a device timeout.
K=${QB_H3_HOME:?set QB_H3_HOME to the kit folder}
LOG=$K/queue.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
exec 9>${QB_CHIP_LOCK:-/tmp/tt_chips.lock}
flock 9
say "native15: have chip lock"
cd $TT_METAL_HOME || exit 1
source python_env/bin/activate
export TT_METAL_HOME=$TT_METAL_HOME PYTHONPATH=$TT_METAL_HOME TT_DIT_CACHE_DIR=${TT_DIT_CACHE_DIR:-$HOME/tt_dit_cache} QB_KEEP_CANVAS=1
export QB_QUANT=w8 TT_METAL_OPERATION_TIMEOUT_SECONDS=300
export QB_VAE_OUT=yuv420 QB_VAE_LOCAL=1 QB_CORESIDENT=1 QB_TE8=1 QB_BED=0
unset QB_AUDIO_LOCK QB_AUDIO_SOFT QB_MAX_FRAMES QB_AUDIO_ROWS
chips_ok() { timeout 60 tt-smi -s --snapshot_no_tty 2>/dev/null | python3 -c 'import sys,json; r=sys.stdin.read(); d=json.loads(r[r.index("{"):]); sys.exit(0 if len(d["device_info"])==4 else 1)'; }
python3 $K/qb_power.py $K/runs/native15_power.jsonl 9>&- &
PW=$!
trap 'kill $PW 2>/dev/null' EXIT
declare -A V
V[win]="QB_LOCAL_CHUNK=31 QB_LOCAL_CTX=31 QB_SIGMA_IDX=0,1,3"
V[full]="QB_LOCAL_CHUNK=0 QB_LOCAL_CTX=0 QB_SIGMA_IDX=0,1,3"
V[full4]="QB_LOCAL_CHUNK=0 QB_LOCAL_CTX=0 QB_SIGMA_IDX="
LIST="$*"
[ -z "$LIST" ] && LIST="full win full4"
for v in $LIST; do
  if [ -n "${V[$v]+x}" ]; then name=$v; envs=${V[$v]}; else name=${v%%:*}; envs=$(echo "${v#*:}" | tr '+' ' '); fi
  out=native15_$name
  chips_ok || { say "STOP before native15 $name: tt-smi does not see 4 healthy chips. Not resetting; needs a look."; exit 1; }
  mkdir -p $K/runs/$out
  say "native15 $name START ($envs)"
  env $envs timeout 1500 python3 $K/qb_h3_bench.py $K/cases.json native15 $K/runs/$out >> $K/runs/$out.log 2>&1
  rc=$?
  say "native15 $name EXIT=$rc rows=$(python3 -c "import json;d=json.load(open('$K/runs/$out/results.json'));print(len(d['rows']),'errors',len(d['errors']))" 2>/dev/null)"
  if python3 -c "import json,sys;d=json.load(open('$K/runs/$out/results.json'));sys.exit(0 if any('timeout' in (e.get('error','')+e.get('trace','')).lower() or 'timed out' in (e.get('error','')+e.get('trace','')).lower() for e in d['errors']) else 1)" 2>/dev/null; then
    say "STOP after native15 $name: device timeout in the run's errors. Not resetting; needs a look."; exit 1
  fi
  chips_ok || { say "STOP after native15 $name: tt-smi does not see 4 healthy chips. Not resetting; needs a look."; exit 1; }
  [ $rc -eq 124 ] && { say "STOP after native15 $name: run hit the 25 min limit. Not resetting; needs a look."; exit 1; }
done
say "NATIVE15_DONE ($LIST)"
