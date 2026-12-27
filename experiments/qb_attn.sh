#!/bin/bash
# QuietBox 12-18: attention kill test. One chip, shared chip lock, no card reset.
K=${QB_H3_HOME:?set QB_H3_HOME to the kit folder}
LOG=$K/queue.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
exec 9>${QB_CHIP_LOCK:-/tmp/tt_chips.lock}
flock 9
say "attn: have chip lock"
cd $TT_METAL_HOME || exit 1
source python_env/bin/activate
export TT_METAL_HOME=$TT_METAL_HOME PYTHONPATH=$TT_METAL_HOME TT_METAL_OPERATION_TIMEOUT_SECONDS=300
say "attn START"
timeout 3600 python3 $K/qb_attn_bench.py $K/runs/attn_bench.json > $K/runs/attn_bench.log 2>&1
say "attn EXIT=$? ATTN_DONE"
