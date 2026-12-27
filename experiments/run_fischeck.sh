#!/bin/bash
cd $TT_METAL_HOME && source python_env/bin/activate
export TT_METAL_HOME=$TT_METAL_HOME PYTHONPATH=$TT_METAL_HOME
flock -n ${QB_CHIP_LOCK:-/tmp/tt_chips.lock} python3 $QB_H3_HOME/qb_fischeck.py > $QB_H3_HOME/fischeck.log 2>&1
echo "EXIT=$?" >> $QB_H3_HOME/fischeck.log
