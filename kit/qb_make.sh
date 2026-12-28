#!/bin/bash
# Make one clip: qb_make.sh --prompt "..." [--seconds 5|10|15|30] [--voice file.wav] [--bed "..."] [--look fast|better]
#                           [--seed N] [--takes N] [--image start.png] [--size WxH] [--name folder]
# All options: qb_make.sh --help. Clips land in $QB_H3_HOME/runs/<name>/.
# Takes the shared chip lock, checks that tt-smi sees 4 chips, enters the tt-metal Python environment, then runs qb_make.py.
K=${QB_H3_HOME:?set QB_H3_HOME to the kit folder}
: "${TT_METAL_HOME:?set TT_METAL_HOME to your patched tt-metal v0.84.0 build}"
: "${QB_H3_ASSETS:?set QB_H3_ASSETS to the folder that holds the few-step adapter files}"
case " $* " in *" --help "*|*" -h "*|*" --dry-run "*) exec python3 "$K/qb_make.py" "$@" ;; esac
exec 9>"${QB_CHIP_LOCK:-/tmp/tt_chips.lock}"
flock 9
chips=$(timeout 60 tt-smi -s --snapshot_no_tty 2>/dev/null | python3 -c 'import sys,json; r=sys.stdin.read(); print(len(json.loads(r[r.index("{"):])["device_info"]))' 2>/dev/null)
[ "$chips" = "4" ] || { echo "qb_make: tt-smi does not see 4 healthy chips (saw: ${chips:-none}). Not running, not resetting."; exit 1; }
cd "$TT_METAL_HOME" || exit 1
source python_env/bin/activate
export TT_METAL_HOME PYTHONPATH=$TT_METAL_HOME TT_DIT_CACHE_DIR=${TT_DIT_CACHE_DIR:-$HOME/tt_dit_cache}
exec python3 "$K/qb_make.py" "$@"
