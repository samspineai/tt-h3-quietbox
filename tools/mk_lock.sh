#!/bin/bash
# box side, CPU only: 24 kHz mono Kokoro track -> 32 kHz stereo (981600 samples) -> H3 audio rows for the voice lock.
# usage: mk_lock.sh <id> [<id> ...]   in $QB_H3_HOME/lock/scene3
cd $QB_H3_HOME/lock/scene3 || exit 1
source $TT_METAL_HOME/python_env/bin/activate
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
for id in "$@"; do
  [ -s ${id}_rows.pt ] && { echo "$id rows exist"; continue; }
  python3 - "$id" <<'PY'
import sys
import numpy as np, soundfile as sf
from scipy.signal import resample_poly
i = sys.argv[1]
x, sr = sf.read(f"{i}_24k.wav", dtype="float32")
assert sr == 24000 and x.ndim == 1, (sr, x.shape)
y = resample_poly(x, 4, 3).astype(np.float32)
n = 981600
y = y[:n] if len(y) >= n else np.pad(y, (0, n - len(y)))
sf.write(f"{i}_lock.wav", np.stack([y, y], 1), 32000, subtype="PCM_16")
print(i, "32k stereo", len(y), "samples, peak %.2f" % float(np.abs(y).max()))
PY
  nice -n 15 python3 $QB_H3_HOME/qb_lock_encode.py ${id}_lock.wav ${id}_rows.pt 2>&1 | grep -v Warning | tail -3
done
echo MK_LOCK_DONE
