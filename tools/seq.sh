#!/bin/bash
# seq.sh <out.jpg> <scene> <t> <crop w:h:x:y> <run> [<run> ...]: 4 consecutive frames per run, one row per run
out=$1; s=$2; t=$3; crop=$4; shift 4
S=${TMPDIR_SHEET:-${TMPDIR:-/tmp}}
rows=()
for r in "$@"; do
  ffmpeg -v error -y -ss $t -i $r/fx-$s.mp4 -vf "crop=$crop,tile=4x1" -frames:v 1 -update 1 $S/seq_$r.png
  rows+=(-i $S/seq_$r.png)
done
ffmpeg -v error -y "${rows[@]}" -filter_complex vstack=$# -q:v 3 $out
