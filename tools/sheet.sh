#!/bin/bash
# sheet.sh <out.jpg> <scene> <t1> <t2> <run> [<run> ...]: one row per run, two full-size frames per row
out=$1; s=$2; t1=$3; t2=$4; shift 4
S=${TMPDIR_SHEET:-${TMPDIR:-/tmp}}
rows=()
for r in "$@"; do
  for t in $t1 $t2; do ffmpeg -v error -y -ss $t -i $r/fx-$s.mp4 -frames:v 1 $S/sh_${r}_$t.png; done
  ffmpeg -v error -y -i $S/sh_${r}_$t1.png -i $S/sh_${r}_$t2.png -filter_complex hstack=2 $S/sh_row_$r.png
  rows+=(-i $S/sh_row_$r.png)
done
ffmpeg -v error -y "${rows[@]}" -filter_complex vstack=$# -q:v 3 $out
