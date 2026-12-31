#!/bin/bash
# Sequential GPU queue; finished runs are skipped. Usage: run_queue.sh <python> <dir>
PY="$1"; W="$2"; N="$W/data/processed/ndb"; S="$W/data/processed/smartom"
r() { "$PY" -u run_cv.py "$W" "$1" $2 $3 2>&1 | tee "$W/results/log_$2.txt"; }
[ -f "$W/results/cv/A.pkl" ] || r "$S/bags_A.npz" A 5; r "$N/bags_B.npz" B 10; r "$N/bags_B_tier2.npz" B_tier2 10; r "$N/bags_B_3class.npz" B_3class 10
[ -f "$W/results/metrics_C.json" ] || "$PY" -u study_c.py "$W" 2>&1 | tee "$W/results/log_C.txt"
for t in A_noconflict A_clinagree A_exif; do r "$S/bags_$t.npz" $t 5; done
