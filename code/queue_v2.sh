#!/bin/bash
# Post hoc queue: explanations once the ablations have finished. Usage: queue_v2.sh <python> <dir>
PY="$1"; W="$2"; export PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1
"$PY" -c "
import psutil,time
idle=0
while idle<4:
    idle = 0 if any('ablate.py' in ' '.join(p.info['cmdline'] or []) and '-c' not in p.info['cmdline'] and 'python' in p.info['cmdline'][0].lower() for p in psutil.process_iter(['cmdline']) if p.info['cmdline']) else idle+1; time.sleep(5)"
"$PY" rerun_metablock.py "$W"; for t in A B; do "$PY" -u ablate.py "$W" $t 'published|metablock' 2>&1 | tee -a "$W/results/log_ablation_$t.txt"; done
for t in A B; do [ -f "$W/results/explain_$t.json" ] || "$PY" -u explain.py "$W" $t 2>&1 | tee "$W/results/log_explain_$t.txt"; done
