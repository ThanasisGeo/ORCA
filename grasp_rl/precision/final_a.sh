#!/bin/bash
# Stage A final runs (DECISIONS.md D19). Seeds 0, 1, 2 one after another; stops at the first failure.
#   bash precision/final_a.sh <logdir>
# Per seed: train 6M (fixed), choose the checkpoint on 200 A2 selection seeds, evaluate it once on 500 A2 test seeds.
# Every job runs in its own session; it is killed if its summed PSS > 20 GB or MemAvailable < GUARD_GB.
cd "$(dirname "$0")/.." || exit 1
unset PYTHONPATH; export OMP_NUM_THREADS=1
PY=../.venv/bin/python
LOGD=${1:-/tmp}
SCRIPT='{"backoff": 0.15}'
LIMIT_KB=$((20 * 1024 * 1024))          # job PSS limit (D19)
GUARD_GB=${ORCA_GUARD_GB:-4}              # free-memory guard, GB (D19: 6 until 2026-12-06 15:10, then 4)

run() {  # run <log> <cmd...>: prints wall, peak PSS, min MemAvailable; returns 9 if killed
  local LOG=$1; shift
  setsid "$@" > "$LOG" 2>&1 & local PID=$!
  local PEAK=0 MIN=99 T0=$(date +%s) KILLED=0
  while kill -0 $PID 2>/dev/null; do
    local A=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
    local P=0
    for q in $(ps -o pid= -s $PID 2>/dev/null); do
      P=$((P + $(awk '/^Pss:/{print $2}' /proc/$q/smaps_rollup 2>/dev/null || echo 0)))
    done
    [ $P -gt $PEAK ] && PEAK=$P; [ $A -lt $MIN ] && MIN=$A
    if [ $P -gt $LIMIT_KB ] || [ $A -lt $GUARD_GB ]; then
      kill -- -$PID 2>/dev/null; KILLED=1
      echo "KILLED: job PSS $((P / 1048576)) GB, MemAvailable $A GB ($LOG)"
    fi
    sleep 5
  done
  wait $PID; local RC=$?
  echo "$(date +%H:%M:%S) $(basename "$LOG"): wall $(( $(date +%s) - T0 )) s; peak PSS $((PEAK / 1048576)).$(( (PEAK % 1048576) * 10 / 1048576 )) GB; min MemAvailable $MIN GB; exit $RC"
  grep -E "Traceback|Error" "$LOG" | grep -v Warn | head -3
  [ $KILLED = 1 ] && return 9
  return $RC
}

for s in 0 1 2; do
  R=runs_a/final_A_s$s
  echo "=== seed $s start $(date +%H:%M:%S)"
  run $LOGD/final_train_s$s.log $PY -u precision/train_a.py final_A_s$s --fixed --curriculum A0,A1,A2 \
      --eval-stage A2 --seed $s --steps 6000000 --workers 8 --baseline 0.835 --baseline-ci 0.777 0.880 \
      --script "$SCRIPT" || { echo "STOPPED: training seed $s failed (rc $?)"; exit 1; }
  grep -E "steps: success|curriculum|STOP|FALLBACK" $LOGD/final_train_s$s.log
  if grep -q FALLBACK $R/log.json; then echo "STOPPED: step-0 check failed for seed $s"; exit 1; fi
  for st in 1000000 2000000 3000000 4000000 5000000 6000000; do
    run $LOGD/final_sel_s${s}_$st.log $PY -u precision/eval_a.py final_s${s}_sel_$st --split selection --stage A2 \
        --script "$SCRIPT" --policy $R/model_$st.zip --vecnorm $R/obsrms_$st.npz --workers 6 \
        || { echo "STOPPED: selection eval seed $s $st"; exit 1; }
    grep "D6 headline" precision/out/stageA_eval_final_s${s}_sel_$st.txt
  done
  BEST=$($PY - <<EOF
import re
best = None
for st in range(1_000_000, 6_000_001, 1_000_000):
    k = int(re.search(r"all (\d+)/", open(f"precision/out/stageA_eval_final_s${s}_sel_{st}.txt").read().split("D6 headline")[1]).group(1))
    if best is None or k >= best[0]:
        best = (k, st)
print(best[1])
EOF
)
  echo "seed $s: chosen checkpoint $BEST" | tee $R/chosen.txt
  run $LOGD/final_test_s$s.log $PY -u precision/eval_a.py final_s${s}_test --split test --stage A2 \
      --script "$SCRIPT" --policy $R/model_$BEST.zip --vecnorm $R/obsrms_$BEST.npz --workers 6 \
      || { echo "STOPPED: test eval seed $s"; exit 1; }
  head -4 precision/out/stageA_eval_final_s${s}_test.txt
done
echo ALLDONE $(date +%H:%M:%S)
