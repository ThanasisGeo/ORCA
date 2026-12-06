#!/bin/bash
# Stage A final runs (DECISIONS.md D19), with the retry rule (Michalis, 2026-12-06).
#   bash precision/final_a_retry.sh <logdir> [first_seed] [kills_already_for_first_seed]
# Seeds first_seed..2 one after another. A seed killed by a memory guard is restarted once from scratch after
# 2 min (its run folder kept as final_A_s<s>_killed<n>); a second kill of the same seed, a step-0 failure or any
# other error stops everything.
# Per seed: train 6M (fixed), choose the checkpoint on 200 A2 selection seeds, evaluate it once on 500 A2 test seeds.
# Every job runs in its own session; it is killed if its summed PSS > 20 GB or MemAvailable < GUARD_GB.
cd "$(dirname "$0")/.." || exit 1
unset PYTHONPATH; export OMP_NUM_THREADS=1
PY=../.venv/bin/python
LOGD=${1:-/tmp}
SCRIPT='{"backoff": 0.15}'
LIMIT_KB=$((20 * 1024 * 1024))          # job PSS limit (D19)
GUARD_GB=${ORCA_GUARD_GB:-4}              # free-memory guard, GB (D19: 6 until 2026-12-06 15:03, then 4)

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

seed_job() {
  local s=$1
  R=runs_a/final_A_s$s
  echo "=== seed $s start $(date +%H:%M:%S)"
  run $LOGD/final_train_s$s.log $PY -u precision/train_a.py final_A_s$s --fixed --curriculum A0,A1,A2 \
      --eval-stage A2 --seed $s --steps 6000000 --workers 8 --baseline 0.835 --baseline-ci 0.777 0.880 \
      --script "$SCRIPT" || return $?
  grep -E "steps: success|curriculum|STOP|FALLBACK" $LOGD/final_train_s$s.log
  if grep -q FALLBACK $R/log.json; then echo "STOPPED: step-0 check failed for seed $s"; return 1; fi
  for st in 1000000 2000000 3000000 4000000 5000000 6000000; do
    run $LOGD/final_sel_s${s}_$st.log $PY -u precision/eval_a.py final_s${s}_sel_$st --split selection --stage A2 \
        --script "$SCRIPT" --policy $R/model_$st.zip --vecnorm $R/obsrms_$st.npz --workers 6 \
        || return $?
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
      || return $?
  head -4 precision/out/stageA_eval_final_s${s}_test.txt
  return 0
}

FIRST=${2:-0}; KILLS0=${3:-0}
for s in $(seq $FIRST 2); do
  K=0; [ $s = $FIRST ] && K=$KILLS0
  while true; do
    seed_job $s; RC=$?
    [ $RC = 0 ] && break
    if [ $RC = 9 ]; then
      K=$((K + 1))
      [ -d runs_a/final_A_s$s ] && mv runs_a/final_A_s$s runs_a/final_A_s${s}_killed$K
      if [ $K -ge 2 ]; then echo "STOPPED: seed $s killed twice by a memory guard"; exit 1; fi
      echo "RETRY: seed $s killed by a memory guard; restarting from scratch in 2 min"; sleep 120; continue
    fi
    echo "STOPPED: seed $s failed (rc $RC)"; exit 1
  done
done
echo ALLDONE $(date +%H:%M:%S)
