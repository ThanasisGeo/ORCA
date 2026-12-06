#!/bin/bash
# Re-score Stage A (D19) under the amended D6 rule 3 (fingertip segment, 2026-12-06). Episodes are deterministic, so
# this re-runs the same evaluations with the new default rule; one job at a time, 4 GB free-memory guard.
cd "$(dirname "$0")/.." || exit 1
unset PYTHONPATH; export OMP_NUM_THREADS=1
PY=../.venv/bin/python; SCRIPT='{"backoff": 0.15}'
ev() {  # ev <tag> <eval_a args...>
  [ $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) -lt 4 ] && { echo "STOPPED: < 4 GB free"; exit 1; }
  $PY -u precision/eval_a.py "$@" --script "$SCRIPT" --workers 6 > /tmp/claude-1000/s/942765016689/scratchpad/r3a_$1.log 2>&1 \
    || { echo "FAILED $1"; grep -E "Traceback|Error" /tmp/claude-1000/s/942765016689/scratchpad/r3a_$1.log | head -3; exit 1; }
  echo "$(date +%H:%M:%S) $1: $(grep 'D6 headline' precision/out/stageA_eval_$1.txt | sed 's/.*: all //')"
}
ev V2_A2_r3A --split selection --stage A2
ev V2_A2_test_r3A --split test --stage A2
for s in 0 1 2; do
  for st in 1000000 2000000 3000000 4000000 5000000 6000000; do
    ev final_s${s}_sel_${st}_r3A --split selection --stage A2 --policy runs_a/final_A_s$s/model_$st.zip --vecnorm runs_a/final_A_s$s/obsrms_$st.npz
  done
  BEST=$($PY - $s <<'PY'
import re, sys
s, best = sys.argv[1], None
for st in range(1_000_000, 6_000_001, 1_000_000):
    k = int(re.search(r"all (\d+)/", open(f"precision/out/stageA_eval_final_s{s}_sel_{st}_r3A.txt").read().split("D6 headline")[1]).group(1))
    if best is None or k >= best[0]:
        best = (k, st)
print(best[1])
PY
)
  echo "seed $s: chosen checkpoint under the amended rule: $BEST (D19: $(cat runs_a/final_A_s$s/chosen.txt | grep -o '[0-9]*$'))"
  ev final_s${s}_test_r3A --split test --stage A2 --policy runs_a/final_A_s$s/model_$BEST.zip --vecnorm runs_a/final_A_s$s/obsrms_$BEST.npz
done
echo ALLDONE
