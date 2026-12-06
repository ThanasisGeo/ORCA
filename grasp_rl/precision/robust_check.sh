#!/bin/bash
# D23 robustness check: script V2 and the chosen D19 checkpoints (1M, seeds 0-2) on the 500 A2 test seeds under
# sim-to-real perturbations; amended D6. One evaluation at a time, 12 workers, 4 GB free-memory guard.
cd "$(dirname "$0")/.." || exit 1
unset PYTHONPATH; export OMP_NUM_THREADS=1
PY=../.venv/bin/python; SCRIPT='{"backoff": 0.15}'
LOG=/tmp/claude-1000/s/942765016689/scratchpad/robust; mkdir -p $LOG
ev() {  # ev <tag> <robust json> [policy seed]
  [ $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) -lt 4 ] && { echo "STOPPED: < 4 GB free"; exit 1; }
  local P=""; [ -n "$3" ] && P="--policy runs_a/final_A_s$3/model_1000000.zip --vecnorm runs_a/final_A_s$3/obsrms_1000000.npz"
  $PY -u precision/eval_a.py $1 --split test --stage A2 --script "$SCRIPT" --workers 12 --robust "$2" $P > $LOG/$1.log 2>&1 \
    || { echo "FAILED $1"; grep -E "Traceback|Error" $LOG/$1.log | head -3; exit 1; }
  echo "$(date +%H:%M:%S) $1: $(grep 'D6 headline' precision/out/stageA_eval_$1.txt | sed 's/.*: all //; s/; static.*//')"
}
CONDS=(
  "pose2|{\"pose_mm\": 2, \"yaw_deg\": 2}"
  "pose4|{\"pose_mm\": 4, \"yaw_deg\": 5}"
  "pose6|{\"pose_mm\": 6, \"yaw_deg\": 8}"
  "noise02|{\"act_noise\": 0.02}"
  "noise05|{\"act_noise\": 0.05}"
  "delay1|{\"delay\": 1}"
  "delay2|{\"delay\": 2}"
  "mm20|{\"massmu\": 0.2}"
  "mm40|{\"massmu\": 0.4}"
  "force01|{\"force_noise\": 0.1}"
  "force03|{\"force_noise\": 0.3}"
)
for c in "${CONDS[@]}"; do
  name=${c%%|*}; js=${c#*|}
  case $name in force*) ;; *) ev rob_${name}_script "$js" ;; esac      # the script does not observe tip forces
  for s in 0 1 2; do ev rob_${name}_s$s "$js" $s; done
done
echo ALLDONE
