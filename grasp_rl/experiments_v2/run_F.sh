#!/usr/bin/env bash
# Experiment F (gradual hold tolerance 3 -> 2 -> 1 cm, then gradual grip penalty): same pipeline, 6M steps.
# Same resume behaviour as run_all.sh.
# Order is seed-major (A0 B0 C0 D0, A1 ..., A2 ...) so a first comparison of all four exists early.
set -u
EXP="$(cd "$(dirname "$0")" && pwd)"
ORCA="$(cd "$EXP/../.." && pwd)"
PY="env -u PYTHONPATH $ORCA/.venv/bin/python"
# Memory: each env holds a ~600 MB MuJoCo model (detailed hand meshes) and the laptop has 13 GB,
# no swap. 16 workers got OOM-killed on 6/12. 8 workers run just as fast here (8 physical cores);
# n_steps 800 keeps the samples per PPO update at 8 x 800 = 6400, as in the configs (16 x 400).
# Large freed blocks go back to the OS right away instead of staying in the process heap.
export MALLOC_MMAP_THRESHOLD_=131072
TRAIN_ARGS="--n-envs 8 --n-steps 800"
# 7/12 11:10 the laptop froze mid-run (memory ran out with Chrome open; with no swap Linux
# thrashes instead of killing). So: (1) training runs in its own cgroup capped at 9 GB, so if
# it grows too much only the training is killed, and (2) each run waits until there is
# enough free memory to start.
NEED_MB=7500
CAP="systemd-run --user --scope --quiet -p MemoryMax=9G -p MemorySwapMax=0"
wait_for_memory() {
  local waited=0
  while [ "$(free -m | awk '/Mem/{print $7}')" -lt "$NEED_MB" ]; do
    [ $((waited % 300)) -eq 0 ] && say "waiting for memory: $(free -m | awk '/Mem/{print $7}') MB free, need $NEED_MB (close Chrome/tabs)"
    sleep 30; waited=$((waited + 30))
  done
}
LOG="$EXP/logs"; mkdir -p "$LOG"
cd "$ORCA/grasp_rl"

declare -A CFG=(
  [A]=configs/residual_cube_grip.yaml
  [B]=configs/residual_cube_grip_tol1cm.yaml
  [C]=configs/residual_cube_grip_tol1cm_stack3.yaml
  [D]=configs/residual_cube_grip_tol1cm_grip3x.yaml
  [E]=configs/residual_cube_grip_tol1cm_stack3_gripcurr.yaml
  [F]=configs/residual_cube_grip_tolcurr_stack3_gripcurr.yaml
)
declare -A EXTRA=([E]="--steps 6000000" [F]="--steps 6000000")
SEEDS="${SEEDS:-0 1 2}"
EXPS="${EXPS:-F}"

say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG/run_all.log"; }

# Reference numbers once: scripted grasp, and the team's old run with the same evaluation.
[ -f "$EXP/scripted/results.json" ] || $PY "$EXP/eval_run.py" --scripted configs/residual_cube_grip.yaml > "$LOG/scripted.log" 2>&1
REF=runs/residual_cube_gripPenalty_20261116-115513
[ -f "$REF/eval_v2/results.json" ] || $PY "$EXP/eval_run.py" "$REF" > "$LOG/ref.log" 2>&1
$PY "$EXP/summarize.py" >> "$LOG/run_all.log" 2>&1

fails=0
for s in $SEEDS; do
  for e in $EXPS; do
    tag="v2_${e}_s${s}"
    done_dir=$(ls -d runs/*_"$tag"/eval_v2/DONE 2>/dev/null | head -1)
    if [ -n "$done_dir" ]; then say "skip $tag (done)"; continue; fi
    for old in runs/*_"$tag"; do [ -d "$old" ] && mv "$old" "${old}_incomplete" && say "moved unfinished $old aside"; done

    wait_for_memory
    say "train $tag (${CFG[$e]})"
    if ! $CAP $PY train.py "${CFG[$e]}" --seed "$s" --tag "$tag" $TRAIN_ARGS ${EXTRA[$e]:-} > "$LOG/$tag.train.log" 2>&1; then
      say "TRAIN FAILED $tag, see logs/$tag.train.log"
      fails=$((fails + 1))
      if [ "$fails" -ge 2 ]; then say "two failures in a row: stopping"; exit 1; fi
      continue
    fi
    fails=0
    run=$(ls -d runs/*_"$tag" | tail -1)
    say "evaluate $run"
    $PY "$EXP/eval_run.py" "$run" > "$LOG/$tag.eval.log" 2>&1 || say "EVAL FAILED $tag"
    for w in final_model best_model; do
      $PY diagnose.py "$run" --which "$w" >> "$LOG/$tag.eval.log" 2>&1 && rm -rf "$run/diagnose_$w" && mv "$run/diagnose" "$run/diagnose_$w"
    done
    touch "$run/eval_v2/DONE"
    $PY "$EXP/summarize.py" >> "$LOG/run_all.log" 2>&1
    say "done $tag: $(grep -E '^(final|best)_model' "$LOG/$tag.eval.log" | tr '\n' ' ')"
  done
done
say "ALL FINISHED"
