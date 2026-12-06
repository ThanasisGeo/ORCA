#!/bin/bash
# D20 / D21 / D22 as three parallel jobs (DECISIONS.md "Run plan: D20, D21, D22 in parallel"; D2 parallel-jobs rule).
#   bash precision/par3.sh <logdir>
# Each pipeline: train 6M (seed 0, fixed, D19 config) -> the 1M..6M checkpoints on 200 A2 selection seeds -> the
# chosen checkpoint (most successes, ties -> later) once on 500 A2 test seeds. Every job runs in its own session and
# is killed if its summed PSS > 20 GB or MemAvailable < GUARD_GB (4). Each run logs TCPU, package temperature and
# the P-core clock every minute to runs_a/<run>/thermal.tsv.
# Fall-back (D2 condition d): if any job is killed, all pipelines stop and every unfinished run restarts from scratch
# ONE AT A TIME; a run killed again is not restarted.
# Smoke test: STEPS=20000 CKPTS=0 NSEL=4 NTEST=4 SUFFIX=_smoke bash precision/par3.sh <logdir>
cd "$(dirname "$0")/.." || exit 1
unset PYTHONPATH; export OMP_NUM_THREADS=1
PY=../.venv/bin/python
SCRIPT='{"backoff": 0.15}'
LIMIT_KB=$((20 * 1024 * 1024))
GUARD_GB=${ORCA_GUARD_GB:-4}
STEPS=${STEPS:-6000000}
CKPTS=${CKPTS:-"1000000 2000000 3000000 4000000 5000000 6000000"}
SUFFIX=${SUFFIX:-}
NAMES=${NAMES:-"D20_noscript_s0 D21_band_asym_s0 D22_band_none_s0"}

args_for() {   # extra train/eval arguments per run
  case $1 in
    D20_noscript_s0*)  echo "--no-script" ;;
    D21_band_asym_s0*) echo "--reward {\"band_lo\":-0.5,\"band_hi\":-0.02}" ;;
    D22_band_none_s0*) echo "--reward {\"force_band\":0.0}" ;;
    D19amend_s0*)      echo "" ;;     # D19 config under the amended D6 rule 3 / D16 nonprec (the defaults)
  esac
}

thermal() {   # thermal <tsv>: one line per minute until killed
  echo -e "time\ttcpu_C\tpkg_C\tP_MHz_mean\tP_MHz_min\tE_MHz_mean\tcpu_busy_pct\tavail_GB" > "$1"
  read -r _ a b c d e f g h _ < /proc/stat; local pi=$((d+e)) pt=$((a+b+c+d+e+f+g+h))
  while true; do
    sleep 60
    read -r _ a b c d e f g h _ < /proc/stat; local i=$((d+e)) t=$((a+b+c+d+e+f+g+h))
    local cpu=$(( 100 * ((t-pt) - (i-pi)) / (t-pt) )); pi=$i; pt=$t
    local tc pk
    for z in /sys/class/thermal/thermal_zone*; do
      case $(cat $z/type) in TCPU) tc=$(( $(cat $z/temp) / 1000 ));; x86_pkg_temp) pk=$(( $(cat $z/temp) / 1000 ));; esac
    done
    local P=$(for c in $(seq 0 11); do cat /sys/devices/system/cpu/cpu$c/cpufreq/scaling_cur_freq; done |
              awk 'NR==1{m=$1} {s+=$1; if($1<m)m=$1} END {printf "%.0f\t%.0f", s/NR/1000, m/1000}')
    local E=$(for c in $(seq 12 19); do cat /sys/devices/system/cpu/cpu$c/cpufreq/scaling_cur_freq; done |
              awk '{s+=$1} END {printf "%.0f", s/NR/1000}')
    local av=$(awk '/MemAvailable/{printf "%.1f", $2/1048576}' /proc/meminfo)
    echo -e "$(date +%H:%M:%S)\t$tc\t$pk\t$P\t$E\t$cpu\t$av" >> "$1"
  done
}

JOB=""
run() {  # run <log> <cmd...>: prints wall, peak PSS, min MemAvailable; returns 9 if killed by a guard
  local LOG=$1; shift
  setsid "$@" > "$LOG" 2>&1 & JOB=$!
  local PEAK=0 MIN=99 T0=$(date +%s) KILLED=0
  while kill -0 $JOB 2>/dev/null; do
    local A=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
    local P=0
    for q in $(ps -o pid= -s $JOB 2>/dev/null); do
      P=$((P + $(awk '/^Pss:/{print $2}' /proc/$q/smaps_rollup 2>/dev/null || echo 0)))
    done
    [ $P -gt $PEAK ] && PEAK=$P; [ $A -lt $MIN ] && MIN=$A
    if [ $P -gt $LIMIT_KB ] || [ $A -lt $GUARD_GB ]; then
      kill -- -$JOB 2>/dev/null; KILLED=1
      echo "KILLED: job PSS $((P / 1048576)) GB, MemAvailable $A GB ($LOG)"
    fi
    sleep 5
  done
  wait $JOB; local RC=$?
  echo "$(date +%H:%M:%S) $(basename "$LOG"): wall $(( $(date +%s) - T0 )) s; peak PSS $((PEAK / 1048576)).$(( (PEAK % 1048576) * 10 / 1048576 )) GB; min MemAvailable $MIN GB; exit $RC"
  grep -E "Traceback|Error" "$LOG" | grep -v Warn | head -3
  JOB=""
  [ $KILLED = 1 ] && return 9
  return $RC
}

pipeline() {   # pipeline <name> <logdir>; writes <logdir>/<name>.status = DONE | KILLED | FAILED <what> | TERMINATED
  local N=$1 LOGD=$2 R=runs_a/$1 EX TH
  EX=$(args_for $N)
  mkdir -p $R
  thermal $R/thermal.tsv & TH=$!
  trap '[ -n "$JOB" ] && kill -- -$JOB 2>/dev/null; kill $TH 2>/dev/null; echo TERMINATED > $LOGD/$N.status; exit 143' TERM
  fin() { kill $TH 2>/dev/null; echo "$1" > $LOGD/$N.status; echo "=== $N: $1 $(date +%H:%M:%S)"; exit 0; }
  echo "=== $N start $(date +%H:%M:%S) ($EX)"
  run $LOGD/${N}_train.log $PY -u precision/train_a.py $N --fixed --curriculum A0,A1,A2 --eval-stage A2 --seed 0 \
      --steps $STEPS --workers 8 --baseline 0.835 --baseline-ci 0.777 0.880 --script "$SCRIPT" $EX
  local RC=$?
  [ $RC = 9 ] && fin KILLED
  [ $RC != 0 ] && fin "FAILED training rc $RC"
  grep -E "steps: success|curriculum|STOP|FALLBACK" $LOGD/${N}_train.log | sed "s/^/  [$N] /"
  grep -q FALLBACK $R/log.json && fin "FAILED step-0 check"
  for st in $CKPTS; do
    run $LOGD/${N}_sel_$st.log $PY -u precision/eval_a.py ${N}_sel_$st --split selection --stage A2 \
        --script "$SCRIPT" --policy $R/model_$st.zip --vecnorm $R/obsrms_$st.npz --workers 6 ${NSEL:+--n $NSEL} $EX
    RC=$?; [ $RC = 9 ] && fin KILLED; [ $RC != 0 ] && fin "FAILED selection eval $st rc $RC"
    echo "  [$N] $st: $(grep 'D6 headline' precision/out/stageA_eval_${N}_sel_$st.txt)"
  done
  local BEST
  BEST=$($PY - "$N" $CKPTS <<'EOF'
import re, sys
n, best = sys.argv[1], None
for st in sys.argv[2:]:
    k = int(re.search(r"all (\d+)/", open(f"precision/out/stageA_eval_{n}_sel_{st}.txt").read().split("D6 headline")[1]).group(1))
    if best is None or k >= best[0]:
        best = (k, st)
print(best[1])
EOF
)
  echo "$N: chosen checkpoint $BEST" | tee $R/chosen.txt
  run $LOGD/${N}_test.log $PY -u precision/eval_a.py ${N}_test --split test --stage A2 \
      --script "$SCRIPT" --policy $R/model_$BEST.zip --vecnorm $R/obsrms_$BEST.npz --workers 6 ${NTEST:+--n $NTEST} $EX
  RC=$?; [ $RC = 9 ] && fin KILLED; [ $RC != 0 ] && fin "FAILED test eval rc $RC"
  echo "  [$N] test: $(head -2 precision/out/stageA_eval_${N}_test.txt | tail -1)"
  fin DONE
}

if [ "$1" = "--one" ]; then pipeline "$2" "$3"; exit; fi

LOGD=${1:?logdir}
mkdir -p $LOGD
NAMES=$(for n in $NAMES; do echo -n "$n$SUFFIX "; done)
for n in $NAMES; do
  [ -e runs_a/$n ] && { echo "STOPPED: runs_a/$n exists"; exit 1; }
  rm -f $LOGD/$n.status
done
echo "=== parallel start $(date +%H:%M:%S): $NAMES"
declare -A PP
for n in $NAMES; do
  grep -qs KILLED $LOGD/*.status && break       # a kill during the start-up: do not start the rest
  bash "$0" --one $n $LOGD > $LOGD/$n.pipeline.log 2>&1 & PP[$n]=$!
  sleep 30
done
while true; do
  sleep 10
  if grep -qs KILLED $LOGD/*.status; then
    echo "KILLED: $(grep -ls KILLED $LOGD/*.status | xargs -n1 basename) at $(date +%H:%M:%S); stopping all and falling back to one job at a time"
    for n in $NAMES; do [ -n "${PP[$n]}" ] && kill -TERM ${PP[$n]} 2>/dev/null; done
    wait
    break
  fi
  alive=0; for n in $NAMES; do [ -n "${PP[$n]}" ] && kill -0 ${PP[$n]} 2>/dev/null && alive=1; done
  [ $alive = 0 ] && break
done
for n in $NAMES; do echo "--- $n: $(cat $LOGD/$n.status 2>/dev/null || echo 'no status')"; cat $LOGD/$n.pipeline.log; done
# fall-back: unfinished runs (KILLED / TERMINATED / never started) one at a time, from scratch. A run gets at most two
# kills in total (D19 retry rule): one killed in the parallel phase, or killed in its first fall-back attempt, is
# restarted once (after 2 min); a second kill stops that run.
for n in $NAMES; do
  st=$(cat $LOGD/$n.status 2>/dev/null)
  case "$st" in KILLED|TERMINATED|"") ;; *) continue ;; esac     # "" = never started
  kills=0; [ "$st" = KILLED ] && kills=1
  k=1
  while true; do
    [ -e runs_a/$n ] && { mv runs_a/$n runs_a/${n}_stopped$k; k=$((k + 1)); }
    echo "=== fall-back: $n alone, from scratch, $(date +%H:%M:%S) (kills so far: $kills)"
    bash "$0" --one $n $LOGD
    [ "$(cat $LOGD/$n.status)" = KILLED ] || break
    kills=$((kills + 1))
    [ $kills -ge 2 ] && { echo "STOPPED: $n killed twice; not restarted"; break; }
    sleep 120
  done
done
echo ALLDONE $(date +%H:%M:%S)
