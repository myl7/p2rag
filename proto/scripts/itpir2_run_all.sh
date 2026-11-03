#!/usr/bin/env bash
# Re-measurement of the F6 numbers that depend on the document fetch, after
# the switch to batch two-server IT-PIR (results/itpir2). Runs on cs11369a.
# Each stage is one run_local.py call with the settings of the original F6
# run; run_local.py skips points that already have 20 valid measured
# queries and prunes interrupted ones, so the script is restartable. Every
# timed point holds /home/myl/data/bench.lock (flock) inside run_local.py.
# Start: cd /home/myl/data/itpir2 && setsid nohup bash run_all.sh >> run_all.log 2>&1 < /dev/null &
set -u
REPO=~/app/p2rag-impl
DATA=/home/myl/data/itpir2
STATUS=$DATA/run_all.status
PASSES=6
export P2RAG_F6_RESULTS=$REPO/results/itpir2
export P2RAG_ABL_RESULTS=$REPO/results/itpir2/ablation
export P2RAG_MAX_QUERIES=200
cd "$REPO" || exit 1
echo "START $(date -Is) pid=$$ pgid=$(ps -o pgid= $$ | tr -d ' ')"

# Waits until the co-tenant runnable-thread count (mean of procs_running
# - 1 over 10 s) is <= QUIET, at most 3 hours.
QUIET=12
wait_quiet() {
  local i c
  for i in $(seq 1 180); do
    c=$(python3 - <<'PY'
import time
v = []
for _ in range(20):
    for l in open("/proc/stat"):
        if l.startswith("procs_running"): v.append(int(l.split()[1]) - 1)
    time.sleep(0.5)
print(int(sum(v) / len(v)))
PY
)
    [ "$c" -le $QUIET ] && return
    [ $((i % 10)) -eq 1 ] && echo "$(date -Is) busy cot=$c, waiting" >> $STATUS
    sleep 50
  done
}

# name, then the run_local.py f6 arguments. A stage that exits 0 is marked
# done in $DATA/done_<name> and skipped by later passes and restarts.
stage() {
  local name=$1; shift
  [ -f "$DATA/done_$name" ] && return 0
  wait_quiet
  echo "$(date -Is) $name START" >> $STATUS
  python3 proto/scripts/run_local.py f6 "$@" >> $DATA/drv_$name.log 2>&1 &
  local pid=$!
  wait $pid
  local rc=$?
  # Material directories of this driver process (normally removed by it).
  rm -rf /dev/shm/p2rag-impl-f6-$pid-* 2>/dev/null
  if [ $rc -eq 0 ]; then touch "$DATA/done_$name"; echo "$(date -Is) $name OK" >> $STATUS
  else echo "$(date -Is) $name FAILED rc=$rc (see drv_$name.log)" >> $STATUS; LEFT=$((LEFT + 1)); fi
}

for pass in $(seq 1 $PASSES); do
  LEFT=0
  echo "$(date -Is) PASS $pass" >> $STATUS
  stage lat36 --stage lat36 --csv latency.csv --mat-budget-gb 50
  stage lat1 --stage lat1 --csv threads.csv --mat-budget-gb 50
  stage net --stage net --net lan,wan_user,two_region --ns 262144,1048576,4194304 --ks 10,100,1024 \
    --csv net.csv --mat-budget-gb 50
  P2RAG_DEALER_THREADS=16 stage tput --stage tput --ns 262144,1048576 --ps 1,4,36 --csv tput_unused.csv
  stage abl20 --stage abl --csv latency.csv --ns 1048576 --ks 1,16,100,1024 --L 1024 \
    --profiles retrieval,gr_p2 --mat-budget-gb 50
  stage abl18 --stage abl --csv latency.csv --ns 262144 --ks 1,16,100,1024 --L 1024 \
    --profiles retrieval,gr_p2,gr_f --mat-budget-gb 50
  echo "$(date -Is) PASS $pass end, $LEFT stages left" >> $STATUS
  [ "$LEFT" -eq 0 ] && break
  sleep 600
done
echo "ALL_DONE $(date -Is) left=$LEFT"
