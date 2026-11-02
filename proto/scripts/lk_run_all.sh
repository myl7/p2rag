#!/usr/bin/env bash
# Large-k sweep driver for cs11369a (results/largek). Restartable: every
# point that already has its measured queries in results/largek/latency.csv
# is skipped by run_local.py. One run_local.py call per point; each holds
# /home/myl/data/bench.lock (flock) for its timed queries. A point whose
# estimated peak memory exceeds MEM_LIMIT_GB is skipped and logged.
# Start: cd /home/myl/data/lk && setsid nohup bash run_all.sh > run_all.log 2>&1 < /dev/null &
set -u
REPO=~/app/p2rag-impl
LK=/home/myl/data/lk
STATUS=$LK/run_all.status
MEM_LIMIT_GB=140
cd "$REPO" || exit 1
echo "START $(date -Is) pid=$$ pgid=$(ps -o pgid= $$ | tr -d ' ')"

# Wait for an earlier driver (pid in $LK/prev_driver.pid) to exit; the
# executable check protects against a reused pid.
if [ -f $LK/prev_driver.pid ]; then
  P=$(cat $LK/prev_driver.pid)
  while [ -e /proc/$P ] && readlink /proc/$P/exe | grep -q python; do sleep 30; done
  echo "previous driver $P gone $(date -Is)"
fi

# Estimated peak GB of a point: 4 material files (2 servers x A = 2) plus
# the corpus and the user's plaintext check (12 KB per document).
est_gb() {
  python3 - "$1" "$2" <<'PY'
import json, sys
N, k = int(sys.argv[1]), int(sys.argv[2])
P = json.load(open("proto/profiles/profiles.json")) + json.load(open("proto/profiles/profiles_largek.json"))
e = [p for p in P if p["N"] == N and p["kmin"] <= k <= p["kmax"]][0]
print(int((4 * (e["prov_keys"] * 1200 + N * 300) + N * 12288) / 1e9) + 1)
PY
}

done_point() {  # tag -> 0 if latency.csv has >= 20 valid measured rows
  python3 - "$1" <<'PY'
import csv, os, sys
p = os.path.expanduser("~/app/p2rag-impl/results/largek/latency.csv")
if not os.path.exists(p): sys.exit(1)
n = sum(1 for r in csv.DictReader(open(p)) if r["point"] == sys.argv[1]
        and r["phase"] == "measured" and r["valid"] == "1")
sys.exit(0 if n >= 20 else 1)
PY
}

run_point() {  # N k threads
  local N=$1 k=$2 t=$3 tag="lk_N$1_k$2_t$3_L1024"
  if done_point "$tag"; then echo "$(date -Is) $tag DONE_ALREADY" >> $STATUS; return; fi
  local gb; gb=$(est_gb "$N" "$k")
  if [ "$gb" -gt $MEM_LIMIT_GB ]; then
    echo "$(date -Is) $tag SKIPPED_MEMORY est=${gb}GB" >> $STATUS; return
  fi
  echo "$(date -Is) $tag START est=${gb}GB" >> $STATUS
  python3 proto/scripts/run_local.py f6 --stage largek --csv latency.csv --ns "$N" --ks "$k" \
    --L 1024 --threads "$t" --mat-budget-gb 50 >> $LK/drv_$tag.log 2>&1
  local rc=$?
  rm -rf /dev/shm/p2rag-impl-f6-*-lk_t${t}_N${N}_L1024 2>/dev/null
  if done_point "$tag"; then echo "$(date -Is) $tag OK rc=$rc" >> $STATUS
  else echo "$(date -Is) $tag INCOMPLETE rc=$rc (see drv_$tag.log)" >> $STATUS; fi
}

for k in 16 1024 2048 4096 8192 16384 32768 65536 131072 262144; do run_point 1048576 $k 36; done
for k in 1024 8192 32768 131072; do run_point 4194304 $k 36; done
for k in 1024 16384 131072; do run_point 1048576 $k 1; done
echo "ALL_DONE $(date -Is)"
