#!/usr/bin/env bash
# IT-PIR re-measurement driver for cs11369a (results/itpir). Restartable:
# every point whose own CSV (results/itpir/pt_<tag>.csv) already has 20
# valid measured queries is skipped. One run_local.py call per point; each
# holds /home/myl/data/bench.lock (flock) for its timed queries. A point
# whose estimated peak memory exceeds MEM_LIMIT_GB is skipped and logged.
# Start: cd /home/myl/data/itpir && setsid nohup bash run_all.sh >> run_all.log 2>&1 < /dev/null &
set -u
REPO=~/app/p2rag-impl
IT=/home/myl/data/itpir
STATUS=$IT/run_all.status
MEM_LIMIT_GB=140
MAXQ=200       # query cap per point (warm-up plus measured, valid or not)
PASSES=20      # passes over the point list; a pass reruns incomplete points
cd "$REPO" || exit 1
echo "START $(date -Is) pid=$$ pgid=$(ps -o pgid= $$ | tr -d ' ')"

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

# Waits until the co-tenant runnable-thread count (mean of procs_running
# - 1 over 10 s; none of our processes run between points) is <= QUIET,
# so a point does not start into a busy host and spend its query cap on
# invalid queries. Gives up waiting after 3 hours and runs anyway.
QUIET=12
wait_quiet() {
  local i
  for i in $(seq 1 180); do
    local c; c=$(python3 - <<'PY'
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

done_point() {  # tag -> 0 if its CSV has >= 20 valid measured rows
  python3 - "$1" <<'PY'
import csv, os, sys
p = os.path.expanduser("~/app/p2rag-impl/results/itpir/pt_%s.csv" % sys.argv[1])
if not os.path.exists(p): sys.exit(1)
n = sum(1 for r in csv.DictReader(open(p)) if r["point"] == sys.argv[1]
        and r["phase"] == "measured" and r["valid"] == "1")
sys.exit(0 if n >= 20 else 1)
PY
}

run_point() {  # N k threads L
  local N=$1 k=$2 t=$3 L=$4 tag="it_N$1_k$2_t$3_L$4"
  TAGS+=("$tag")
  if done_point "$tag"; then echo "$(date -Is) $tag DONE_ALREADY" >> $STATUS; return; fi
  local gb; gb=$(est_gb "$N" "$k")
  if [ "$gb" -gt $MEM_LIMIT_GB ]; then
    echo "$(date -Is) $tag SKIPPED_MEMORY est=${gb}GB" >> $STATUS; return
  fi
  wait_quiet
  echo "$(date -Is) $tag START est=${gb}GB" >> $STATUS
  # An interrupted earlier run of this point is pruned by run_local.py
  # (its own CSV holds only this point).
  P2RAG_MAX_QUERIES=$MAXQ python3 proto/scripts/run_local.py f6 --stage itpir --csv "pt_$tag.csv" --ns "$N" --ks "$k" \
    --L "$L" --threads "$t" --mat-budget-gb 50 >> $IT/drv_$tag.log 2>&1
  local rc=$?
  rm -rf /dev/shm/p2rag-impl-f6-*-it_t${t}_N${N}_L${L} 2>/dev/null
  if done_point "$tag"; then echo "$(date -Is) $tag OK rc=$rc" >> $STATUS
  else echo "$(date -Is) $tag INCOMPLETE rc=$rc (see drv_$tag.log)" >> $STATUS; fi
}

all_points() {
  # 1. The paper's cost-table grid (L = 512, 36 threads).
  for nk in "16384 16" "16384 100" "65536 16" "65536 1024" "262144 16" "262144 1024" \
            "1048576 16" "1048576 1024" "4194304 16" "4194304 1024"; do
    set -- $nk; run_point "$1" "$2" 36 512
  done
  # 2. L = 1024 at N = 2^20, 36 and 1 thread.
  for k in 16 100 1024; do run_point 1048576 $k 36 1024; done
  for k in 16 100 1024; do run_point 1048576 $k 1 1024; done
  # 3. The large-k grid of the LK sweep (L = 1024); k = 1024 points are shared with 2.
  for k in 2048 4096 8192 16384 32768 65536 131072 262144; do run_point 1048576 $k 36 1024; done
  for k in 1024 8192 32768 131072; do run_point 4194304 $k 36 1024; done
  for k in 16384 131072; do run_point 1048576 $k 1 1024; done
}

# A point that ends incomplete (too many invalid queries) is retried in the
# next pass; DONE_ALREADY points are skipped by run_point.
count_left() {
  local n=0 l
  for l in $(printf '%s\n' "${TAGS[@]}" | sort -u); do
    done_point "$l" || n=$((n + 1))
  done
  echo $n
}
TAGS=()
for pass in $(seq 1 $PASSES); do
  echo "$(date -Is) PASS $pass" >> $STATUS
  all_points
  left=$(count_left)
  echo "$(date -Is) PASS $pass end, $left points left" >> $STATUS
  [ "$left" -eq 0 ] && break
  sleep 600
done
echo "ALL_DONE $(date -Is) left=$(count_left)"
