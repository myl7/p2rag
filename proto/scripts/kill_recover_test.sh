#!/usr/bin/env bash
# Kill-and-recover test for the delta material lifecycle:
# 1. Start a driver run at N=2^18 (dealer ~20 s) and SIGTERM it at 3 s,
#    mid-generation, so material is present at kill time.
# 2. Assert no material directory is left (signal handler cleaned up).
# 3. Create a stale dir with a dead pid; run one small query; assert the
#    stale dir was removed and no dirs remain afterwards.
set -u
HOST="${1:-cs11369a}"
DIR=/dev/shm/p2rag-delta-999999
echo "== kill test (N=2^18, SIGTERM at 3s)"
ssh "$HOST" 'cd ~/app/p2rag-spike; rm -f results/kr_kill.csv
  python3 proto/scripts/run_local.py single --csv results/kr_kill.csv \
    --protocol delta --N 262144 --k 16 --threads 8 --queries 1 &
  DRV=$!
  sleep 3
  kill -TERM $DRV 2>/dev/null
  wait $DRV 2>/dev/null
  sleep 1
  if ls -d /dev/shm/p2rag-delta-[0-9]* >/dev/null 2>&1; then
    echo LEAK_FOUND; ls -d /dev/shm/p2rag-delta-[0-9]*
  else
    echo CLEAN_AFTER_KILL
  fi'
echo "== stale-dir test"
ssh "$HOST" "mkdir -p $DIR && dd if=/dev/zero of=$DIR/junk bs=1M count=8 status=none && \
  cd ~/app/p2rag-spike && rm -f results/kr_stale.csv && python3 proto/scripts/run_local.py single \
    --csv results/kr_stale.csv --protocol delta --N 16384 --k 16 --threads 8 \
    --queries 1 2>&1 | grep -E 'cleaned|verify|FAIL' ;
  { [ -d $DIR ] && echo STALE_STILL_THERE || echo STALE_REMOVED; }
  if ls -d /dev/shm/p2rag-delta-[0-9]* >/dev/null 2>&1; then
    echo DIRS_LEFT; ls -d /dev/shm/p2rag-delta-[0-9]*
  else
    echo NO_DIRS_LEFT
  fi"
