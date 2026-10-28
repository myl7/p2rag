#!/bin/bash
# Restart-rate measurement: 10^4 queries at N=2^18 and 2000 at N=2^20,
# k in {16, 1024}, split over 6 in-process shards (dealer + attempt loop,
# verification every 128th query).
# Start with: cd ~/app/p2rag-impl && setsid bash proto/scripts/restart_harness.sh \
#   > results/nohup_restart.out 2>&1 &
cd /home/myl/app/p2rag-impl
mkdir -p results/restart
SHARDS=6
run_set () {  # N nq
  local N=$1 nq=$2
  local setup=setup/N${N}
  if [ ! -f $setup/public.bin ]; then
    ./build/proto/p2rag_dealer setup --dir $setup --N $N \
      --seed $(od -An -N16 -tx1 /dev/urandom | tr -d ' \n')
  fi
  for k in 16 1024; do
    for i in $(seq 0 $((SHARDS - 1))); do
      P2RAG_TIE_ONLY=1 P2RAG_RESTART_HARNESS=$N:$nq:$k \
        P2RAG_SETUP_DIR=$setup P2RAG_RH_SHARD=$i:$SHARDS \
        P2RAG_RH_SEED0=$((i * 1000003 + k)) \
        OMP_NUM_THREADS=8 \
        ./build/proto/p2rag_test \
        > results/restart/N${N}_k${k}_s${i}.log 2>&1 &
    done
    wait
    grep -h RESTART_HARNESS results/restart/N${N}_k${k}_s*.log \
      > results/restart/N${N}_k${k}.summary
    cat results/restart/N${N}_k${k}.summary
  done
  rm -rf /dev/shm/p2rag-impl-rh-* 2>/dev/null || true
}
run_set 262144 10000
run_set 1048576 2000
echo RESTART_HARNESS_DONE
