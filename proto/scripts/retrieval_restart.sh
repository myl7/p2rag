#!/bin/bash
# Restart-rate measurement (spec measurement 3): 10^4 queries at N=2^18 and
# 2000 at N=2^20, k in {16, 1024}, both variants, split over 6 in-process
# shards (dealer + attempt loop, verification every 128th query).
# Start with: cd ~/app/p2rag-spike && setsid bash proto/scripts/retrieval_restart.sh \
#   > results/nohup_rrestart.out 2>&1 &
cd /home/myl/app/p2rag-spike
mkdir -p results/rrestart
SHARDS=6
run_set () {  # N nq
  local N=$1 nq=$2
  local setup=setup/N${N}
  if [ ! -f $setup/meta.bin ]; then
    ./build/proto/spike_dealer setup --dir $setup --N $N \
      --seed $(od -An -N16 -tx1 /dev/urandom | tr -d ' \n')
  fi
  for k in 16 1024; do
    for v in 0 1; do
      for i in $(seq 0 $((SHARDS - 1))); do
        DELTA_TIE_ONLY=1 DELTA_RESTART_HARNESS=$N:$v:$nq:$k \
          DELTA_SETUP_DIR=$setup DELTA_RH_SHARD=$i:$SHARDS \
          DELTA_RH_SEED0=$((i * 1000003 + v * 1009 + k)) \
          OMP_NUM_THREADS=8 \
          ./build/proto/spike_delta_test \
          > results/rrestart/N${N}_k${k}_v${v}_s${i}.log 2>&1 &
      done
      wait
      grep -h RESTART_HARNESS results/rrestart/N${N}_k${k}_v${v}_s*.log \
        > results/rrestart/N${N}_k${k}_v${v}.summary
      cat results/rrestart/N${N}_k${k}_v${v}.summary
    done
  done
}
# Spec-literal totals: 10^4 queries at 2^18 and 2000 at 2^20,
# split over the 4 (k, variant) combos.
run_set 262144 2500
run_set 1048576 500
echo RESTART_RATE_DONE
