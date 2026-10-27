#!/bin/bash
# Sharded exhaustive-k tie sweep on the profiles (spec test 2):
# N in {512, 1024} x tie modes {0, 2, 3} x variants {r12, r14} x 20 seeds,
# every k, 6 attempts per case. One shard per (N, mode, variant, seed half)
# so each block reports wrong/exhausted/p per class next to restart_sim.
# Start with: cd ~/app/p2rag-spike && setsid bash proto/scripts/retrieval_tie.sh \
#   > results/nohup_rtie.out 2>&1 &
# PGID lands in results/rtie.pgid.
cd /home/myl/app/p2rag-spike
mkdir -p results/rtie
echo $$ > results/rtie.pgid  # not the setsid group; see shard PGIDs below
LOGDIR=results/rtie
SHARDS=()
for N in 512 1024; do
  for M in 0 2 3; do
    for V in 0 1; do
      for S in "0:9" "10:19"; do
        tag="N${N}_m${M}_v${V}_s${S}"
        DELTA_TIE_ONLY=1 DELTA_TIE_TEST=full DELTA_TIE_N=$N \
          DELTA_TIE_MODE=$M DELTA_TIE_VARIANT=$V DELTA_TIE_SEEDS=$S \
          OMP_NUM_THREADS=2 \
          ./build/proto/spike_delta_test > $LOGDIR/${tag}.log 2>&1 &
        SHARDS+=($!)
      done
    done
  done
done
PGID=$(ps -o pgid= -p $$ | tr -d ' ')
echo $PGID > results/rtie.pgid
echo "launched ${#SHARDS[@]} shards, PGID $PGID"
wait
echo TIE_MATRIX_DONE
