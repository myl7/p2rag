#!/bin/bash
# Sharded exhaustive-k tie sweep on the profiles:
# N in {512, 1024} x tie modes {0, 2, 3} x 20 seeds, every supported k,
# 6 attempts per case. One shard per (N, mode, seed half) so each block
# reports wrong/exhausted/p per class next to restart_sim.
# Start with: cd ~/app/p2rag-impl && setsid bash proto/scripts/tie_harness.sh \
#   > results/nohup_tie.out 2>&1 &
# PGID lands in results/tie.pgid.
cd /home/myl/app/p2rag-impl
mkdir -p results/tie
echo $$ > results/tie.pgid  # not the setsid group; see shard PGIDs below
LOGDIR=results/tie
SHARDS=()
SEEDS="${P2RAG_TIE_SEEDS_FULL:-0:9 10:19}"
for N in 512 1024; do
  for M in 0 2 3; do
    for S in $SEEDS; do
      tag="N${N}_m${M}_s${S}"
      P2RAG_TIE_ONLY=1 P2RAG_TIE_TEST=full P2RAG_TIE_N=$N \
        P2RAG_TIE_MODE=$M P2RAG_TIE_SEEDS=$S \
        OMP_NUM_THREADS=2 \
        ./build/proto/p2rag_test > $LOGDIR/${tag}.log 2>&1 &
      SHARDS+=($!)
    done
  done
done
PGID=$(ps -o pgid= -p $$ | tr -d ' ')
echo $PGID > results/tie.pgid
echo "launched ${#SHARDS[@]} shards, PGID $PGID"
wait
rm -rf /dev/shm/p2rag-impl-tie-* 2>/dev/null || true
echo TIE_HARNESS_DONE
