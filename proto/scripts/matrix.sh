#!/bin/bash
# Latency matrix: N x k{1,16,100,1024} x RTT{0,1,10,33} ms x 5 repeats,
# 36 threads, on the fixed profile table. Resumable: done-tags in the CSV
# are skipped by run_local.py.
# Start with: cd ~/app/p2rag-impl && setsid bash proto/scripts/matrix.sh \
#   > results/nohup_matrix.out 2>&1 &
cd /home/myl/app/p2rag-impl
python3 proto/scripts/run_local.py matrix --csv results/matrix.csv
echo MATRIX_DONE
