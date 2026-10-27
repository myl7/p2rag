#!/bin/bash
# Retrieval-regime latency matrix (spec_retrieval_selection.md measurement 4):
# N x k{1,16,100,1024} x RTT{0,1,10,33} ms x 5 repeats, both profile
# variants, 36 threads, on the fixed profile table. Resumable: done-tags
# in the CSV are skipped by run_local.py.
# Start with: cd ~/app/p2rag-spike && setsid bash proto/scripts/retrieval_matrix.sh \
#   > results/nohup_rm1.out 2>&1 &
cd /home/myl/app/p2rag-spike
CSV=results/matrix_r1.csv
for N in 16384 65536 262144 1048576; do
  for k in 1 16 100 1024; do
    for v in 0 1; do
      for d in 0.0 0.5 5.0 16.5; do
        python3 proto/scripts/run_local.py single --csv $CSV \
          --protocol delta --N $N --k $k --threads 36 --queries 5 \
          --delay-ms $d --delta-variant $v \
          --tag rm1_N${N}_k${k}_v${v}_t36_d${d}
      done
    done
  done
done
echo RETRIEVAL_MATRIX_DONE
