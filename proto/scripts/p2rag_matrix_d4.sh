#!/bin/bash
# Final CPU matrix with the winning nested-sampling-final-stage config
# (decision 2026-10-26): h1=1, sigma2=2, m3=256, h3=2, C3 factor 4,
# C4 factor 2. Full grid + bandwidth points, on the fixed dealer.
cd /home/myl/app/p2rag-spike
CSV=results/matrix_d4.csv
for N in 16384 65536 262144 1048576; do
  m1=$(( N / 64 )); [ $m1 -gt 512 ] && m1=512
  cap3=$(( 4 * N * 2 / m1 ))
  capf=$(( 2 * N * 2 / m1 / 5 )); [ $capf -lt 8 ] && capf=8
  m3=256; [ $m3 -gt $N ] && m3=$N
  D="--delta-variant 2 --delta-m1 $m1 --delta-h1 1 --delta-sigma2 2 --delta-m3 $m3 --delta-h3 2 --delta-cap3 $cap3 --delta-capf $capf"
  for k in 16 1024; do
    for t in 1 36; do
      for d in 0.0 0.5 5.0 16.5; do
        python3 proto/scripts/run_local.py single --csv $CSV --protocol delta \
          --N $N --k $k --threads $t --queries 5 --delay-ms $d $D \
          --tag dm4_N${N}_k${k}_t${t}_d${d}
      done
    done
  done
done
# Bandwidth points at N=2^18, 36 threads, k=16.
N=262144; m1=512; cap3=$(( 4 * N * 2 / m1 )); capf=$(( 2 * N * 2 / m1 / 5 ))
D="--delta-variant 2 --delta-m1 $m1 --delta-h1 1 --delta-sigma2 2 --delta-m3 256 --delta-h3 2 --delta-cap3 $cap3 --delta-capf $capf"
for d in 0.0 5.0; do
  for bw in 10000 1000; do
    python3 proto/scripts/run_local.py single --csv $CSV --protocol delta \
      --N $N --k 16 --threads 36 --queries 5 --delay-ms $d --bw-mbps $bw $D \
      --tag dm4_N${N}_k16_t36_d${d}_bw${bw}
  done
done
echo D4_MATRIX_DONE
