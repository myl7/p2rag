#!/bin/bash
# Revision 3 V2 tuning grid (<= 12 configs), per the spec:
#   h1 in {1,2}, sigma2 in {1,2}, m3 in {128,256,512}, h3 in {1,2},
#   C3 factor in {4,6}, C4 factor in {2,3}.
# Measured: N=2^18 k in {16,1024} RTT {0,1,10} ms, 5 repeats;
#           N=2^20 k in {16,1024} RTT 10 ms, 5 repeats.
# Compare with V0 numbers from matrix_d2.csv at the same points.
# mean(C3) = N*sigma2/m1; mean(C4) = mean(C3)/(2*h3+1).
cd /home/myl/app/p2rag-spike
CSV=results/v2_tune.csv
[ -f $CSV ] || python3 proto/scripts/run_local.py single --csv $CSV --protocol delta \
  --N 16 --k 16 --queries 0 2>/dev/null  # ensure file exists (header row via first real run)

run_cfg() {
  local h1=$1 s2=$2 m3=$3 h3=$4 c3f=$5 c4f=$6
  local tag="v2t_h1-${h1}_s2-${s2}_m3-${m3}_h3-${h3}_c3f-${c3f}_c4f-${c4f}"
  # N=2^18: m1=512
  local m1=512 N=262144
  local cap3=$(( c3f * N * s2 / m1 ))
  local capf=$(( c4f * N * s2 / m1 / (2*h3+1) ))
  [ $capf -lt 8 ] && capf=8
  local D="--delta-variant 2 --delta-m1 $m1 --delta-h1 $h1 --delta-sigma2 $s2 --delta-m3 $m3 --delta-h3 $h3 --delta-cap3 $cap3 --delta-capf $capf"
  for k in 16 1024; do
    for d in 0.0 0.5 5.0; do
      python3 proto/scripts/run_local.py single --csv $CSV --protocol delta \
        --N $N --k $k --threads 36 --queries 5 --delay-ms $d $D \
        --tag ${tag}_N18_k${k}_d${d}
    done
  done
  # N=2^20: m1=512
  N=1048576
  cap3=$(( c3f * N * s2 / m1 ))
  capf=$(( c4f * N * s2 / m1 / (2*h3+1) ))
  [ $capf -lt 8 ] && capf=8
  D="--delta-variant 2 --delta-m1 $m1 --delta-h1 $h1 --delta-sigma2 $s2 --delta-m3 $m3 --delta-h3 $h3 --delta-cap3 $cap3 --delta-capf $capf"
  for k in 16 1024; do
    python3 proto/scripts/run_local.py single --csv $CSV --protocol delta \
      --N $N --k $k --threads 36 --queries 5 --delay-ms 5.0 $D \
      --tag ${tag}_N20_k${k}_d5.0
  done
}

run_cfg 2 2 128 1 4 2
run_cfg 2 2 128 2 6 2
run_cfg 2 2 256 1 4 2
run_cfg 2 2 256 2 4 3
run_cfg 2 2 512 1 4 2
run_cfg 2 2 512 2 6 3
run_cfg 2 2 256 2 6 2
run_cfg 2 2 128 1 6 3
run_cfg 2 2 512 1 6 2
run_cfg 1 2 256 2 4 2
run_cfg 2 1 256 2 4 2
run_cfg 2 2 256 2 4 2
echo V2_TUNE_DONE
