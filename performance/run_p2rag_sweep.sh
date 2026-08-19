#!/usr/bin/env bash
# P2RAG server-time sweep on cs11369a. Reproduces the akprag.csv (N,k') grid as the
# same-hardware reference point. Server time = retrieval.c "Total Time" (excludes user Gen).
# kStep = ceil(log2(N/k')) = n_pow2 - k_pow2 (exact for powers of two).
set -euo pipefail
cd "$(dirname "$0")/.."            # repo root: impl/p2rag
REPO=$(pwd)
RAW="$REPO/performance/raw_logs"
OUT="$REPO/performance/akprag_cs11369a.csv"
mkdir -p "$RAW"
echo "n_pow2,k_pow2,time_ms" > "$OUT"
REPEATS=7
CFLAGS="-O3 -fopenmp -Iinclude -DkLambda=16 -DkBlocks=4"
SRCS="src/dcf/dcf.c src/dcf/group/u64.c src/dcf/prg/aes128_mmo.c"

run_point() {
  local n=$1 k=$2
  local S=$(( n - k ))
  local N=$(( 1 << n ))
  local tmp="/tmp/retr_${n}_${k}.c" bin="/tmp/retr_${n}_${k}"
  sed "s/#define kN .*/#define kN ${N}/; s/#define kStep .*/#define kStep ${S}/" src/retrieval.c > "$tmp"
  gcc $CFLAGS "$tmp" $SRCS -lcrypto -o "$bin"
  for r in $(seq 1 $REPEATS); do
    local log="$RAW/p2rag_n${n}_k${k}_r${r}.log"
    OMP_NUM_THREADS=96 taskset -c 0-95 "$bin" > "$log" 2>&1
    local ms; ms=$(grep -oP 'Total Time: \K[0-9.]+' "$log")
    echo "${n},${k},${ms}" >> "$OUT"
    echo "  n=$n k=$k S=$S rep=$r -> ${ms} ms"
  done
  rm -f "$tmp" "$bin"
}

echo "=== Block A: vary N at k'=16 (k_pow2=4) ==="
for n in 14 15 16 17 18 19 20; do run_point "$n" 4; done
echo "=== Block B: vary k' at N=2^17 (n_pow2=17) ==="
for k in 0 1 2 3 4 5 6 7 8 9 10; do run_point 17 "$k"; done
echo "DONE. CSV: $OUT"
