#!/usr/bin/env bash
# P2RAG phase-split bench at 36 threads (socket-0 physical cores).
set -euo pipefail
cd /home/myl/dev/research/impl/p2rag
REPO=$(pwd)
RAW="$REPO/performance/raw_logs_phases"
OUT="$REPO/performance/p2rag_phases_36t.csv"
mkdir -p "$RAW"
echo "n,repeat,dotprod_ms,round_ms,gen_ms,verify_ms,total_ms" > "$OUT"

REPEATS=7
KSTEP=4
CFLAGS="-O3 -fopenmp -Iinclude -DkLambda=16 -DkBlocks=4"
SRCS="src/dcf/dcf.c src/dcf/group/u64.c src/dcf/prg/aes128_mmo.c"
NS="25657 57638 65536 131072 171332 262144"

for n in $NS; do
  tmp="/tmp/retr_phase_${n}.c"
  bin="/tmp/retr_phase_${n}"
  sed "s/#define kN .*/#define kN ${n}/; s/#define kStep .*/#define kStep ${KSTEP}/" src/retrieval.c > "$tmp"
  gcc $CFLAGS "$tmp" $SRCS -lcrypto -o "$bin"
  for r in $(seq 1 $REPEATS); do
    log="$RAW/p2rag_phase_n${n}_r${r}.log"
    OMP_NUM_THREADS=36 taskset -c 0-35 "$bin" > "$log" 2>&1
    dotprod=$(grep -oP 'Dotprod Time: \K[0-9.]+' "$log")
    roundeval=$(grep -oP 'RoundEval Time: \K[0-9.]+' "$log")
    gen=$(grep -oP 'Gen Time: \K[0-9.]+' "$log")
    verify=$(grep -oP 'Verify Time: \K[0-9.]+' "$log")
    total=$(grep -oP 'Total Time: \K[0-9.]+' "$log")
    round_avg=$(python3 -c "print(${roundeval}/${KSTEP})")
    echo "${n},${r},${dotprod},${round_avg},${gen},${verify},${total}" >> "$OUT"
    echo "  n=$n rep=$r -> dotprod=${dotprod} round(avg)=${round_avg} gen=${gen} verify=${verify} total=${total}"
  done
  rm -f "$tmp" "$bin"
done
echo "DONE. CSV: $OUT"
