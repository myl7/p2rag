# P2RAG beta-server spike (`proto/`)

A minimal two-party prototype of the server-driven Boolean threshold search
for P2RAG (spec: `.agents/spike_beta_server.md`). Two server processes hold
additive/XOR shares and return the exact top-k over shared embeddings; a
trusted dealer writes all correlated randomness to the servers' disks
before the timed run.

The DCF is [myl7/fss](https://github.com/myl7/fss) **release 1.3.0**
(tag `v1.3.0`, commit `5c5605f`), vendored at `third_party/fss/include`
and compiled as CUDA host code in `src/dcf_wrap.cu` (host-only, AES-NI).
The repo's old DCF code under `include/fss` and `src/dcf*` is not used by
proto and is left untouched.

## Layout

- `src/dcf_wrap.{h,cu}` — the only place the fss library is touched
  (Dcf<32, Uint<uint32_t>, Aes128MmoRaw<4>, uint32_t>; a 35-bit variant for
  the microbenchmark), so a GPU path can be added behind the same wrapper.
- `src/bench_dcf.cpp` — DCF microbenchmark (spike_dcf_bench).
- `src/common.{h,cpp}` — parameters, fixed-point helpers, plaintext top-k,
  tiny JSON writer, argv helpers.
- `src/prng.{h,cpp}` — AES-128-CTR keystream (OpenSSL, AES-NI) with seeking,
  used by the dealer for all bulk randomness.
- `src/transport.{h,cpp}` — TCP transport + delay/bandwidth shim +
  per-phase byte/round/wait counters. One framed message = one round.
- `src/preproc.{h,cpp}` — per-query preprocessing material: binary layout,
  writing and the consuming cursor (single use enforced, full consumption
  asserted).
- `src/dealer.{h,cpp}` — setup (X, [B], E) and per-query material
  generation ([a], [Ba] in one B sweep, Beaver triples, daBits, DCF keys,
  scalar-vector triples).
- `src/gadgets.{h,cpp}` — batched Beaver AND, A2B (Sklansky prefix adder,
  195 ANDs, depth 7), B2A with daBits, DCF comparison, round D
  scalar-vector ANDs (baseline and round-reduced).
- `src/protocol.{h,cpp}` — the per-server query execution (phases 1-3,
  final) and stats.
- `src/main_dealer.cpp`, `main_server.cpp`, `main_user.cpp` — the binaries.
- `src/main_test.cpp` — unit + e2e tests (both parties on loopback TCP).
- `scripts/rsync.sh` — push the repo to cs11369a:~/app/p2rag-spike (stamps
  GIT_HASH).
- `scripts/run_local.py` — driver: correctness sweeps and the measurement
  matrix, both servers on cs11369a with numactl pinning.
- `scripts/cross_run.py` — S0 on cs11369a, S1 on cs659b.
- `scripts/summarize.py` — CSV -> markdown tables for summary.md.
- `scripts/w5_summarize.py` — spike 2b final aggregation: delta CPU/GPU
  matrices + beta side-by-side (`raw/matrix_d2.csv matrix_g2.csv
  matrix_b1_cs2.csv`).

## Build (on cs11369a)

```
./proto/scripts/rsync.sh
ssh cs11369a
cd ~/app/p2rag-spike
cmake -B build -DBUILD_TESTING=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build --target spike_dealer spike_server spike_user spike_test -j
```

Binaries land in `build/proto/`.

## Tests

```
ssh cs11369a ./build/proto/spike_test
```

Covers: the A2B adder plan (count/depth + plaintext simulation), the
Z_{2^127} DCF reconstruction and low-bit-XOR-share trick, batched Beaver
AND, A2B, B2A, the DCF comparison gadget, one search iteration, the full
search in both modes, k in {1, N/2, N-1, N}, and an end-to-end run at
N = 2^14 through the real Server path.

## Running one query by hand

```
D=/dev/shm/p2rag-demo
./build/proto/spike_dealer setup   --dir $D --N 16384 --seed <32 hex>
./build/proto/spike_dealer queries --dir $D --N 16384 --k 16 --mode 0 \
    --queries 1 --seed <32 hex>
# S0 (NUMA node 0, physical cores 0-35)
numactl --physcpubind=0-35 --membind=0 ./build/proto/spike_server \
    --party 0 --setup-dir $D --N 16384 --k 16 --queries 1 \
    --peer-port 24680 --user-port 24681 --threads 36 --test 1 --out /tmp/s0.jsonl &
# S1 (NUMA node 1, physical cores 36-71)
numactl --physcpubind=36-71 --membind=1 ./build/proto/spike_server \
    --party 1 --setup-dir $D --N 16384 --k 16 --queries 1 \
    --peer-host 127.0.0.1 --peer-port 24680 --user-port 24682 \
    --threads 36 --test 1 --delay-ns 500000 --out /tmp/s1.jsonl &
./build/proto/spike_user --port0 24681 --port1 24682 --queries 1 \
    --N 16384 --k 16 --x-file $D/X.bin
```

`--delay-ns` is the one-way shim delay; `--bw-bytes-per-s` the shim
bandwidth (0 = unlimited). The user verifies the opened sel against the
plaintext top-k and exits non-zero on any mismatch.

## Reproducing the measurements

All runs go through the driver, which checks load (< 40) and free memory
before each batch, generates fresh material per run, pins S0/S1 to NUMA
nodes 0/1 with `numactl`, and appends one CSV row per query per party.

```
# correctness sweeps (100/20 random queries per N, ties, k edges, mode 1)
python3 proto/scripts/run_local.py correctness --csv results/correctness.csv
# full matrix: N x {k=16,1024} x {1,36 threads} x {0,0.5,5,16.5} ms delay
python3 proto/scripts/run_local.py matrix --csv results/matrix.csv
# bandwidth points at N=2^18, 36 threads (10 Gbps / 1 Gbps)
python3 proto/scripts/run_local.py matrix --csv results/matrix_bw.csv --ns 262144 ...
# cross-machine sanity run (S0 here, S1 on cs659b, 16 threads each)
python3 proto/scripts/cross_run.py --csv results/cross.csv
# round-reduced mode (stage 3)
python3 proto/scripts/run_local.py matrix --csv results/matrix_opt.csv --mode 1
```

Pull results back to the repo with
`rsync -a cs11369a:app/p2rag-spike/results/ .agents/spike_results/raw/` and
regenerate the tables with `python3 proto/scripts/summarize.py`.

## Not implemented (out of scope)

Range check on p; key release and PIR for texts; user client logic beyond
sending [p] (+ verification); malicious-user handling; replacing the
dealer with OT.
