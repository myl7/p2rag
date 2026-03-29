# Unsecure RAG Retrieval Benchmark — Design Spec

Date: 2026-03-29

## Overview

A single-threaded C benchmark in `unsecure/bench.c` that measures the wall time of one RAG retrieval: dot-product distance between a query vector and every document vector, full sort, and topK ID extraction. This serves as the plain baseline against the privacy-preserving retrieval in `src/retrieval.c`.

## Parameters

| Parameter | Source | Default |
|-----------|--------|---------|
| N (number of docs) | `BENCH_N` env var | 131072 (2^17) |
| topK | `BENCH_TOPK` env var | 10 |
| Embedding dimension | Compile-time constant `kDim` | 1024 |
| Element type | — | `float` (float32) |

## File Layout

```
unsecure/
  bench.c        # benchmark source
CMakeLists.txt   # add unsecure_bench target (existing file, modified)
```

## Data Layout

All data heap-allocated:

- `float *query` — single query vector of length `kDim`
- `float *docs` — N document vectors, row-major `[N][kDim]`
- `Entry *entries` — scratch array of `{float score; int id;}`, length N

## Retrieval Flow (timed region)

1. For each doc `i` in `0..N-1`: compute `score = dot(query, docs[i*kDim])` via a scalar loop over `kDim`, store `entries[i] = {score, i}`.
2. `qsort(entries, N, sizeof(Entry), cmp_desc)` — sort descending by score.
3. Read `entries[0..topK-1].id` into a result array.

`clock_gettime(CLOCK_REALTIME)` brackets steps 1-3.

## Output

```
Unsecure Retrieval Benchmark
N: <N>
topK: <topK>
Dim: 1024
Time: <ms> ms
Top-<topK> IDs: <id0> <id1> ...
```

IDs are printed to prevent the compiler from optimizing away the result.

## Build

New CMake target added to the root `CMakeLists.txt`:

```cmake
add_executable(unsecure_bench unsecure/bench.c)
```

No extra dependencies. Outputs to `/build` per project convention.

## Env Var Parsing

`getenv("BENCH_N")` and `getenv("BENCH_TOPK")`. If absent or unparseable, use defaults. Parsed with `strtol`.

## Data Generation

Random `float` vectors generated with `rand() / (float)RAND_MAX`, seeded with a fixed seed (114514, matching `retrieval.c`) for reproducibility.
