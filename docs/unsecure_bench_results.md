# Unsecure Retrieval Benchmark Results

Machine: cs11369a (144 cores)
Binary: `unsecure/bench.c`, compiled with `-O3`, OpenMP enabled
Dim: 1024, topK: 16, embeddings: float32

## Single-core (`taskset -c 0`)

| N | Time |
|---|------|
| 2^17 (131,072) | 276 ms |
| 2^20 (1,048,576) | 1883 ms |

## 96 parallel instances (all cores occupied)

| N | Total wall time | Wall time / 96 |
|---|-----------------|----------------|
| 2^17 (131,072) | 7321 ms | 76 ms |
| 2^20 (1,048,576) | 60927 ms | 635 ms |

Note: wall time / 96 is the average time per bench when all cores are busy simultaneously. It is lower than single-core because concurrent processes better hide memory latency across the full bandwidth.

## Multi-threaded scaling (N=2^17, OMP_NUM_THREADS)

| Threads | Time |
|---------|------|
| 1 | 280 ms |
| 2 | 279 ms |
| 4 | 274 ms |
| 8 | 186 ms |
| 16 | 184 ms |
| 32 | 279 ms |
| 64 | 272 ms |
| 144 | 237 ms |

This workload is memory-bound (512 MB streamed per retrieval at N=2^17). Adding threads gives marginal speedup because all threads compete for the same memory bus. The best observed is ~184 ms at 16 threads.
