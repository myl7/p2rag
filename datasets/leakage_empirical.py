"""
Empirical leakage analysis for p2RAG's bisection protocol on trec-covid.

Computes:
1. Physical leakage per query (worst-case and empirical entropy)
2. Functional (baseline) leakage
3. Full database size
4. Queries needed for reconstruction
5. Per-step entropy of the count c across many queries

Uses the bisection from Algorithm 3 of the p2RAG paper.
"""

import math
import random
import numpy as np
from collections import Counter
from datasets import load_dataset
from tqdm import tqdm

DATASET = "trec-covid"
NUM_QUERIES = 50  # sample for entropy estimation
SEED = 42
CORPUS_BATCH = 2048

# p2RAG parameters (from the paper, Section 7)
K = 16
XI = K        # ξ = k
F = 32        # precision bits for integer encoding
ELEM_BITS = 64  # 64-bit integers in the encrypted protocol


def load_query_embs(dataset_name: str, cap: int = 10_000) -> np.ndarray:
    config = f"{dataset_name}-queries"
    print(f"Loading queries [{config}] (streaming) ...", flush=True)
    # trec-covid queries only have a "test" split
    ds = load_dataset(
        "CohereLabs/beir-embed-english-v3",
        config,
        split="test",
        streaming=True,
    )
    embs: list = []
    for row in ds:
        embs.append(row["emb"])
        if len(embs) >= cap:
            break
    arr = np.array(embs, dtype=np.float32)
    print(f"  shape: {arr.shape}", flush=True)
    return arr


def stream_corpus_sims(
    dataset_name: str, query_embs: np.ndarray
) -> tuple[np.ndarray, int]:
    config = f"{dataset_name}-corpus"
    print(f"Streaming corpus [{config}] ...", flush=True)
    ds = load_dataset(
        "CohereLabs/beir-embed-english-v3",
        config,
        split="train",
        streaming=True,
    )

    sim_chunks: list[np.ndarray] = []
    total = 0
    batch: list = []

    for row in ds:
        batch.append(row["emb"])
        if len(batch) == CORPUS_BATCH:
            buf = np.array(batch, dtype=np.float32)
            sim_chunks.append(query_embs @ buf.T)
            total += len(batch)
            if total % 20_000 == 0:
                print(f"    streamed {total:,} docs ...", flush=True)
            batch = []
    if batch:
        buf = np.array(batch, dtype=np.float32)
        sim_chunks.append(query_embs @ buf.T)
        total += len(batch)

    sims = np.concatenate(sim_chunks, axis=1)
    print(f"  corpus N={total:,}  sims shape={sims.shape}", flush=True)
    return sims, total


def simulate_bisection_detailed(
    sims: np.ndarray, k: int, xi: int
) -> tuple[int, list[int], list[float]]:
    """
    Simulate Algorithm 3 for one query.

    Returns: (num_steps, list_of_counts, list_of_thresholds)
    """
    N = len(sims)
    k_prime = k + xi
    if N <= k_prime:
        return 1, [N], [0.0]
    step_m = math.ceil(math.log2(N / k_prime))

    d_l, d_r = -1.0, 1.0
    d_k = 0.0

    counts: list[int] = []
    thresholds: list[float] = []

    for step in range(1, step_m + 1):
        c = int(np.sum(sims >= d_k))
        counts.append(c)
        thresholds.append(d_k)

        if step >= step_m:
            break
        if 0 <= c - k <= xi:
            break
        if c > k:
            d_l = d_k
        else:
            d_r = d_k
        d_k = (d_l + d_r) / 2

    return len(counts), counts, thresholds


def entropy_bits(values: list[int]) -> float:
    """Compute Shannon entropy in bits from a list of observed values."""
    n = len(values)
    if n == 0:
        return 0.0
    counts = Counter(values)
    h = 0.0
    for cnt in counts.values():
        p = cnt / n
        if p > 0:
            h -= p * math.log2(p)
    return h


def main() -> None:
    random.seed(SEED)
    np.random.seed(SEED)

    # Load data
    query_embs = load_query_embs(DATASET)
    Q = len(query_embs)
    rng = random.Random(SEED)
    idx = sorted(rng.sample(range(Q), min(NUM_QUERIES, Q)))
    sampled = query_embs[idx]

    sims_all, N = stream_corpus_sims(DATASET, sampled)
    m = query_embs.shape[1]

    # ---- Parameters ----
    k = K
    xi = XI
    k_prime = k + xi
    step_m = math.ceil(math.log2(N / k_prime))
    bits_per_count = math.ceil(math.log2(N + 1))

    print(f"\n{'='*60}")
    print(f"  p2RAG Leakage Analysis on {DATASET}")
    print(f"{'='*60}")
    print(f"  N = {N:,} documents")
    print(f"  m = {m} dimensions")
    print(f"  k = {k}, xi = {xi}, k' = {k_prime}")
    print(f"  step_m = ceil(log2({N}/{k_prime})) = {step_m}")
    print(f"  bits per count = ceil(log2({N}+1)) = {bits_per_count}")
    print()

    # ---- Run bisection for all queries ----
    all_steps: list[int] = []
    # Per-step counts across all queries (step_idx -> list of c values)
    per_step_counts: dict[int, list[int]] = {}

    # Detailed trace for the first query
    first_steps = None
    first_counts = None
    first_thresholds = None

    for qi, q_sims in enumerate(tqdm(sims_all, desc="Bisecting")):
        n_steps, counts, thresholds = simulate_bisection_detailed(q_sims, k, xi)
        all_steps.append(n_steps)
        for t, c in enumerate(counts):
            per_step_counts.setdefault(t, []).append(c)
        if qi == 0:
            first_steps = n_steps
            first_counts = counts
            first_thresholds = thresholds

    # ---- Single query trace ----
    print(f"\n--- Single Query Trace (query #0) ---")
    print(f"  Bisection steps: {first_steps}")
    print(f"  {'Step':>4}  {'Threshold':>12}  {'Count c':>10}  {'c - k':>8}")
    print(f"  {'-'*40}")
    for t, (thr, c) in enumerate(zip(first_thresholds, first_counts)):
        print(f"  {t+1:>4}  {thr:>12.6f}  {c:>10,}  {c - k:>8,}")

    wc_physical = first_steps * bits_per_count
    print(f"\n  Physical leakage (this query):")
    print(f"    {first_steps} steps x {bits_per_count} bits/count = {wc_physical} bits")

    # ---- Aggregate statistics ----
    mean_steps = np.mean(all_steps)
    min_steps = min(all_steps)
    max_steps = max(all_steps)

    print(f"\n--- Aggregate over {len(all_steps)} queries ---")
    print(f"  Bisection steps: mean={mean_steps:.1f}, min={min_steps}, max={max_steps}")

    # ---- Per-step empirical entropy ----
    print(f"\n--- Per-Step Empirical Entropy ---")
    print(f"  {'Step':>4}  {'H(c) bits':>10}  {'max bits':>10}  {'Unique c':>10}  {'c range':>20}")
    print(f"  {'-'*58}")
    total_empirical_entropy = 0.0
    for t in sorted(per_step_counts.keys()):
        vals = per_step_counts[t]
        h = entropy_bits(vals)
        total_empirical_entropy += h
        n_unique = len(set(vals))
        c_min, c_max = min(vals), max(vals)
        print(f"  {t+1:>4}  {h:>10.2f}  {bits_per_count:>10}  {n_unique:>10}  [{c_min:,} - {c_max:,}]")

    # ---- Leakage summary ----
    wc_per_query = step_m * bits_per_count
    wc_mean = mean_steps * bits_per_count
    func_leak = k * m * ELEM_BITS
    full_db = N * m * ELEM_BITS
    queries_recon_wc = math.ceil(full_db / wc_per_query)
    queries_recon_emp = math.ceil(full_db / total_empirical_entropy) if total_empirical_entropy > 0 else float('inf')

    print(f"\n{'='*60}")
    print(f"  LEAKAGE SUMMARY")
    print(f"{'='*60}")
    print()
    print(f"  Physical leakage per query:")
    print(f"    Worst-case (step_m x ceil(log2(N+1))):  {wc_per_query} bits")
    print(f"    Mean actual (mean_steps x bits/count):  {wc_mean:.0f} bits")
    print(f"    Empirical entropy (sum H(c_t)):          {total_empirical_entropy:.1f} bits")
    print()
    print(f"  Functional leakage per query (k docs):")
    print(f"    k x m x {ELEM_BITS} bits = {func_leak:,} bits")
    print()
    print(f"  Full database:")
    print(f"    N x m x {ELEM_BITS} bits = {full_db:,} bits ({full_db / 8 / 1e9:.2f} GB)")
    print()
    print(f"  Ratios:")
    print(f"    Physical / Functional = {wc_per_query / func_leak:.6f}  (1 : {func_leak / wc_per_query:,.0f})")
    print(f"    Physical / Full DB    = {wc_per_query / full_db:.2e}")
    print()
    print(f"  Queries needed for full DB reconstruction (information-theoretic lower bound):")
    print(f"    From worst-case:       {queries_recon_wc:,}")
    print(f"    From empirical entropy: {queries_recon_emp:,}")
    print()

    # ---- Comparison with naive approach ----
    naive_per_query = N * ELEM_BITS  # return all N distances
    print(f"  Comparison with naive (return all N distances):")
    print(f"    Naive leakage per query:  {naive_per_query:,} bits ({naive_per_query / 8 / 1e6:.1f} MB)")
    print(f"    p2RAG physical leakage:   {wc_per_query} bits")
    print(f"    Reduction factor:         {naive_per_query / wc_per_query:,.0f}x")


if __name__ == "__main__":
    main()
