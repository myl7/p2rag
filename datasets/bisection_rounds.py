"""
Empirically count bisection rounds needed to find top-k documents
for k in [16..32], using the p2RAG bisection algorithm (Algorithm 3).

Datasets: nfcorpus, fiqa, trec-covid, quora, msmarco
Queries sampled: 100 per dataset

Memory strategy: never materialise the full corpus embedding matrix.
Stream corpus in batches; keep only the (n_queries, N) similarity scores.
"""

import math
import random
import numpy as np
from datasets import load_dataset, get_dataset_split_names
from tqdm import tqdm

DATASETS = [
    "nfcorpus",
    "fiqa",
    "trec-covid",
    "quora",
    "trec-news",
]
K_VALUES = list(range(16, 33))
NUM_QUERIES = 100
SEED = 42
CORPUS_BATCH = 2048  # docs per batch during corpus streaming


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def safe_splits(dataset_name: str, suffix: str) -> list[str]:
    """Return split names for a config, excluding the synthetic 'all' split."""
    config = f"{dataset_name}-{suffix}"
    return [
        s for s in get_dataset_split_names("CohereLabs/beir-embed-english-v3", config)
        if s != "all"
    ]


def load_query_embs(dataset_name: str, cap: int = 10_000) -> np.ndarray:
    """Load up to `cap` query embeddings as (Q, 1024) float32.

    Prefers smaller evaluation splits (test > dev > train) so we don't stream
    through msmarco's 500K-row train split just to sample 100 queries.
    """
    config = f"{dataset_name}-queries"
    print(f"  Loading queries [{config}] ...", flush=True)
    available = safe_splits(dataset_name, "queries")
    # Prefer evaluation splits; fall back to train if nothing else exists.
    preferred = [s for s in ("test", "dev", "train") if s in available]
    splits = preferred if preferred else available

    embs: list = []
    for split in splits:
        ds = load_dataset(
            "CohereLabs/beir-embed-english-v3",
            config,
            split=split,
            streaming=True,
        )
        for row in ds:
            embs.append(row["emb"])
            if len(embs) >= cap:
                break
        if len(embs) >= cap:
            break
    arr = np.array(embs, dtype=np.float32)
    print(f"    {arr.shape}", flush=True)
    return arr


def stream_corpus_sims(
    dataset_name: str,
    query_embs: np.ndarray,
) -> tuple[np.ndarray, int]:
    """
    Stream corpus docs in batches; return (n_queries, N) similarity matrix
    and the actual corpus size N used.

    Never holds more than CORPUS_BATCH doc embeddings in memory at once.
    """
    config = f"{dataset_name}-corpus"
    print(f"  Streaming corpus [{config}] ...", flush=True)
    splits = safe_splits(dataset_name, "corpus")

    sim_chunks: list[np.ndarray] = []  # each (n_queries, batch_size)
    total = 0

    for split in splits:
        ds = load_dataset(
            "CohereLabs/beir-embed-english-v3",
            config,
            split=split,
            streaming=True,
        )
        batch: list = []
        for row in ds:
            batch.append(row["emb"])
            if len(batch) == CORPUS_BATCH:
                buf = np.array(batch, dtype=np.float32)   # (B, 1024)
                sim_chunks.append(query_embs @ buf.T)     # (Q, B)
                total += len(batch)
                batch = []
        if batch:
            buf = np.array(batch, dtype=np.float32)
            sim_chunks.append(query_embs @ buf.T)
            total += len(batch)

    sims = np.concatenate(sim_chunks, axis=1)  # (Q, N)
    print(f"    corpus N={total:,}  sims {sims.shape}", flush=True)
    return sims, total


# ---------------------------------------------------------------------------
# Bisection simulation
# ---------------------------------------------------------------------------

def simulate_bisection(sims: np.ndarray, k: int) -> int:
    """
    Simulate Algorithm 3 for one query.

    sims: (N,) dot-product similarities (higher = more similar)
    k:    target top-k;  xi = k per paper
    Returns number of bisection steps taken.
    """
    N = len(sims)
    xi = k
    if N <= k + xi:
        return 1
    step_m = math.ceil(math.log2(N / (k + xi)))

    d_l, d_r = -1.0, 1.0   # l2-normalised → dot products in [-1, 1]
    d_k = 0.0

    for step in range(1, step_m + 1):
        c = int(np.sum(sims >= d_k))
        if step >= step_m:
            return step
        if 0 <= c - k <= xi:
            return step
        if c > k:
            d_l = d_k
        else:
            d_r = d_k
        d_k = (d_l + d_r) / 2

    return step_m


# ---------------------------------------------------------------------------
# Per-dataset runner
# ---------------------------------------------------------------------------

def run_dataset(dataset_name: str) -> tuple[dict, int]:
    query_embs = load_query_embs(dataset_name)   # (Q, 1024)
    Q = len(query_embs)

    rng = random.Random(SEED)
    idx = sorted(rng.sample(range(Q), min(NUM_QUERIES, Q)))
    sampled = query_embs[idx]                    # (≤100, 1024)

    sims_all, N = stream_corpus_sims(dataset_name, sampled)

    results: dict[int, list[int]] = {k: [] for k in K_VALUES}
    for q_sims in tqdm(sims_all, desc=f"  bisecting", leave=False):
        for k in K_VALUES:
            results[k].append(simulate_bisection(q_sims, k))

    return results, N


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def print_table(title: str, rows: list[tuple[str, list]], col_names: list[str]) -> None:
    col_w = 14
    header = "".join(f"{c:>{col_w}}" for c in col_names)
    print(f"\n{title}")
    print(f"{'k':>4}  {header}")
    print("-" * (6 + col_w * len(col_names)))
    for label, vals in rows:
        print(f"{label:>4}  " + "".join(f"{v:>{col_w}}" for v in vals))


def main() -> None:
    random.seed(SEED)
    np.random.seed(SEED)

    all_results: dict[str, dict] = {}
    corpus_sizes: dict[str, int] = {}

    for ds_name in DATASETS:
        print(f"\n{'='*50}\n  {ds_name}\n{'='*50}")
        results, N = run_dataset(ds_name)
        all_results[ds_name] = results
        corpus_sizes[ds_name] = N

    # Empirical table: mean (min-max)
    emp_rows = []
    for k in K_VALUES:
        vals = []
        for ds in DATASETS:
            r = all_results[ds][k]
            vals.append(f"{np.mean(r):.1f}({min(r)}-{max(r)})")
        emp_rows.append((f"k={k}", vals))
    print_table("Empirical rounds  mean(min-max)", emp_rows, DATASETS)

    # Theoretical upper bound
    th_rows = []
    for k in K_VALUES:
        vals = []
        for ds in DATASETS:
            N = corpus_sizes[ds]
            sm = math.ceil(math.log2(N / (2 * k))) if N > 2 * k else 1
            vals.append(str(sm))
        th_rows.append((f"k={k}", vals))
    print_table("Theoretical step_m = ceil(log2(N/2k))", th_rows, DATASETS)

    print(f"\nCorpus N used: { {d: f'{corpus_sizes[d]:,}' for d in DATASETS} }")


if __name__ == "__main__":
    main()
