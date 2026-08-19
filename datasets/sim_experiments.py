"""Accuracy and ablation simulations for P2RAG on real datasets.

Reads the data pieces prepared under datasets/data/<name>/ (corpus_emb.npy,
queries_emb.npy, qrels.tsv, meta.json) and emits two CSVs:

- accuracy.csv: per (piece, query, k) with xi = k:
  containment of the float top-k in the bisection result set, and the
  relevance of the extra documents beyond the float top-k.
- ablation_rounds.csv: per (piece, query, k, xi):
  rounds until bisection first hits k <= c <= k + xi, uncapped (cap 64).

The fixed-point arithmetic reproduces the protocol exactly: embeddings are
truncated to integers with precision f = 32, and every per-dimension product
is truncated as floor(a * b / 2^f) before summation (see Sec. Distance
Calculation of the paper). The vectorized floor(a * b / 2^32) below splits
each operand as v = vh * 2^32 + vl (floor split, vh in {-1, 0, 1}) so the
only wide product al * bl fits exactly in uint64.
"""

import argparse
import csv
import json
import math
import os
from multiprocessing import Pool

import numpy as np

F = 32
SCALE = 1 << F
ROUND_CAP = 64

ACC_KS = [4, 8, 16, 32, 64, 128, 256, 512, 1024, 4096, 8192, 16384]
ABL_KS = [16, 64, 256, 1024]
# xi as a fraction of k: 0, k/4, k/2, k, 2k
ABL_XI_FRACS = [(0, 1), (1, 4), (1, 2), (1, 1), (2, 1)]

DOC_CHUNK = 32768

# Globals shared with fork()ed workers (read-only).
g = {}


def quantize(x: np.ndarray) -> np.ndarray:
    """Truncate toward zero after scaling by 2^f, matching int(x * scale)."""
    return np.trunc(x.astype(np.float64) * SCALE).astype(np.int64)


def split_floor(v: np.ndarray):
    """Floor-split v = vh * 2^32 + vl with 0 <= vl < 2^32."""
    vh = v >> F
    vl = (v - (vh << F)).astype(np.uint64)
    return vh, vl


def int_scores(doc_int: np.ndarray, q_int: np.ndarray) -> np.ndarray:
    """Exact sum_j floor(doc[i][j] * q[j] / 2^32) for each doc row i."""
    bh, bl = split_floor(q_int)
    bh_i = bh.astype(np.int64)
    bl_i = bl.astype(np.int64)
    out = np.empty(doc_int.shape[0], dtype=np.int64)
    for lo in range(0, doc_int.shape[0], DOC_CHUNK):
        a = doc_int[lo : lo + DOC_CHUNK]
        ah, al = split_floor(a)
        t = (ah * bh_i) << F
        t += ah * bl_i
        t += al.astype(np.int64) * bh_i
        t += ((al * bl) >> np.uint64(F)).astype(np.int64)
        out[lo : lo + a.shape[0]] = t.sum(axis=1)
    return out


def float_scores(doc: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Float64 dot products, the reference ranking."""
    out = np.empty(doc.shape[0], dtype=np.float64)
    q64 = q.astype(np.float64)
    for lo in range(0, doc.shape[0], DOC_CHUNK):
        out[lo : lo + DOC_CHUNK] = doc[lo : lo + DOC_CHUNK].astype(np.float64) @ q64
    return out


def bisect_rounds(d: np.ndarray, k: int, xi: int, cap: int):
    """Bisection on integer scores until k <= c <= k + xi.

    c(t) = #{d_j >= t} is non-increasing in t. Returns (rounds, t, c) with
    rounds = -1 if not accepted within cap rounds.
    """
    lo, hi = -SCALE, SCALE
    t = 0
    for r in range(1, cap + 1):
        c = int((d >= t).sum())
        if k <= c <= k + xi:
            return r, t, c
        if c > k + xi:
            lo = t
        else:
            hi = t
        t = (lo + hi) // 2
        if lo + 1 >= hi:
            # Integer interval exhausted; no threshold can separate further.
            return -1, t, c
    return -1, t, c


def rel_threshold(grade_scale: str) -> int:
    return 2 if "0-3" in grade_scale else 1


def process_query(qi: int):
    d_int = int_scores(g["doc_int"], g["q_int"][qi])
    d_flt = float_scores(g["doc"], g["q"][qi])
    n = d_int.shape[0]
    order = np.argsort(-d_flt, kind="stable")
    qrel = g["qrels"].get(qi, {})
    thr = g["rel_thr"]

    acc_rows = []
    for k in ACC_KS:
        xi = k
        if 2 * k > n:
            continue
        # Uncapped (cap 64) so any fixed-S rule can be evaluated post hoc:
        # a query is accepted within S rounds iff rounds <= S.
        s = max(math.ceil(math.log2(n / (k + xi))), 0)
        rounds, t, c = bisect_rounds(d_int, k, xi, ROUND_CAP)
        accepted = rounds > 0
        if accepted:
            retrieved = set(np.flatnonzero(d_int >= t).tolist())
            float_topk = set(order[:k].tolist())
            containment = len(retrieved & float_topk) / k
            extras = retrieved - float_topk
            extra_grades = [qrel.get(j, 0) for j in extras]
            extra_rel = (
                sum(1 for v in extra_grades if v >= thr) / len(extras)
                if extras
                else float("nan")
            )
            extra_mean = (
                sum(extra_grades) / len(extras) if extras else float("nan")
            )
            # Judged-only view: sparse qrels make unjudged docs count as
            # irrelevant above; within judged docs the comparison against the
            # float top-k's own judged precision is unbiased.
            ej = [qrel[j] for j in extras if j in qrel]
            tj = [qrel[j] for j in float_topk if j in qrel]
            n_ej, n_ejrel = len(ej), sum(1 for v in ej if v >= thr)
            n_tj, n_tjrel = len(tj), sum(1 for v in tj if v >= thr)
        else:
            containment = extra_rel = extra_mean = float("nan")
            n_ej = n_ejrel = n_tj = n_tjrel = -1
        acc_rows.append(
            (g["name"], qi, k, s, rounds, int(accepted), c, containment,
             len(extras) if accepted else -1, extra_rel, extra_mean,
             n_ej, n_ejrel, n_tj, n_tjrel)
        )

    abl_rows = []
    for k in ABL_KS:
        for num, den in ABL_XI_FRACS:
            xi = (k * num) // den
            if k + xi > n:
                continue
            s = max(math.ceil(math.log2(n / (k + xi))), 0)
            rounds, _, c = bisect_rounds(d_int, k, xi, ROUND_CAP)
            abl_rows.append((g["name"], qi, k, xi, s, rounds, c))
    return acc_rows, abl_rows


def load_piece(data_dir: str, name: str):
    d = os.path.join(data_dir, name)
    meta = json.load(open(os.path.join(d, "meta.json")))
    doc = np.load(os.path.join(d, "corpus_emb.npy"))
    q = np.load(os.path.join(d, "queries_emb.npy"))
    qrels = {}
    with open(os.path.join(d, "qrels.tsv")) as f:
        for line in f:
            qi, di, grade = line.split()
            # TREC-style qrels may carry -1 for unjudged; treat as irrelevant.
            qrels.setdefault(int(qi), {})[int(di)] = max(int(grade), 0)
    g.clear()
    g.update(
        name=name, meta=meta, doc=doc, q=q, qrels=qrels,
        doc_int=quantize(doc), q_int=quantize(q),
        rel_thr=rel_threshold(meta["grade_scale"]),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.path.join(os.path.dirname(__file__), "data"))
    ap.add_argument("--out-dir", default=os.path.join(os.path.dirname(__file__), "results"))
    ap.add_argument("--pieces", nargs="*", default=None)
    ap.add_argument("--procs", type=int, default=16)
    args = ap.parse_args()

    pieces = args.pieces or sorted(os.listdir(args.data_dir))
    os.makedirs(args.out_dir, exist_ok=True)
    acc_path = os.path.join(args.out_dir, "accuracy.csv")
    abl_path = os.path.join(args.out_dir, "ablation_rounds.csv")
    with open(acc_path, "w", newline="") as fa, open(abl_path, "w", newline="") as fb:
        wa, wb = csv.writer(fa), csv.writer(fb)
        wa.writerow(["piece", "query", "k", "s", "rounds", "accepted", "c",
                     "containment", "extra_count", "extra_rel_frac", "extra_mean_grade",
                     "extra_judged", "extra_judged_rel", "topk_judged", "topk_judged_rel"])
        wb.writerow(["piece", "query", "k", "xi", "s", "rounds", "c"])
        for name in pieces:
            print(f"== {name}", flush=True)
            load_piece(args.data_dir, name)
            nq = g["q"].shape[0]
            with Pool(args.procs) as pool:
                for acc_rows, abl_rows in pool.imap(process_query, range(nq)):
                    wa.writerows(acc_rows)
                    wb.writerows(abl_rows)
            fa.flush()
            fb.flush()
            print(f"   done {nq} queries", flush=True)
    print(f"wrote {acc_path}\nwrote {abl_path}")


if __name__ == "__main__":
    main()
