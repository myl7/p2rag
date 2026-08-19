"""Compose P2RAG per-query server time from measured phase costs.

T(N, k) = dotprod(N) + (S + 1) * round(N) + verify(N),
S = max(ceil(log2(N / (k + xi))), S_FLOOR), xi = k (default).

The S_FLOOR term covers acceptance intervals that lie inside dense regions
of the distance distribution, where the uniform-bisection estimate
ceil(log2(N/(k+xi))) undershoots the rounds needed. Across the 6 datasets
and k = 16..16384 (4400 query points), the maximum observed
rounds-to-acceptance is 9 with zero failures at cap 64, so S_FLOOR = 10.

Reads p2rag_phases_36t.csv, writes p2rag_36t.csv.
"""

import math
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
S_FLOOR = 10

DATASETS = [
    ("scidocs", 25657),
    ("fiqa", 57638),
    ("esci-65536", 65536),
    ("esci-131072", 131072),
    ("trec-covid", 171332),
    ("lotte-science-262144", 262144),
]
MAIN_KS = [4, 8, 16, 32, 64, 128, 256]
BIG_KS = [1024, 4096, 16384]


def s_rounds(n: int, k: int) -> int:
    return max(math.ceil(math.log2(n / (2 * k))), S_FLOOR)


def main():
    ph = pd.read_csv(os.path.join(HERE, "p2rag_phases_36t.csv"))
    means = ph.groupby("n")[["dotprod_ms", "round_ms", "verify_ms"]].mean()

    out = os.path.join(HERE, "p2rag_36t.csv")
    with open(out, "w") as f:
        f.write("dataset,n,k,s,time_ms\n")
        for ds, n in DATASETS:
            p = means.loc[n]
            for k in MAIN_KS + [b for b in BIG_KS if 2 * b <= n]:
                s = s_rounds(n, k)
                t = p["dotprod_ms"] + (s + 1) * p["round_ms"] + p["verify_ms"]
                f.write(f"{ds},{n},{k},{s},{t:.6f}\n")
                print(f"{ds:>22} k={k:<6} S={s:<3} {t:8.1f} ms")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
