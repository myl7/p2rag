#!/usr/bin/env python3
"""Restart study: per-attempt restart probability of every profile row.

Simulates `--trials` attempts (default 10^6) per (N, k class) at the class's
smallest and largest k with the rank-only simulator (sim.attempt) on the
frozen levels and caps of profiles.json, and reports the observed rate,
its exact one-sided 95% upper confidence bound (Clopper-Pearson), and the
implied probability that all A attempts restart (the bound to the power A)
for A in {2, 4, 8}.

With --real CSV (F6 per-query rows of the restart stage) it also reports,
per k, the measured per-attempt rate of the real protocol: restarted
attempts over executed attempts, where a query that completed after r
restarts executed r + 1 attempts and a failed one executed A.

Output: a CSV (--out) and a Markdown table on stdout.
"""
import argparse
import csv
import json
import math
import multiprocessing as mp
import os
import random

import sim

HERE = os.path.dirname(os.path.abspath(__file__))


def binom_cdf(x, n, p):
    """P(Bin(n, p) <= x), summed in log space."""
    if p <= 0:
        return 1.0
    if p >= 1:
        return 0.0 if x < n else 1.0
    lp, lq = math.log(p), math.log1p(-p)
    s = 0.0
    lc = 0.0  # log C(n, 0)
    for i in range(0, x + 1):
        if i > 0:
            lc += math.log(n - i + 1) - math.log(i)
        s += math.exp(lc + i * lp + (n - i) * lq)
    return min(1.0, s)


def upper95(x, n):
    """Exact one-sided 95% upper bound on p given x events in n trials."""
    if x >= n:
        return 1.0
    lo, hi = x / n, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if binom_cdf(x, n, mid) > 0.05:
            lo = mid
        else:
            hi = mid
    return hi


def job(a):
    N, kmin, kmax, k, levels, caps, trials, seed = a
    random.seed(seed)
    sim.random.seed(seed)
    fails = 0
    for _ in range(trials):
        fails += not sim.attempt(N, k, levels, caps)[0]
    return (N, kmin, kmax, k, fails, trials)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=10 ** 6)
    ap.add_argument("--out", required=True)
    ap.add_argument("--real", default="")
    ap.add_argument("--procs", type=int, default=max(1, mp.cpu_count() - 2))
    args = ap.parse_args()
    with open(os.path.join(HERE, "profiles.json")) as f:
        prof = json.load(f)
    jobs = []
    seed = 7000
    for p in prof:
        levels = [tuple(x) for x in p["levels"]]
        for k in sorted({p["kmin"], p["kmax"]}):
            seed += 1
            jobs.append((p["N"], p["kmin"], p["kmax"], k, levels, p["caps"],
                         args.trials, seed))
    with mp.Pool(args.procs) as pool:
        res = pool.map(job, jobs, chunksize=1)
    rows = []
    for N, kmin, kmax, k, x, n in res:
        ub = upper95(x, n)
        rows.append({"source": "sim", "N": N, "class": f"{kmin}-{kmax}",
                     "k": k, "attempts": n, "restarts": x,
                     "rate": round(x / n, 6), "ub95": round(ub, 6),
                     "all_restart_A2": "%.3g" % ub ** 2,
                     "all_restart_A4": "%.3g" % ub ** 4,
                     "all_restart_A8": "%.3g" % ub ** 8})
    if args.real:
        agg = {}
        with open(args.real) as f:
            for r in csv.DictReader(f):
                if r.get("phase") != "measured":
                    continue
                if r.get("verify_ok") != "1" and r.get("failed") != "1":
                    continue
                key = (int(r["N"]), int(r["k"]))
                A = int(r["attempts"])
                rs = int(r["restarts"] or 0)
                ex = A if r.get("failed") == "1" else rs + 1
                a = agg.setdefault(key, [0, 0, 0])
                a[0] += rs
                a[1] += ex
                a[2] += 1
        for (N, k), (x, n, q) in sorted(agg.items()):
            ub = upper95(x, n)
            rows.append({"source": f"real ({q} queries)", "N": N,
                         "class": "", "k": k, "attempts": n, "restarts": x,
                         "rate": round(x / n, 6), "ub95": round(ub, 6),
                         "all_restart_A2": "%.3g" % ub ** 2,
                         "all_restart_A4": "%.3g" % ub ** 4,
                         "all_restart_A8": "%.3g" % ub ** 8})
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("| " + " | ".join(rows[0].keys()) + " |")
    print("|" + "---|" * len(rows[0]))
    for r in rows:
        print("| " + " | ".join(str(v) for v in r.values()) + " |")


if __name__ == "__main__":
    main()
