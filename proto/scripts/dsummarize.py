#!/usr/bin/env python3
"""Aggregates delta CSVs into markdown for summary.md, plus the
delta-vs-beta side-by-side table (beta numbers from the beta CSVs)."""

import csv
import math
import sys
from collections import defaultdict


def load(paths):
    rows = []
    for p in paths:
        try:
            with open(p) as f:
                rows.extend(csv.DictReader(f))
        except FileNotFoundError:
            print(f"missing {p}")
    for r in rows:
        for k in r:
            try:
                r[k] = float(r[k])
            except (ValueError, TypeError):
                pass
    return rows


def agg(vals):
    n = len(vals)
    if n == 0:
        return 0.0, 0.0
    m = sum(vals) / n
    sd = math.sqrt(sum((v - m) ** 2 for v in vals) / n) if n > 1 else 0.0
    return m, sd


def fmt(m, sd, prec=1):
    return f"{m:.{prec}f} ± {sd:.{prec}f}"


def main():
    rows = load(sys.argv[1:])
    print(f"{len(rows)} rows loaded\n")

    bad = [r for r in rows if r.get("verify_ok") == 0]
    runs = {(r["run_id"], r["repeat"]) for r in rows}
    print(f"correctness: {len(runs)} queries, {len(bad)} failing rows\n")

    # e2e per (run): max over parties.
    by_run = defaultdict(dict)
    runpar = {}
    for r in rows:
        by_run[(r["run_id"], r["repeat"])][int(r["party"])] = r["e2e_ms"]
        runpar[r["run_id"]] = r
    per_point = defaultdict(list)
    for (run, rep), parties in by_run.items():
        per_point[run].append(max(parties.values()))

    print("### delta e2e (ms, mean ± sd over repeats)\n")
    print("| run | N | k | thr | RTT ms | e2e | restarts | rounds | evals | "
          "prov MB | used MB |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for run in sorted(per_point):
        r = runpar[run]
        rest = r.get("restarts", "")
        rounds = r.get("rounds_total", "")
        evals = r.get("evals", "")
        prov = r.get("provisioned_mb", "")
        used = r.get("used_mb", "")
        rest_s = f"{rest:.0f}" if rest != "" else ""
        rd_s = f"{rounds:.0f}" if rounds != "" else ""
        ev_s = f"{evals/1e6:.2f}M" if evals != "" else ""
        pr_s = f"{prov:.0f}" if prov != "" else ""
        us_s = f"{used:.0f}" if used != "" else ""
        print(f"| {run} | {r['N']:.0f} | {r['k']:.0f} | "
              f"{r['threads']:.0f} | {r['delay_ms']*2:.0f} | "
              f"{fmt(*agg(per_point[run]))} | {rest_s} | {rd_s} | {ev_s} | "
              f"{pr_s} | {us_s} |")
    print()


if __name__ == "__main__":
    main()
