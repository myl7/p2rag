#!/usr/bin/env python3
"""Summarize the latency matrix (results/matrix.csv).

Reports, per (N, k, RTT): P50/P95 e2e (max-party per query), per-level
wall means, rounds, online bytes per party, DCF evals, provisioned and
used MB.
"""
import csv
import math
import sys
from collections import defaultdict


def quant(v, q):
    if not v:
        return float("nan")
    v = sorted(v)
    idx = min(len(v) - 1, max(0, int(math.ceil(q * len(v))) - 1))
    return v[idx]


def load(path):
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            rows.append(r)
    return rows


def by_query(rows):
    """Groups party rows into one record per (run tag)."""
    out = defaultdict(dict)
    meta = {}
    for r in rows:
        key = r["run_id"]
        out[key][int(r["party"])] = r
        meta[key] = r
    recs = []
    for key, pr in out.items():
        r = meta[key]
        rec = {
            "N": int(r["N"]), "k": int(r["k"]),
            "delay": float(r["delay_ms"]), "tag": key,
            "verify": min(int(p["verify_ok"]) for p in pr.values()),
            "rounds": max(int(p["rounds_total"]) for p in pr.values()),
            "evals": max(int(p["evals"]) for p in pr.values()),
            "prov": max(float(p["provisioned_mb"]) for p in pr.values()),
            "used": max(float(p["used_mb"]) for p in pr.values()),
            "q_wall": max(float(p.get("q_wall_ms") or 0) for p in pr.values()),
            "e2e": max(float(p["e2e_ms"]) for p in pr.values()),
        }
        for f, name in (("dot_wall_ms", "dot"), ("shuffle_wall_ms", "shuf"),
                        ("level1_wall_ms", "lvl1"), ("level2_wall_ms", "lvl2"),
                        ("level3_wall_ms", "lvl3"), ("final_wall_ms", "final")):
            rec[name] = max(float(p.get(f) or 0) for p in pr.values())
        rec["bytes"] = sum(int(p.get(b) or 0) for p in pr.values() for b in
                           ("bytes_dot", "bytes_shuffle", "bytes_level1",
                            "bytes_level2", "bytes_level3", "bytes_final")
                           ) / 2.0 / 2**20
        recs.append(rec)
    return recs


def main():
    recs = by_query(load(sys.argv[1]))

    def agg(rows):
        out = defaultdict(list)
        for r in rows:
            out[(r["N"], r["k"], r["delay"])].append(r)
        return out

    bad = [r for r in recs if not r["verify"]]
    print("verify failures: %d / %d queries" % (len(bad), len(recs)))
    groups = agg(recs)
    print("\nN,k,RTT,P50,P95,mean,lvl1,lvl2,lvl3,final,rounds,evals,"
          "MiB_online,provMB,usedMB,qwall")
    for key in sorted(groups):
        rs = groups[key]
        e2e = [r["e2e"] for r in rs]
        print("%d,%d,%.0f,%.0f,%.0f,%.0f,%.1f,%.1f,%.1f,%.1f,%d,%d,%.2f,"
              "%.0f,%.0f,%.0f" % (
                  key[0], key[1], key[2], quant(e2e, .5),
                  quant(e2e, .95), sum(e2e) / len(e2e),
                  sum(r["lvl1"] for r in rs) / len(rs),
                  sum(r["lvl2"] for r in rs) / len(rs),
                  sum(r["lvl3"] for r in rs) / len(rs),
                  sum(r["final"] for r in rs) / len(rs),
                  max(r["rounds"] for r in rs), max(r["evals"] for r in rs),
                  sum(r["bytes"] for r in rs) / len(rs),
                  sum(r["prov"] for r in rs) / len(rs),
                  sum(r["used"] for r in rs) / len(rs),
                  sum(r["q_wall"] for r in rs) / len(rs)))


if __name__ == "__main__":
    main()
