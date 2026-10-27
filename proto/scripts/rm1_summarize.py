#!/usr/bin/env python3
"""Summarize the retrieval-regime latency matrix (matrix_r1.csv).

Reports, per (N, k, variant, RTT): P50/P95 e2e (max-party per query),
per-level wall means, rounds, online bytes per party, DCF evals, provisioned
and used MB; and a side-by-side with the frozen nested-final-stage design
(matrix_d4.csv) at the overlapping points (k 16/1024, 36 threads).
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
            "variant": int(r.get("variant") or 0),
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
                        ("stage1_wall_ms", "lvl1"), ("stage2_wall_ms", "lvl2"),
                        ("staget_wall_ms", "lvl3"), ("final_wall_ms", "final")):
            rec[name] = max(float(p.get(f) or 0) for p in pr.values())
        rec["bytes"] = sum(int(p.get(b) or 0) for p in pr.values() for b in
                           ("bytes_dot", "bytes_shuffle", "bytes_stage1",
                            "bytes_stage2", "bytes_staget", "bytes_final")
                           ) / 2.0 / 2**20
        recs.append(rec)
    return recs


def main():
    new = by_query(load(sys.argv[1]))
    base = by_query(load(sys.argv[2])) if len(sys.argv) > 2 else []

    def agg(recs, **sel):
        out = defaultdict(list)
        for r in recs:
            if any(r[k] != v for k, v in sel.items()):
                continue
            out[(r["N"], r["k"], r["variant"] if "variant" in r else 0,
                 r["delay"])].append(r)
        return out

    bad = [r for r in new if not r["verify"]]
    print("verify failures: %d / %d queries" % (len(bad), len(new)))
    groups = agg(new)
    print("\nN,k,var,RTT,P50,P95,mean,lvl1,lvl2,lvl3,final,rounds,evals,"
          "MiB_online,provMB,usedMB,qwall")
    for key in sorted(groups):
        rs = groups[key]
        e2e = [r["e2e"] for r in rs]
        print("%d,%d,%d,%.0f,%.0f,%.0f,%.0f,%.1f,%.1f,%.1f,%.1f,%d,%d,%.2f,"
              "%.0f,%.0f,%.0f" % (
                  key[0], key[1], key[2], key[3], quant(e2e, .5),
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

    if base:
        print("\nside-by-side with the nested-final-stage baseline "
              "(k in {16,1024}, 36 threads): P50 ratio baseline/new")
        bmap = defaultdict(list)
        for r in base:
            if r["k"] not in (16, 1024):
                continue
            bmap[(r["N"], r["k"], r["delay"])].append(r["e2e"])
        for key in sorted(groups):
            if key[1] not in (16, 1024):
                continue
            rs = groups[key]
            e2e = [r["e2e"] for r in rs]
            bl = bmap.get((key[0], key[1], key[3]))
            if not bl:
                continue
            b50 = quant(bl, .5)
            n50 = quant(e2e, .5)
            print("N=%d k=%d v%d RTT=%.1f: baseline %.0f ms, new %.0f ms, "
                  "ratio %.2fx" % (key[0], key[1], key[2], key[3], b50, n50,
                                  b50 / n50 if n50 else 0))


if __name__ == "__main__":
    main()
