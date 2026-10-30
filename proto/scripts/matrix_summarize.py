#!/usr/bin/env python3
"""Summarize the latency matrix (results/matrix.csv), or with --f6 DIR the
F6 measurement CSVs in DIR (Markdown tables).

Matrix mode reports, per (N, k, RTT): P50/P95 e2e (max-party per query),
per-level wall means, rounds, online bytes per party, DCF evals,
provisioned and used MB.

F6 mode reads every *.csv with the F6 per-query schema in DIR plus
onetime.csv, probes.csv, throughput.csv and restart.csv when present, and
prints: latency per (N, k) at 36 threads; 1 vs 36 threads (interleaved);
communication and rounds per link; material and storage; PIR costs;
restart rates; latency per emulated network and on the real network;
throughput. Only valid measured rows enter the statistics.
"""
import csv
import math
import os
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


def f6_rows(d):
    rows = []
    for fn in sorted(os.listdir(d)):
        if not fn.endswith(".csv") or fn in ("onetime.csv", "probes.csv",
                                             "columns.csv", "throughput.csv",
                                             "restart.csv") \
                or fn.startswith("smoke") or fn.startswith("latency_L"):
            continue
        for r in load(os.path.join(d, fn)):
            if r.get("phase") == "measured" and r.get("valid") == "1":
                rows.append(r)
    return rows


def fl(r, k):
    v = r.get(k, "")
    return float(v) if v not in ("", None) else float("nan")


def stats3(v):
    v = [x for x in v if x == x]
    if not v:
        return "-", "-", "-"
    return ("%.1f" % quant(v, .5), "%.1f" % quant(v, .95),
            "%.1f" % (sum(v) / len(v)))


def md(header, rows):
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for r in rows:
        print("| " + " | ".join(str(x) for x in r) + " |")
    print()


def f6_main(d):
    rows = f6_rows(d)
    groups = defaultdict(list)
    for r in rows:
        groups[(r["point"], r["dep"])].append(r)

    def nk(p):
        return (int(p[1]["N"]), int(p[1]["k"]))

    def pick(prefix):
        out = []
        for (pt, dep), rs in groups.items():
            if pt.startswith(prefix):
                out.append(((pt, dep), rs[0], rs))
        return sorted(out, key=lambda x: (int(x[1]["N"]), int(x[1]["k"]),
                                          x[0][1]))

    print("## Latency at 36 threads (single host, ms)\n")
    t = []
    for (pt, dep), r0, rs in pick("lat_"):
        u = stats3([fl(r, "u_total_ms") for r in rs])
        sel = stats3([max(fl(r, "s0_select_ms"), fl(r, "s1_select_ms"))
                      for r in rs])
        pir = stats3([fl(r, "u_pir_ms") for r in rs])
        t.append([r0["N"], r0["k"], len(rs), *u, sel[0], sel[2],
                  stats3([fl(r, "u_release_ms") for r in rs])[0], pir[0],
                  stats3([fl(r, "s0_pir_answer_ms") for r in rs])[0]])
    md(["N", "k", "n", "total P50", "total P95", "total mean",
        "select P50", "select mean", "release P50", "PIR P50",
        "PIR answer P50"], t)

    print("## 1 vs 36 threads, interleaved (ms)\n")
    t = []
    for (pt, dep), r0, rs in pick("thr_"):
        u = stats3([fl(r, "u_total_ms") for r in rs])
        t.append([r0["N"], r0["k"], r0["threads"], len(rs), *u,
                  stats3([fl(r, "s0_select_ms") for r in rs])[0],
                  stats3([fl(r, "s0_pir_answer_ms") for r in rs])[0]])
    md(["N", "k", "threads", "n", "total P50", "total P95", "total mean",
        "select P50", "PIR answer P50"], t)

    print("## Communication and rounds per link (per query, means)\n")
    t = []
    for (pt, dep), r0, rs in pick("lat_"):
        def m(k):
            v = [fl(r, k) for r in rs]
            v = [x for x in v if x == x]
            return sum(v) / len(v) if v else float("nan")
        t.append([r0["N"], r0["k"], "%.0f" % m("ss_rounds"),
                  "%.2f" % ((m("ss_s0_bytes") + m("ss_s1_bytes")) / 2**20),
                  "%.2f" % (m("ss_bytes_dot") / 2**20),
                  "%.2f" % (m("ss_bytes_shuffle") / 2**20),
                  "%.2f" % ((m("ss_bytes_level1") + m("ss_bytes_level2") +
                             m("ss_bytes_level3") + m("ss_bytes_final")) /
                            2**20),
                  "%.0f" % m("us_msgs_up"),
                  "%.1f" % (m("us_query_up_bytes") / 1024),
                  "%.1f" % (m("us_query_down_bytes") / 1024),
                  "%.1f" % (m("us_pir_up_bytes") / 1024),
                  "%.1f" % (m("us_pir_down_bytes") / 1024)])
    md(["N", "k", "S-S rounds (S0)", "S-S MiB (both dirs)", "dot MiB",
        "shuffle MiB", "selection MiB", "U-S msgs up/server",
        "query up KiB/server", "query down KiB/server", "PIR up KiB/server",
        "PIR down KiB/server"], t)

    print("## Material per query and dealer cost\n")
    t = []
    for (pt, dep), r0, rs in pick("lat_"):
        def m(k):
            v = [fl(r, k) for r in rs]
            v = [x for x in v if x == x]
            return sum(v) / len(v) if v else float("nan")
        t.append([r0["N"], r0["k"], r0["attempts"],
                  "%.1f" % m("s0_mat_file_mb"), "%.1f" % m("s0_prov_mb"),
                  "%.1f" % m("s0_used_mb"), "%.1f" % m("s1_prov_mb"),
                  "%.2f" % m("dealer_s"), "%.0f" % m("dealer_peak_rss_mb"),
                  "%.2f" % (sum(fl(r, "restarts") for r in rs) / len(rs)),
                  "%.0f" % max(fl(r, "s0_peak_rss_mb") for r in rs),
                  "%.0f" % max(fl(r, "s1_peak_rss_mb") for r in rs),
                  "%.0f" % max(fl(r, "u_peak_rss_mb") for r in rs)])
    md(["N", "k", "A", "file MiB/attempt (S0)", "S0 loaded MiB",
        "S0 used MiB", "S1 loaded MiB", "dealer s/query", "dealer RSS MiB",
        "restarts/query", "S0 peak RSS MiB", "S1 peak RSS MiB",
        "user peak RSS MiB"], t)

    ot = os.path.join(d, "onetime.csv")
    if os.path.exists(ot):
        print("## One-time costs\n")
        t = []
        for r in load(ot):
            t.append([r["kind"], r["N"], r["host"], r["party"],
                      r["threads"], r["seconds"],
                      r["peak_rss_mb"][:8], r["map_ms"][:8],
                      r["pretouch_ms"][:8], r["keys_ms"][:8],
                      r["pir_layout_ms"][:8], r["E_mb"], r["B_mb"],
                      r["K_mb"], r["store_mb"], r["note"]])
        md(["kind", "N", "host", "party", "threads", "s", "peak RSS MiB",
            "map ms", "pretouch ms", "keys ms", "PIR layouts ms", "E MiB",
            "B MiB", "K MiB", "store MiB", "note"], t)

    print("## PIR costs (ms, P50; bytes per server)\n")
    t = []
    for (pt, dep), r0, rs in pick("lat_"):
        t.append([r0["N"], r0["k"],
                  stats3([fl(r, "s0_pir_answer_ms") for r in rs])[0],
                  stats3([fl(r, "u_pir_keygen_ms") for r in rs])[0],
                  stats3([fl(r, "u_pir_transfer_ms") for r in rs])[0],
                  stats3([fl(r, "u_pir_decode_ms") for r in rs])[0],
                  "%.1f" % (fl(r0, "us_pir_up_bytes") / 1024),
                  "%.1f" % (fl(r0, "us_pir_down_bytes") / 1024)])
    md(["N", "k", "answer", "user keygen", "transfer", "decrypt",
        "request KiB", "answer KiB"], t)

    rp = os.path.join(d, "restart.csv")
    if os.path.exists(rp):
        print("## Restart rates\n")
        rr = load(rp)
        if rr:
            md(list(rr[0].keys()), [list(r.values()) for r in rr])

    print("## Emulated networks (36 threads, ms)\n")
    t = []
    for (pt, dep), r0, rs in pick("net_"):
        u = stats3([fl(r, "u_total_ms") for r in rs])
        t.append([r0["net"], r0["N"], r0["k"], len(rs), *u,
                  stats3([fl(r, "s0_shim_wait_ms") for r in rs])[0]])
    t.sort(key=lambda x: (x[0], int(x[1]), int(x[2])))
    md(["net", "N", "k", "n", "total P50", "total P95", "total mean",
        "S0 shim wait P50"], t)

    print("## Real network (S1 on the second host, 16 threads, ms)\n")
    t = []
    for (pt, dep), r0, rs in pick("real_"):
        u = stats3([fl(r, "u_total_ms") for r in rs])
        t.append([r0["N"], r0["k"], len(rs), *u,
                  stats3([fl(r, "s0_select_ms") for r in rs])[0],
                  r0["probe_rtt_ms"][:6], r0["probe_up_mbps"][:7],
                  r0["probe_down_mbps"][:7]])
    md(["N", "k", "n", "total P50", "total P95", "total mean",
        "select P50", "probe RTT ms", "probe up Mbps", "probe down Mbps"], t)
    pp = os.path.join(d, "probes.csv")
    if os.path.exists(pp):
        pr = load(pp)
        md(["point", "when", "RTT ms", "up Mbps", "down Mbps"],
           [[r["point"], r["when"], r["rtt_med_ms"][:6], r["up_mbps"][:7],
             r["down_mbps"][:7]] for r in pr])

    l2 = os.path.join(d, "latency_L1024.csv")
    if os.path.exists(l2):
        print("## Document length L = 1024 vs L = 512 (ms P50, KiB per server)\n")
        base = defaultdict(list)
        for r in rows:
            if r["point"].startswith("lat_") or (
                    r["point"].startswith("thr_") and r["threads"] == "1"):
                base[(r["N"], r["k"], r["threads"])].append(r)
        big = defaultdict(list)
        for r in load(l2):
            if r.get("phase") == "measured" and r.get("valid") == "1":
                big[(r["N"], r["k"], r["threads"])].append(r)
        t = []
        for key in sorted(big, key=lambda x: (int(x[2]), int(x[0]), int(x[1]))):
            a, b = base.get(key, []), big[key]

            def p50(rs, col):
                return stats3([fl(r, col) for r in rs])[0]

            def kib(rs, col):
                return "%.1f" % (fl(rs[0], col) / 1024) if rs else "-"
            t.append([key[0], key[1], key[2], len(b), p50(a, "u_total_ms"),
                      p50(b, "u_total_ms"), p50(a, "u_pir_ms"), p50(b, "u_pir_ms"),
                      p50(a, "s0_pir_answer_ms"), p50(b, "s0_pir_answer_ms"),
                      kib(a, "us_pir_down_bytes"), kib(b, "us_pir_down_bytes")])
        md(["N", "k", "threads", "n (L=1024)", "total L=512", "total L=1024",
            "PIR L=512", "PIR L=1024", "answer L=512", "answer L=1024",
            "download L=512", "download L=1024"], t)

    tp = os.path.join(d, "throughput.csv")
    if os.path.exists(tp):
        print("## Throughput\n")
        rr = load(tp)
        if rr:
            md(list(rr[0].keys()), [list(r.values()) for r in rr])


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "--f6":
        f6_main(sys.argv[2])
        return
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
