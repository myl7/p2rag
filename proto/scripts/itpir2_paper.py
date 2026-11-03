#!/usr/bin/env python3
"""Derive the paper's PIR-dependent numbers (Performance section, tab:latency,
throughput, PRAG comparison point, ablation) from one set of F6 result files,
for the old DPF-PIR run (results/F6, results/ablation) and the new IT-PIR run
(results/itpir2), side by side. Each line names the sentence or cell."""
import csv
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from itpir_summarize import q, stats  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
SETS = {
    "old": dict(lat36="results/F6/latency.csv", lat1="results/F6/threads.csv",
                net="results/F6/net.csv", real="results/F6/real.csv",
                tput="results/F6/throughput.csv", onetime="results/F6/onetime.csv",
                abl="results/ablation/latency.csv"),
    "new": dict(lat36="results/itpir2/latency.csv", lat1="results/itpir2/threads.csv",
                net="results/itpir2/net.csv", real="results/itpir2/real/real.csv",
                tput="results/itpir2/throughput.csv", onetime="results/itpir2/onetime.csv",
                abl="results/itpir2/ablation/latency.csv"),
}
NS = [2**14, 2**16, 2**18, 2**20, 2**22]
KS = [1, 10, 16, 100, 1024]


def rows(path):
    p = os.path.join(ROOT, path)
    return list(csv.DictReader(open(p))) if os.path.exists(p) else []


def meas(rs):
    return [r for r in rs if r["phase"] == "measured" and r["valid"] == "1"]


def group(path):
    g = {}
    for r in rows(path):
        g.setdefault((r["point"], r["dep"]), []).append(r)
    return g


def p50(rs, col):
    # The paper's P50 is the median (mean of the two middle values of 20).
    m = meas(rs)
    return statistics.median(float(r[col]) for r in m) if len(m) >= 20 else None


def pick(g, point, dep_prefix=""):
    for (p, d), rs in g.items():
        if p == point and d.startswith(dep_prefix):
            return rs
    return None


def derive(s):
    out = {}
    lat36, lat1, net, real = (group(s[x]) for x in ("lat36", "lat1", "net", "real"))

    def tot36(N, k):
        rs = lat36.get((f"lat_N{N}_k{k}_t36", f"t36_N{N}_none"))
        return p50(rs, "u_total_ms") if rs else None

    def thr(N, k, t):
        rs = lat1.get((f"thr_N{N}_k{k}", f"t{t}_N{N}_none"))
        return p50(rs, "u_total_ms") if rs else None

    def netv(name, N, k):
        rs = net.get((f"net_{name}_N{N}_k{k}", f"t36_N{N}_{name}"))
        return p50(rs, "u_total_ms") if rs else None

    def realv(N, k):
        rs = pick(real, f"real_N{N}_k{k}_t16")
        return p50(rs, "u_total_ms") if rs else None

    ks = lambda N: [k for k in KS if k <= N // 32]
    # tab:latency at k = 10.
    for N in NS:
        out[f"tab:latency N=2^{N.bit_length() - 1} 1 thread"] = thr(N, 10, 1)
        out[f"tab:latency N=2^{N.bit_length() - 1} 36 threads"] = tot36(N, 10)
        for name, col in (("lan", "LAN"), ("wan_user", "WAN"), ("two_region", "Two-region")):
            out[f"tab:latency N=2^{N.bit_length() - 1} {col}"] = netv(name, N, 10)
        out[f"tab:latency N=2^{N.bit_length() - 1} Real"] = realv(N, 10)
    # Latency ranges over all k (36 threads).
    for N in NS:
        out[f"range 36thr N=2^{N.bit_length() - 1} over k"] = [tot36(N, k) for k in ks(N)]
    # User traffic at 2^20, k = 16 and 1024 (up + down per server, MiB).
    for k in (10, 16, 1024):
        rs = lat36.get((f"lat_N{2**20}_k{k}_t36", f"t36_N{2**20}_none"))
        if rs and meas(rs):
            st = stats(rs)
            out[f"user traffic 2^20 k={k} (up+down MiB/server)"] = (st["up_kib"] + st["down_kib"]) / 1024
            out[f"user PIR up 2^20 k={k} KiB"] = st["pir_up_kib"]
    # Breakdown at 2^20, k = 10.
    rs = lat36.get((f"lat_N{2**20}_k10_t36", f"t36_N{2**20}_none"))
    if rs and len(meas(rs)) >= 20:
        for c in ("s0_dot_ms", "s0_shuffle_ms", "s0_level1_ms", "u_pir_ms", "u_pir_keygen_ms",
                  "u_pir_decode_ms", "s0_pir_answer_ms"):
            out[f"breakdown 2^20 k=10 {c}"] = p50(rs, c)
        out["breakdown 2^20 k=10 later levels + final"] = statistics.median(
            float(r["s0_level2_ms"] or 0) + float(r["s0_level3_ms"] or 0) + float(r["s0_final_ms"] or 0)
            for r in meas(rs))
    # PIR paragraph: 2^20, k <= 16 (k in 1, 10, 16).
    for c in ("s0_pir_answer_ms", "u_pir_keygen_ms", "u_pir_decode_ms", "u_pir_ms"):
        vals = []
        for k in (1, 10, 16):
            rs = lat36.get((f"lat_N{2**20}_k{k}_t36", f"t36_N{2**20}_none"))
            vals.append(p50(rs, c) if rs else None)
        out[f"PIR 2^20 k<=16 {c} (k=1,10,16)"] = vals
    # Threads.
    for N in (2**20, 2**22):
        out[f"1thr range N=2^{N.bit_length() - 1}"] = [thr(N, k, 1) for k in ks(N)]
    sp = {}
    for N in NS:
        for k in ks(N):
            a, b = thr(N, k, 1), thr(N, k, 36)
            if a and b:
                sp[(N, k)] = a / b
    out["speedup t1/t36 (interleaved) all points"] = list(sp.values())
    out["speedup t1/t36 N>=2^18"] = [v for (N, k), v in sp.items() if N >= 2**18]
    out["speedup t1/t36 N>=2^20"] = [v for (N, k), v in sp.items() if N >= 2**20]
    out["PRAG point 2^14 k=1 1 thread"] = thr(2**14, 1, 1)
    out["PRAG point 2^20 k=16 1 thread (L=512)"] = thr(2**20, 16, 1)
    # Networks.
    for N in (2**18, 2**20, 2**22):
        ln = [netv("lan", N, k) for k in (10, 100, 1024)]
        sh = [tot36(N, k) for k in (10, 100, 1024)]
        out[f"LAN/single-host ratio N=2^{N.bit_length() - 1} (k=10,100,1024)"] = [
            a / b if a and b else None for a, b in zip(ln, sh)]
        wan = [netv("wan_user", N, k) for k in (10, 100, 1024)]
        out[f"WAN minus LAN N=2^{N.bit_length() - 1} (k=10,100,1024)"] = [
            a - b if a and b else None for a, b in zip(wan, ln)]
        out[f"WAN minus single-host N=2^{N.bit_length() - 1}"] = [
            a - b if a and b else None for a, b in zip(wan, sh)]
        tr = [netv("two_region", N, k) for k in (10, 100, 1024)]
        out[f"two-region N=2^{N.bit_length() - 1} (k=10,100,1024)"] = tr
        out[f"two-region minus LAN N=2^{N.bit_length() - 1}"] = [
            a - b if a and b else None for a, b in zip(tr, ln)]
    for N in (2**18, 2**20):
        out[f"real N=2^{N.bit_length() - 1} (k=10,100,1024)"] = [realv(N, k) for k in (10, 100, 1024)]
    # Throughput.
    for r in [x for x in rows(s["tput"]) if x["qps"]]:
        out[f"tput {r['point']} q/s"] = float(r["qps"])
        out[f"tput {r['point']} failed %"] = 100 * int(r["failed"]) / (int(r["failed"]) + int(r["completed"]))
        out[f"tput {r['point']} dealer_s_total"] = float(r["dealer_s_total"])
    # Layout build (S0 and S1 startups, 36 threads, single host).
    lay = {}
    for r in rows(s["onetime"]):
        if r["kind"] == "server_startup" and r["pir_layout_ms"] and not r["host"]:
            lay.setdefault((int(r["N"]), r["threads"]), []).append(float(r["pir_layout_ms"]))
    for (N, t), v in sorted(lay.items()):
        if N >= 2**20:
            out[f"PIR layout build N=2^{N.bit_length() - 1} t{t} (all startups)"] = v
    # Ablation (L = 1024).
    abl = group(s["abl"])
    for N in (2**18, 2**20):
        for prof in ("retrieval", "gr_p2", "gr_f"):
            v = []
            for k in (1, 16, 100, 1024):
                rs = pick(abl, f"abl_{prof}_N{N}_k{k}_t36_L1024")
                # abl_summarize.py (and the paper's ablation sentence) uses
                # the ceil-rank P50, not the median.
                m = meas(rs) if rs else []
                v.append(q([float(r["u_total_ms"]) for r in m], 0.5) if len(m) >= 20 else None)
            if any(v):
                out[f"abl {prof} N=2^{N.bit_length() - 1} (k=1,16,100,1024)"] = v
    # Peak memory.
    for N in (2**20, 2**22):
        rs = [r for (p, d), g in lat36.items() for r in g if int(r["N"]) == N]
        if rs:
            out[f"peak RSS S0 N=2^{N.bit_length() - 1} MiB (max)"] = max(float(r["s0_peak_rss_mb"] or 0) for r in rs)
    us = [float(r["u_peak_rss_mb"] or 0) for g in lat36.values() for r in g]
    if us:
        out["user peak RSS MiB (max over lat36)"] = max(us)
    return out


def show(v):
    if v is None:
        return "--"
    if isinstance(v, list):
        vv = [x for x in v if x is not None]
        if not vv:
            return "--"
        body = ", ".join("--" if x is None else f"{x:.3g}" if abs(x) < 10 else f"{x:.1f}" for x in v)
        return f"[{body}] range {min(vv):.4g}..{max(vv):.4g}"
    return f"{v:.4g}"


def main():
    old, new = derive(SETS["old"]), derive(SETS["new"])
    print("| quantity | old (DPF-PIR) | new (IT-PIR) |")
    print("|---|---|---|")
    for k in list(dict.fromkeys(list(old) + list(new))):
        print(f"| {k} | {show(old.get(k))} | {show(new.get(k))} |")


if __name__ == "__main__":
    main()
