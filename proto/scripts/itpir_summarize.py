#!/usr/bin/env python3
"""Summarize the IT-PIR re-measurement: results/itpir/pt_*.csv (per-query
rows of run_local.py f6 --stage itpir, one file per point) next to the
same points measured with batch DPF-PIR (results/F6/latency.csv for
L = 512; for L = 1024 results/largek/latency*.csv when the large-k sweep
has the point, else results/F6/latency_L1024.csv). Writes results/itpir/summary.csv and prints
Markdown tables."""
import csv
import glob
import json
import os
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "../..")
RES = os.path.join(ROOT, "results/itpir")
PROF = os.path.join(ROOT, "proto/profiles")

HEADER = [
    "# IT-PIR re-measurement summary, one row per (N, k, threads, L); single host, A = 2 attempts provisioned; new = batch two-server IT-PIR, old = batch DPF-PIR on the same harness.",
    "# N, k: corpus size and documents requested. threads: threads per server. L: document length (bytes). B: PIR bucket count of the k class.",
    "# n: valid measured queries of the new run. verified: queries (warm-up and measured) with top-k equal to the plaintext top-k and all k documents decrypted, over all queries of the new run.",
    "# rounds: mean inter-server messages sent by S0 in the selection. ss_mib: mean server-server selection bytes per query, both directions (MiB).",
    "# up_kib / down_kib: mean user-to-S0 and S0-to-user bytes per query (query request plus PIR request; reply rows plus PIR answer), KiB, per server link (the S1 link carries the same).",
    "# pir_up_kib / pir_down_kib: the PIR request and answer parts of up_kib / down_kib.",
    "# total_p50_ms / total_p95_ms: user-perceived latency (request sent to last document decrypted). select_p50_ms: P50 server selection time (max of S0 and S1).",
    "# pir_p50_ms: P50 user PIR time (request generation, transfer incl. server answer, decryption). pir_gen_ms / pir_transfer_ms / pir_decode_ms: P50 of its parts (placement, positions and request vectors or DPF keys; request sent to answers received; XOR and GCM decryption).",
    "# pir_answer_ms: P50 of S0's PIR answer computation (server PIR time).",
    "# old_*: the same column for the DPF-PIR run of the same point; old_src: the file it comes from.",
]


def q(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, max(0, int(-(-p * len(v) // 1)) - 1))]


def stats(rs):
    meas = [r for r in rs if r["phase"] == "measured" and r["valid"] == "1"]
    if not meas:
        return None
    f = lambda r, c: float(r[c])
    mean = lambda c, s=1.0: statistics.mean(f(r, c) for r in meas) / s
    p50 = lambda c: q([f(r, c) for r in meas], 0.5)
    tot = [f(r, "u_total_ms") for r in meas]
    return dict(
        n=len(meas),
        verified="%d/%d" % (sum(1 for r in rs if r["verify_ok"] == "1"), len(rs)),
        rounds=round(mean("ss_rounds"), 2),
        ss_mib=round(statistics.mean((f(r, "ss_s0_bytes") + f(r, "ss_s1_bytes")) / 2**20
                                     for r in meas), 2),
        up_kib=round(statistics.mean((f(r, "us_query_up_bytes") + f(r, "us_pir_up_bytes")) / 1024
                                     for r in meas), 1),
        down_kib=round(statistics.mean((f(r, "us_query_down_bytes") + f(r, "us_pir_down_bytes")) / 1024
                                       for r in meas), 1),
        pir_up_kib=round(mean("us_pir_up_bytes", 1024), 1),
        pir_down_kib=round(mean("us_pir_down_bytes", 1024), 1),
        total_p50_ms=round(q(tot, 0.5), 1), total_p95_ms=round(q(tot, 0.95), 1),
        select_p50_ms=round(q([max(f(r, "s0_select_ms"), f(r, "s1_select_ms")) for r in meas], 0.5), 1),
        pir_p50_ms=round(p50("u_pir_ms"), 1),
        pir_gen_ms=round(p50("u_pir_keygen_ms"), 1),
        pir_transfer_ms=round(p50("u_pir_transfer_ms"), 1),
        pir_decode_ms=round(p50("u_pir_decode_ms"), 1),
        pir_answer_ms=round(p50("s0_pir_answer_ms"), 1))


def load(paths):
    rows = []
    for p in paths:
        if os.path.exists(p):
            rows += list(csv.DictReader(open(p)))
    pts = {}
    for r in rows:
        pts.setdefault(r["point"], []).append(r)
    return pts


def main():
    buckets = json.load(open(os.path.join(PROF, "pir_buckets.json")))
    buckets += json.load(open(os.path.join(PROF, "pir_buckets_largek.json")))
    new = load(sorted(glob.glob(os.path.join(RES, "pt_*.csv"))))
    f6 = load([os.path.join(ROOT, "results/F6/latency.csv")])
    f6l = load([os.path.join(ROOT, "results/F6/latency_L1024.csv")])
    lk = load(sorted(glob.glob(os.path.join(ROOT, "results/largek/latency*.csv"))))
    out = []
    for point, rs in new.items():
        s = stats(rs)
        if s is None:
            continue
        N, k, th = int(rs[0]["N"]), int(rs[0]["k"]), int(rs[0]["threads"])
        L = int(point.rsplit("_L", 1)[1])
        if L == 512:
            src, old = "F6/latency.csv", f6.get(f"lat_N{N}_k{k}_t{th}")
        elif f"lk_N{N}_k{k}_t{th}_L1024" in lk:
            src, old = "largek/latency*.csv", lk.get(f"lk_N{N}_k{k}_t{th}_L1024")
        else:
            src, old = "F6/latency_L1024.csv", f6l.get(f"lat_N{N}_k{k}_t{th}_L1024")
        o = stats(old) if old else None
        B = [b["buckets"] for b in buckets if b["kmin"] <= k <= b["kmax"]][0]
        row = dict(N=N, k=k, threads=th, L=L, B=B, **s)
        for c in ("up_kib", "down_kib", "pir_up_kib", "pir_down_kib", "total_p50_ms",
                  "select_p50_ms", "pir_p50_ms", "pir_gen_ms", "pir_transfer_ms",
                  "pir_decode_ms", "pir_answer_ms"):
            row["old_" + c] = o[c] if o else ""
        row["old_src"] = src if o else ""
        out.append(row)
    out.sort(key=lambda r: (r["L"], -r["threads"], r["N"], r["k"]))
    with open(os.path.join(RES, "summary.csv"), "w", newline="") as f:
        f.write("\n".join(HEADER) + "\n")
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)

    def table(cols, rows):
        print("| " + " | ".join(cols) + " |")
        print("|" + "---|" * len(cols))
        for r in rows:
            print("| " + " | ".join(str(r[c]) for c in cols) + " |")
        print()

    print("## cost table (L = 512, 36 threads)\n")
    table(["N", "k", "rounds", "ss_mib", "up_kib", "old_up_kib", "down_kib", "old_down_kib",
           "total_p50_ms", "old_total_p50_ms", "pir_answer_ms", "old_pir_answer_ms",
           "pir_p50_ms", "old_pir_p50_ms", "verified"],
          [r for r in out if r["L"] == 512])
    print("## L = 1024\n")
    table(["N", "k", "threads", "B", "up_kib", "old_up_kib", "down_kib", "old_down_kib",
           "pir_gen_ms", "old_pir_gen_ms", "pir_decode_ms", "old_pir_decode_ms",
           "pir_answer_ms", "old_pir_answer_ms", "pir_p50_ms", "old_pir_p50_ms",
           "total_p50_ms", "old_total_p50_ms", "verified", "old_src"],
          [r for r in out if r["L"] == 1024])


if __name__ == "__main__":
    main()
