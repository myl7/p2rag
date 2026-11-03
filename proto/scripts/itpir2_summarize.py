#!/usr/bin/env python3
"""Summarize the second IT-PIR re-measurement (results/itpir2): every point
and deployment of the F6 stages that depend on the document fetch (lat36,
lat1, net, real, ablation) next to the same point measured with batch
DPF-PIR (results/F6, results/ablation), plus throughput and the PIR layout
build times. Writes results/itpir2/summary.csv and prints Markdown tables."""
import csv
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from itpir_summarize import stats  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
NEW = os.path.join(ROOT, "results/itpir2")
OLD = os.path.join(ROOT, "results")

# (stage, new file, old file), paths relative to NEW and OLD.
STAGES = [
    ("lat36", "latency.csv", "F6/latency.csv"),
    ("lat1", "threads.csv", "F6/threads.csv"),
    ("net", "net.csv", "F6/net.csv"),
    ("real", "real/real.csv", "F6/real.csv"),
    ("abl", "ablation/latency.csv", "ablation/latency.csv"),
]
COLS = ["total_p50_ms", "total_p95_ms", "select_p50_ms", "pir_p50_ms",
        "pir_gen_ms", "pir_transfer_ms", "pir_decode_ms", "pir_answer_ms",
        "up_kib", "down_kib", "pir_up_kib", "pir_down_kib", "rounds", "ss_mib"]
HEADER = [
    "# Second IT-PIR re-measurement, one row per (stage, point, deployment); new = batch two-server IT-PIR (2bd8bf3), old = batch DPF-PIR (results/F6, results/ablation) on the same harness and settings.",
    "# stage: lat36 (36 threads, one host), lat1 (1- and 36-thread deployments interleaved), net (emulated links), real (S1 on cs659b, 16 threads), abl (profile ablation, L = 1024), tput (throughput, k = 16, A = 1), layout (server PIR layout build at startup).",
    "# n: valid measured queries. verified: queries (warm-up and measured) with top-k equal to the plaintext top-k and all k documents decrypted, over all queries of the point.",
    "# total_p50_ms / total_p95_ms: user-perceived latency (request sent to last document decrypted). select_p50_ms: server selection (max of S0, S1).",
    "# pir_p50_ms: user PIR time (request generation, transfer incl. server answer, decryption); pir_gen/transfer/decode_ms its P50 parts; pir_answer_ms: S0 PIR answer computation (P50).",
    "# up_kib / down_kib: mean user-S0 bytes per query (query plus PIR), per server link; pir_up_kib / pir_down_kib the PIR parts. rounds, ss_mib: selection messages of S0 and server-server MiB per query.",
    "# tput rows: total_p50_ms is the P50 latency under load, qps in the column qps. layout rows: pir_layout_ms is the mean over S0 and S1 server startups of that deployment configuration.",
    "# old_<col>: the same column of the old run; ratio: new total_p50_ms / old total_p50_ms (tput: new qps / old qps).",
]


def load(path):
    pts = {}
    if os.path.exists(path):
        for r in csv.DictReader(open(path)):
            pts.setdefault((r["point"], r["dep"]), []).append(r)
    return pts


def rows_latency():
    out = []
    for stage, nf, of in STAGES:
        new, old = load(os.path.join(NEW, nf)), load(os.path.join(OLD, of))
        for key in sorted(new, key=lambda x: (int(new[x][0]["N"]), x)):
            s = stats(new[key])
            if s is None or s["n"] < 20:
                continue
            r0 = new[key][0]
            o = stats(old[key]) if key in old else None
            row = dict(stage=stage, point=key[0], dep=key[1], N=r0["N"], k=r0["k"],
                       threads=r0["threads"], net=r0["net"], n=s["n"],
                       verified=s["verified"])
            for c in COLS:
                row[c] = s[c]
                row["old_" + c] = o[c] if o else ""
            row["ratio"] = round(s["total_p50_ms"] / o["total_p50_ms"], 3) if o else ""
            out.append(row)
    return out


def rows_tput():
    out = []
    np, op = os.path.join(NEW, "throughput.csv"), os.path.join(OLD, "F6/throughput.csv")
    if not os.path.exists(np):
        return out
    old = {r["point"]: r for r in csv.DictReader(open(op))}
    for r in csv.DictReader(open(np)):
        if not r["qps"]:
            continue
        o = old.get(r["point"], {})
        out.append(dict(stage="tput", point=r["point"], dep=f"P{r['P']}", N=r["N"], k=r["k"],
                        threads=r["threads"], net="none", n=r["completed"],
                        verified="all" if r["verify_ok"] == "1" else "FAIL",
                        total_p50_ms=r["u_total_p50_ms"], old_total_p50_ms=o.get("u_total_p50_ms", ""),
                        qps=r["qps"], old_qps=o.get("qps", ""), failed=r["failed"],
                        old_failed=o.get("failed", ""),
                        ratio=round(float(r["qps"]) / float(o["qps"]), 3) if o else ""))
    return out


def rows_layout():
    def agg(path):
        d = {}
        if not os.path.exists(path):
            return d
        for r in csv.DictReader(open(path)):
            if r["kind"] != "server_startup" or not r["pir_layout_ms"]:
                continue
            d.setdefault((r["N"], r["threads"], r["host"]), []).append(float(r["pir_layout_ms"]))
        return d
    new = agg(os.path.join(NEW, "onetime.csv"))
    for k, v in agg(os.path.join(NEW, "real/onetime.csv")).items():
        new.setdefault(k, []).extend(v)
    old = agg(os.path.join(OLD, "F6/onetime.csv"))
    out = []
    for (N, th, host), v in sorted(new.items(), key=lambda x: (int(x[0][0]), x[0][1])):
        o = old.get((N, th, host))
        out.append(dict(stage="layout", point=f"layout_N{N}_t{th}{'_' + host if host else ''}",
                        dep=host or "local", N=N, threads=th, n=len(v),
                        pir_layout_ms=round(statistics.median(v), 1),
                        old_pir_layout_ms=round(statistics.median(o), 1) if o else ""))
    return out


def main():
    lat, tput, lay = rows_latency(), rows_tput(), rows_layout()
    fields = ["stage", "point", "dep", "N", "k", "threads", "net", "n", "verified"]
    for c in COLS:
        fields += [c, "old_" + c]
    fields += ["ratio", "qps", "old_qps", "failed", "old_failed", "pir_layout_ms",
               "old_pir_layout_ms"]
    with open(os.path.join(NEW, "summary.csv"), "w", newline="") as f:
        f.write("\n".join(HEADER) + "\n")
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(lat + tput + lay)

    def table(title, cols, rows):
        if not rows:
            return
        print(f"## {title}\n")
        print("| " + " | ".join(cols) + " |")
        print("|" + "---|" * len(cols))
        for r in rows:
            print("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
        print()

    lc = ["point", "dep", "n", "verified", "total_p50_ms", "old_total_p50_ms", "ratio",
          "select_p50_ms", "old_select_p50_ms", "pir_p50_ms", "old_pir_p50_ms",
          "pir_answer_ms", "old_pir_answer_ms", "up_kib", "old_up_kib", "down_kib"]
    for st in ("lat36", "lat1", "net", "real", "abl"):
        table(st, lc, [r for r in lat if r["stage"] == st])
    table("tput", ["point", "n", "verified", "qps", "old_qps", "ratio", "total_p50_ms",
                   "old_total_p50_ms", "failed", "old_failed"], tput)
    table("layout", ["point", "dep", "n", "pir_layout_ms", "old_pir_layout_ms"], lay)


if __name__ == "__main__":
    main()
