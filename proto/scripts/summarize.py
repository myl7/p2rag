#!/usr/bin/env python3
"""Aggregate spike CSVs into the markdown tables for summary.md."""

import csv
import math
import sys
from collections import defaultdict


def load(paths):
    rows = []
    for p in paths:
        with open(p) as f:
            rows.extend(csv.DictReader(f))
    for r in rows:
        for k in r:
            try:
                r[k] = float(r[k])
            except (ValueError, TypeError):
                pass
    return rows


def agg(vals):
    n = len(vals)
    m = sum(vals) / n
    sd = math.sqrt(sum((v - m) ** 2 for v in vals) / n) if n > 1 else 0.0
    return m, sd


def fmt(m, sd, unit="ms", prec=1):
    return f"{m:.{prec}f} ± {sd:.{prec}f} {unit}"


def e2e_by_point(rows, want_party="max"):
    """e2e per run: max over parties (they should agree closely)."""
    by_run = defaultdict(dict)
    meta = {}
    for r in rows:
        by_run[(r["run_id"], r["repeat"])][int(r["party"])] = r["e2e_ms"]
        meta[r["run_id"]] = r
    out = defaultdict(list)
    for (run, rep), parties in by_run.items():
        if want_party == "max":
            out[run].append(max(parties.values()))
        else:
            out[run].append(list(parties.values())[0])
    return out, meta


def latency_table(rows, mode=0):
    pts = defaultdict(list)
    meta = {}
    for r in rows:
        if int(r["mode"]) != mode or int(r["threads"]) != 36 or r["topology"] != "local":
            continue
        meta[(r["N"], r["k"], r["delay_ms"])] = 1
    by_run = defaultdict(dict)
    for r in rows:
        if int(r["mode"]) != mode or int(r["threads"]) != 36 or r["topology"] != "local":
            continue
        by_run[(r["run_id"], r["repeat"])][int(r["party"])] = r["e2e_ms"]
    per_point = defaultdict(list)
    for (run, rep), parties in by_run.items():
        pass
    # group runs by (N, k, delay): need run->params map
    runpar = {}
    for r in rows:
        runpar[r["run_id"]] = (r["N"], r["k"], r["delay_ms"], r["bw_mbps"])
    for (run, rep), parties in by_run.items():
        if int(runpar[run][2] * 1000) % 1 != 0:
            pass
        N, k, d, bw = runpar[run]
        if bw > 0:
            continue
        per_point[(int(N), int(k), d)].append(max(parties.values()))
    return per_point


def compute_table(rows, mode=0):
    """Mean per-party compute (wall minus shim wait), then across parties."""
    per = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if int(r["mode"]) != mode or r["topology"] != "local":
            continue
        if r["delay_ms"] > 0 or r["bw_mbps"] > 0:
            continue
        per[(int(r["N"]), int(r["k"]), int(r["threads"]))][
            int(r["party"])].append(
                (r["dot_wall_ms"] - r["dot_wait_ms"],
                 r["a2b_wall_ms"] - r["a2b_wait_ms"],
                 r["search_wall_ms"] - r["search_wait_ms"],
                 r["e2e_ms"]))
    out = {}
    for key, parties in per.items():
        party_means = []
        for pi in sorted(parties):
            cols = list(zip(*parties[pi]))
            party_means.append([sum(c) / len(c) for c in cols])
        out[key] = [sum(m[i] for m in party_means) / len(party_means)
                    for i in range(4)]
    return out


def traffic_table(rows, mode=0):
    out = {}
    seen = {}
    for r in rows:
        if int(r["mode"]) != mode or r["topology"] != "local":
            continue
        key = (int(r["N"]), int(r["k"]), int(r["threads"]), int(r["party"]))
        if key in seen:
            continue
        seen[key] = 1
        out[key] = (r["dot_rounds"], r["a2b_rounds"], r["search_rounds"],
                    r["dot_bytes"], r["a2b_bytes"], r["search_bytes"],
                    r["off_ba_mb"], r["off_a2b_mb"], r["off_search_mb"],
                    r["off_dabit_mb"], r["off_dcf_mb"], r["off_sv_mb"],
                    r["off_total_mb"], r["static_eb_gib"])
    return out


def main():
    rows = load(sys.argv[1:])
    print(f"{len(rows)} rows loaded\n")

    # Correctness.
    bad = [r for r in rows if r.get("verify_ok") == 0]
    total_runs = len({(r["run_id"], r["repeat"]) for r in rows})
    print(f"correctness: {total_runs} queries, {len(bad)} failing rows\n")

    for mode in (0, 1):
        mrows = [r for r in rows if int(r["mode"]) == mode]
        if not mrows:
            continue
        print(f"## mode {mode}\n")
        lat = latency_table(mrows, mode)
        if lat:
            ns = sorted({k[0] for k in lat})
            ds = sorted({k[2] for k in lat})
            ks = sorted({k[1] for k in lat})
            for k in ks:
                print(f"### latency (ms), 36 threads, k={k}, e2e = max party\n")
                hdr = "| N |" + "".join(f" RTT {d*2:.0f}ms |" for d in ds)
                print(hdr)
                print("|---" * (len(ds) + 1) + "|")
                for N in ns:
                    cells = []
                    for d in ds:
                        v = lat.get((N, k, d))
                        cells.append(fmt(*agg(v)) if v else "-")
                    print(f"| 2^{int(math.log2(N))} |" +
                          "".join(f" {c} |" for c in cells))
                print()
        comp = compute_table(mrows, mode)
        if comp:
            print("### compute (ms, wall minus shim wait), k=16, delay 0\n")
            print("| N | threads | dot | a2b | search | e2e |")
            print("|---|---|---|---|---|---|")
            for (N, k, th) in sorted(comp):
                if k != 16:
                    continue
                d, a, s, e = comp[(N, k, th)]
                print(f"| 2^{int(math.log2(N))} | {th} | {d:.1f} | {a:.1f} "
                      f"| {s:.1f} | {e:.1f} |")
            print()
        tr = traffic_table(mrows, mode)
        if tr:
            print("### traffic, rounds, offline material (per query, per "
                  "server), delay 0\n")
            print("| N | k | thr | rounds dot/a2b/search | MiB sent "
                  "dot/a2b/search | off [Ba] | A2B | search | daBits | DCF "
                  "| sv | total | static GiB |")
            print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
            for key in sorted(tr):
                N, k, th, p = key
                if p != 0:
                    continue
                v = tr[key]
                print(f"| 2^{int(math.log2(N))} | {k} | {th} | "
                      f"{v[0]}/{v[1]}/{v[2]} | "
                      f"{v[3]/2**20:.2f}/{v[4]/2**20:.1f}/{v[5]/2**20:.2f} | "
                      f"{v[6]:.2f} | {v[7]:.2f} | {v[8]:.2f} | {v[9]:.2f} | "
                      f"{v[10]:.2f} | {v[11]:.2f} | {v[12]:.2f} | "
                      f"{v[13]:.1f} |")
            print()


if __name__ == "__main__":
    main()
