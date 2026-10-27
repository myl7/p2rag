#!/usr/bin/env python3
"""W5 aggregation for spike 2b: final delta-matrix tables (CPU + GPU) and
the delta-vs-beta side-by-side, printed as markdown.

Usage: w5_summarize.py <matrix_d2.csv> <matrix_g2.csv> <matrix_b1_cs2.csv>
"""

import csv
import math
import sys
from collections import defaultdict

RTTS = [(0.0, "0"), (0.5, "1"), (5.0, "10"), (16.5, "33")]


def load(p):
    with open(p) as f:
        return list(csv.DictReader(f))


def e2e_per_point(rows):
    """(N,k,threads,delay,bw) -> list of per-query max-party e2e ms."""
    per = defaultdict(dict)
    for r in rows:
        key = (int(r["N"]), int(r["k"]), int(r["threads"]),
               float(r["delay_ms"]), float(r["bw_mbps"]))
        per[(key, r["run_id"], r["repeat"])][int(r["party"])] = \
            float(r["e2e_ms"])
    out = defaultdict(list)
    for (key, rid, rep), v in per.items():
        out[key].append(max(v.values()))
    return out


def stat(vals):
    if not vals:
        return None
    mu = sum(vals) / len(vals)
    sd = math.sqrt(sum((v - mu) ** 2 for v in vals) / len(vals))
    return mu, sd, len(vals)


def cell(s):
    if s is None:
        return "-"
    mu, sd, n = s
    return f"{mu:.1f}±{sd:.1f}" + (f" (n={n})" if n != 5 else "")


def pick(pts, N, k, th, d, bw=0.0):
    return pts.get((N, k, th, d, bw))


def log2(x):
    return int(math.log2(x))


def main():
    dm = load(sys.argv[1])
    gm = load(sys.argv[2])
    bm = load(sys.argv[3])

    d_all = [r for r in dm if r["run_id"].startswith(("dm", "single_d"))]
    g_all = [r for r in gm if r["run_id"].startswith(("gm", "single_d"))]
    b_all = [r for r in bm if r["mode"] == "1"]

    bad = [r["run_id"] for r in d_all + g_all + b_all
           if r["verify_ok"] != "1"]
    print(f"rows: delta {len(d_all)}, gpu {len(g_all)}, beta-m1 "
          f"{len(b_all)}; verify failures: {len(bad)}")
    qs = {(r['run_id'], r['repeat']) for r in d_all + g_all}
    print(f"distinct delta/gpu queries: {len(qs)}")

    dp = e2e_per_point(d_all)
    gp = e2e_per_point(g_all)
    bp = e2e_per_point(b_all)
    # bandwidth points: use the W1 re-measured single_b rows only (the
    # pre-crash bm1_*_bw rows measure the same keys with n=5 each and
    # would double the cell)
    bwb = e2e_per_point([r for r in bm
                         if r["run_id"].startswith("single_b")])

    # ---- latency tables: one per k, CPU 1t/36t + GPU ----
    for k in (16, 1024):
        print(f"\n### delta latency, k={k} (e2e ms, mean±sd of 5)\n")
        print("| N | RTT ms | CPU 1t | CPU 36t | GPU (dot) 36t |")
        print("|---|---|---|---|---|")
        for N in (2**14, 2**16, 2**18, 2**20):
            for d, dl in RTTS:
                print(f"| 2^{log2(N)} | {dl} | "
                      f"{cell(stat(pick(dp, N, k, 1, d)))} | "
                      f"{cell(stat(pick(dp, N, k, 36, d)))} | "
                      f"{cell(stat(pick(gp, N, k, 36, d)))} |")

    # ---- side-by-side vs beta at 36 threads ----
    for k in (16, 1024):
        print(f"\n### delta vs beta mode 1, 36 threads, k={k} "
              f"(e2e ms; ratio = beta/delta)\n")
        print("| N | RTT ms | beta | delta | GPU | beta/delta |")
        print("|---|---|---|---|---|---|")
        for N in (2**14, 2**16, 2**18, 2**20):
            for d, dl in RTTS:
                b, dd, g = (stat(pick(bp, N, k, 36, d)),
                            stat(pick(dp, N, k, 36, d)),
                            stat(pick(gp, N, k, 36, d)))
                ratio = "-" if (b is None or dd is None) else \
                    f"{b[0]/dd[0]:.2f}x"
                print(f"| 2^{log2(N)} | {dl} | {cell(b)} | {cell(dd)} | "
                      f"{cell(g)} | {ratio} |")

    print("\n### delta vs beta mode 1, 1 thread, k=16 / k=1024 "
          "(beta/delta)\n")
    print("| N | RTT ms | k=16 beta | k=16 delta | ratio | k=1024 beta | "
          "k=1024 delta | ratio |")
    print("|---|---|---|---|---|---|---|---|")
    for N in (2**14, 2**16, 2**18, 2**20):
        for d, dl in RTTS:
            cells = []
            for k in (16, 1024):
                b, dd = stat(pick(bp, N, k, 1, d)), stat(pick(dp, N, k, 1, d))
                cells += [cell(b), cell(dd)]
                cells.append(f"{b[0]/dd[0]:.2f}x" if (b and dd) else "-")
            print(f"| 2^{log2(N)} | {dl} | " + " | ".join(cells) + " |")

    # ---- bandwidth points at N=2^18, 36t, k=16 ----
    print("\n### bandwidth points, N=2^18, 36 threads, k=16 (e2e ms)\n")
    print("| RTT ms | bw | beta m1 | delta CPU | delta GPU |")
    print("|---|---|---|---|---|")
    for d, dl in ((0.0, "0"), (5.0, "10")):
        for bw in (10000.0, 1000.0):
            b = cell(stat(pick(bwb, 2**18, 16, 36, d, bw)))
            dd = cell(stat(dp.get((2**18, 16, 36, d, bw))))
            g = cell(stat(gp.get((2**18, 16, 36, d, bw))))
            print(f"| {dl} | {bw/1000:g} Gbps | {b} | {dd} | {g} |")

    # ---- per-phase compute (36t) ----
    def phase_stats(rows, N, k, d):
        sel = [r for r in rows
               if int(r["N"]) == N and int(r["k"]) == k
               and int(r["threads"]) == 36 and float(r["delay_ms"]) == d
               and float(r["bw_mbps"]) == 0]
        cols = ("dot_wall_ms", "shuffle_wall_ms", "stage1_wall_ms",
                "stage2_wall_ms", "final_wall_ms")
        out = {c: stat([float(r[c]) for r in sel if r[c]])
               for c in cols}
        out["rounds"] = stat([float(r["rounds_total"]) for r in sel
                              if r["rounds_total"]])
        out["evals"] = stat([float(r["evals"]) for r in sel if r["evals"]])
        out["e2e"] = stat([float(r["e2e_ms"]) for r in sel])
        return out

    for label, rows in (("CPU", d_all), ("GPU dot", g_all)):
        print(f"\n### per-phase compute, {label}, 36 threads, RTT 0 "
              "(wall ms)\n")
        print("| N | k | dot | shuffle | stage1 | stage2 | final | e2e |")
        print("|---|---|---|---|---|---|---|---|")
        for N in (2**14, 2**16, 2**18, 2**20):
            for k in (16, 1024):
                ps = phase_stats(rows, N, k, 0.0)
                print(f"| 2^{log2(N)} | {k} | " + " | ".join(
                    cell(ps[c]) for c in ("dot_wall_ms", "shuffle_wall_ms",
                                          "stage1_wall_ms",
                                          "stage2_wall_ms",
                                          "final_wall_ms", "e2e")) + " |")

    # ---- traffic per phase (36t, RTT 0, k=16; per party) ----
    print("\n### traffic and rounds, 36 threads, RTT 0, k=16 "
          "(per party)\n")
    print("| N | dot MiB | shuffle MiB | stage1 MiB | stage2 MiB | "
          "final MiB | total MiB | rounds | evals |")
    print("|---|---|---|---|---|---|---|---|---|")
    for N in (2**14, 2**16, 2**18, 2**20):
        sel = [r for r in d_all if int(r["N"]) == N and int(r["k"]) == 16
               and int(r["threads"]) == 36 and float(r["delay_ms"]) == 0.0]
        cols = ("dot_bytes", "bytes_shuffle", "bytes_stage1",
                "bytes_stage2", "bytes_final")
        mi = [stat([float(r[c]) for r in sel if r[c]]) for c in cols]
        cells = [f"{s[0]/2**20:.2f}" if s else "-" for s in mi]
        total = sum(s[0] for s in mi if s)
        rounds = stat([float(r["rounds_total"]) for r in sel
                       if r["rounds_total"]])
        evals = stat([float(r["evals"]) for r in sel if r["evals"]])
        print(f"| 2^{log2(N)} | " + " | ".join(cells) +
              f" | {total/2**20:.2f} | {rounds[0]:.1f} | "
              f"{evals[0]/1e6:.2f}M |")

    # ---- offline material, dealer time, regens ----
    print("\n### offline material and dealer time per server per query "
          "(36t rows)\n")
    print("| N | m1 | cap3 | provisioned MB | used MB | prov/used | "
          "dealer s | regen q / total q |")
    print("|---|---|---|---|---|---|---|---|")
    for N in (2**14, 2**16, 2**18, 2**20):
        sel = [r for r in d_all if int(r["N"]) == N
               and int(r["threads"]) == 36]
        prov = stat([float(r["provisioned_mb"]) for r in sel])
        used = stat([float(r["used_mb"]) for r in sel])
        dsec = stat([float(r["dealer_s"]) for r in sel])
        qs = {(r["run_id"], r["repeat"]) for r in sel}
        regen_q = len({(r["run_id"], r["repeat"]) for r in sel
                       if r.get("regens") and float(r["regens"]) > 0})
        m1 = min(512, N // 64)
        cap3 = (2 * N * 2 + m1 - 1) // m1
        print(f"| 2^{log2(N)} | {m1} | {cap3} | {cell(prov)} | "
              f"{cell(used)} | {prov[0]/used[0]:.2f} | {cell(dsec)} | "
              f"{regen_q}/{len(qs)} |")

    # analytic key-pool split (chosen config, public params, 1140 B/key)
    print("\n### provisioned keys by pool (computed from public "
          "parameters)\n")
    print("| N | sample m1(m1-1)/2 | stage1 (N-m1)*5 | stage2 cap2*s2 | "
          "final cap3(cap3-1)/2 | keys total | keys MB |")
    print("|---|---|---|---|---|---|---|")
    for N in (2**14, 2**16, 2**18, 2**20):
        m1 = min(512, N // 64)
        g1 = max(1, m1 // 32)
        s2 = (g1 - 1) // 2 + 1
        cap2 = -(-22 * N * g1 // (10 * m1))
        cap3 = (2 * N * 2 + m1 - 1) // m1
        pools = (m1 * (m1 - 1) // 2, (N - m1) * 5, cap2 * s2,
                 cap3 * (cap3 - 1) // 2)
        tot = sum(pools)
        print(f"| 2^{log2(N)} | " + " | ".join(str(p) for p in pools) +
              f" | {tot} | {tot*1140/2**20:.0f} |")

    # ---- lifecycle / hygiene ----
    created = sum(float(r["mat_created_mb"] or 0) for r in d_all + g_all)
    deleted = sum(float(r["mat_deleted_mb"] or 0) for r in d_all + g_all)
    shm_peak = max(float(r["shm_peak_mb"] or 0) for r in d_all + g_all)
    print(f"\nmaterial created {created/2**10:.1f} GiB, deleted "
          f"{deleted/2**10:.1f} GiB, peak /dev/shm dir "
          f"{shm_peak/2**10:.1f} GiB")
    loads = [float(r["load1"] or 0) for r in d_all]
    mems = [float(r["mem_avail_gb"] or 0) for r in d_all]
    print(f"load1 during CPU matrix: min {min(loads):.0f} max "
          f"{max(loads):.0f}; mem_avail min {min(mems):.0f} GB")


if __name__ == "__main__":
    main()
