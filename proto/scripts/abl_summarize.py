#!/usr/bin/env python3
"""Summarize the profile ablation: results/ablation/latency.csv (per-query
rows of run_local.py f6 --stage abl), the profile tables and the simulated
restart rates into results/ablation/summary.csv and a Markdown table."""
import csv
import json
import os
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "../..")
RES = os.path.join(ROOT, "results/ablation")
PROF = os.path.join(ROOT, "proto/profiles")

HEADER = [
    "# Profile ablation summary, one row per (profile, N, k); 36 threads per server, L = 1024, single host.",
    "# profile: retrieval (the paper's profiles.json) or a general-rank baseline (baseline_profiles.json).",
    "# N, k: corpus size and documents requested.",
    "# levels / caps: level types and sample sizes, and the capacity of the set leaving each level (last = final F).",
    "# keys_per_doc: provisioned selection DCF keys per attempt divided by N (prov_keys / N).",
    "# mat_mib_attempt: dealer material per server per attempt (MiB; median S0 provisioned bytes over queries without a restart).",
    "# mat_gib_query: dealer material per query for both servers at A = 2 attempts (GiB).",
    "# dealer_s: mean dealer time to generate one query's material (both servers, 2 attempts, 32 threads).",
    "# ss_mib: mean server-server selection bytes per query, both directions (MiB).",
    "# rounds: mean inter-server messages sent by S0 in the selection.",
    "# level_ms: P50 of S0's time in the three selection levels plus the final stage (the part the profile changes; dot product and shuffle excluded).",
    "# select_p50_ms / select_p95_ms: server selection time (max of S0 and S1).",
    "# total_p50_ms / total_p95_ms: user-perceived latency (request sent to last document decrypted).",
    "# n: measured queries (all verified: top-k equals the plaintext top-k and all k documents decrypt).",
    "# restarts_real: restarted attempts over executed attempts in the measured and warm-up queries.",
    "# restart_sim: simulated per-attempt restart rate at this k (10^6 attempts, restart_sim.csv).",
]


def q(v, p):
  v = sorted(v)
  return v[min(len(v) - 1, max(0, int(-(-p * len(v) // 1)) - 1))]


PROF_HEADER = [
    "# Selection profiles of the ablation, one row per (profile, N, k class); simulator values.",
    "# profile: retrieval (profiles.json), gr_p2 / gr_f (general-rank baselines, measured), gr_p2_4lvl (simulator only: four levels, which the C++ code does not support).",
    "# N: corpus size. kmin-kmax: k class (a baseline row serves every k).",
    "# levels / caps: level types and sample sizes, and the capacity of the set leaving each level (last = final F).",
    "# calib_rank: rank at which the caps are the 0.995 quantile (largest k of the class, or N/2 for the baselines).",
    "# keys_per_doc: provisioned selection DCF keys per attempt / N.",
    "# key_gib_attempt: keys_per_doc * N * 1111 B (2^20) or 1071 B (2^18) per server per attempt (GiB), keys only.",
    "# rounds: worst-case inter-server rounds of the profile (sim.rounds; a query that finishes early uses fewer).",
    "# restart_sim: generator's restart estimate (max over the calibration ranks, 3000 attempts each).",
    "# measured: 1 if the profile was run in the C++ protocol.",
]


def write_profiles(tabs, measured):
  out = []
  for name, rows in tabs.items():
    for p in rows:
      if p["N"] not in (2 ** 18, 2 ** 20): continue
      kb = 1111 if p["N"] == 2 ** 20 else 1071
      out.append(dict(
          profile=name, N=p["N"], kclass="%d-%d" % (p["kmin"], p["kmax"]),
          levels=" ".join("%s:%d" % tuple(x) for x in p["levels"]),
          caps="/".join(map(str, p["caps"])),
          calib_rank=p.get("calib_rank", p["kmax"]),
          keys_per_doc=round(p["prov_keys"] / p["N"], 3),
          key_gib_attempt=round(p["prov_keys"] * kb / 2 ** 30, 2),
          rounds=p["rounds"], restart_sim=p["restart_sim"],
          measured=int((name, p["N"]) in measured)))
  with open(os.path.join(RES, "profiles.csv"), "w", newline="") as f:
    f.write("\n".join(PROF_HEADER) + "\n")
    w = csv.DictWriter(f, fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(out)


def main():
  rows = list(csv.DictReader(open(os.path.join(RES, "latency.csv"))))
  sim = {}
  with open(os.path.join(RES, "restart_sim.csv")) as f:
    for r in csv.DictReader(l for l in f if not l.startswith("#")):
      sim[(r["profile"], int(r["N"]), int(r["k"]))] = float(r["rate"])
  tabs = {"retrieval": json.load(open(os.path.join(PROF, "profiles.json")))}
  for p in json.load(open(os.path.join(PROF, "baseline_profiles.json"))):
    tabs.setdefault(p["profile"], []).append(p)
  pts = {}
  for r in rows:
    pts.setdefault(r["point"], []).append(r)
  out = []
  for point, rs in pts.items():
    prof = point.split("_N")[0][len("abl_"):]
    N, k = int(rs[0]["N"]), int(rs[0]["k"])
    e = [p for p in tabs[prof] if p["N"] == N and
         p.get("kmin", 1) <= k <= p.get("kmax", 1024)][0]
    meas = [r for r in rs if r["phase"] == "measured" and r["valid"] == "1"]
    assert all(r["verify_ok"] == "1" for r in rs if r["failed"] != "1")
    sel = [max(float(r["s0_select_ms"]), float(r["s1_select_ms"]))
           for r in meas]
    tot = [float(r["u_total_ms"]) for r in meas]
    restarts = sum(int(r["restarts"]) for r in rs)
    executed = sum(int(r["restarts"]) + (0 if r["failed"] == "1" else 1)
                   for r in rs)
    # Material of one attempt: S0's provisioned bytes in queries without a
    # restart (one attempt loaded). s0_mat_file_mb is sampled once per
    # deployment, so it is not used.
    mat = statistics.median(float(r["s0_prov_mb"]) for r in rs
                            if r["restarts"] == "0")
    out.append(dict(
        profile=prof, N=N, k=k,
        levels=" ".join("%s:%d" % tuple(x) for x in e["levels"]),
        caps="/".join(map(str, e["caps"])),
        keys_per_doc=round(e["prov_keys"] / N, 3),
        mat_mib_attempt=round(mat, 1),
        mat_gib_query=round(mat * 2 * int(rs[0]["attempts"]) / 1024, 2),
        dealer_s=round(statistics.mean(float(r["dealer_s"]) for r in rs), 2),
        ss_mib=round(statistics.mean(
            (float(r["ss_s0_bytes"]) + float(r["ss_s1_bytes"])) / 2 ** 20
            for r in meas), 2),
        rounds=round(statistics.mean(float(r["ss_rounds"]) for r in meas), 2),
        level_ms=round(q([sum(float(r["s0_level%d_ms" % i]) for i in (1, 2, 3))
                            + float(r["s0_final_ms"]) for r in meas], 0.5), 1),
        select_p50_ms=round(q(sel, 0.5), 1), select_p95_ms=round(q(sel, 0.95), 1),
        total_p50_ms=round(q(tot, 0.5), 1), total_p95_ms=round(q(tot, 0.95), 1),
        n=len(meas),
        restarts_real="%d/%d" % (restarts, executed),
        restart_sim=sim.get((prof, N, k), "")))
  write_profiles(tabs, {(r["profile"], r["N"]) for r in out})
  order = {"retrieval": 0, "gr_p2": 1, "gr_f": 2}
  out.sort(key=lambda r: (r["N"], r["k"], order.get(r["profile"], 9)))
  with open(os.path.join(RES, "summary.csv"), "w", newline="") as f:
    f.write("\n".join(HEADER) + "\n")
    w = csv.DictWriter(f, fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(out)
  cols = ["profile", "N", "k", "keys_per_doc", "mat_mib_attempt", "ss_mib",
          "rounds", "level_ms", "select_p50_ms", "total_p50_ms", "restarts_real",
          "restart_sim"]
  print("| " + " | ".join(cols) + " |")
  print("|" + "---|" * len(cols))
  for r in out: print("| " + " | ".join(str(r[c]) for c in cols) + " |")


if __name__ == "__main__":
  main()
