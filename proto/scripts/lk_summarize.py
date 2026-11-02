#!/usr/bin/env python3
"""Summarize the large-k sweep: results/largek/latency.csv (per-query rows
of run_local.py f6 --stage largek), the compiled profile rows and the
simulated restart rates into results/largek/summary.csv and a Markdown
table on stdout."""
import csv
import json
import os
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "../..")
RES = os.path.join(ROOT, "results/largek")
PROF = os.path.join(ROOT, "proto/profiles")

HEADER = [
    "# Large-k sweep summary, one row per (N, k, threads); L = 1024, single host, A = 2 attempts provisioned.",
    "# N, k: corpus size and documents requested. threads: threads per server.",
    "# kclass / levels / caps: the profile row serving k (level types and sample sizes; capacity of the set leaving each level, last = final F).",
    "# keys_per_doc: provisioned selection DCF keys per attempt / N (prov_keys / N).",
    "# keys_l1, keys_l2, keys_l3, keys_final: provisioned keys per level / N (sample pairs plus candidate keys; final = F(F-1)/2).",
    "# pir_buckets: PIR bucket count B of the k class.",
    "# mat_mib_attempt: dealer material per server per attempt (MiB; median S0 provisioned bytes over queries without a restart).",
    "# dealer_s: mean dealer time for one query's material (both servers, 2 attempts, 32 threads).",
    "# rounds: mean inter-server messages sent by S0 in the selection.",
    "# ss_mib: mean server-server selection bytes per query, both directions (MiB).",
    "# up_kib / down_kib: mean user-to-S0 and S0-to-user bytes per query (query request plus PIR batch; reply rows plus PIR answer), KiB, per server link.",
    "# level_ms: P50 of S0's time in the three selection levels plus the final stage.",
    "# select_p50_ms: P50 server selection time (max of S0 and S1). pir_p50_ms: P50 user PIR time (key generation, transfer incl. server answer, decryption).",
    "# pir_keygen_ms / pir_transfer_ms / pir_decode_ms: P50 of the user's PIR parts (placement and DPF key generation; request sent to answers received, incl. the server answer; XOR and GCM decryption). pir_answer_ms: P50 of S0's PIR answer computation.",
    "# total_p50_ms / total_p95_ms: user-perceived latency (request sent to last document decrypted).",
    "# n: valid measured queries (20 per point unless noted in the report). verified: queries (warm-up and measured) with top-k equal to the plaintext top-k and all k documents decrypted, over all queries.",
    "# restarts_real: restarted attempts over executed attempts (warm-up and measured).",
    "# restart_sim: simulated per-attempt restart rate at this k (10^6 attempts; results/largek/restart_sim.csv or results/F6/restart_sim_fixed.csv).",
]


def q(v, p):
  v = sorted(v)
  return v[min(len(v) - 1, max(0, int(-(-p * len(v) // 1)) - 1))]


def level_keys(N, p):
  per = {"P1": 1, "P2": 2}
  n_in, out = N, []
  for (t, m), cap in zip(p["levels"], p["caps"]):
    out.append(m * (m - 1) // 2 + (n_in - m) * per.get(t, m))
    n_in = cap
  out.append(n_in * (n_in - 1) // 2)
  return [x / N for x in out]


def main():
  # latency.csv plus the per-point rerun files latency_*.csv.
  rows = []
  for fn in sorted(os.listdir(RES)):
    if fn.startswith("latency") and fn.endswith(".csv"):
      rows += list(csv.DictReader(open(os.path.join(RES, fn))))
  prof = json.load(open(os.path.join(PROF, "profiles.json")))
  prof += json.load(open(os.path.join(PROF, "profiles_largek.json")))
  buckets = json.load(open(os.path.join(PROF, "pir_buckets.json")))
  buckets += json.load(open(os.path.join(PROF, "pir_buckets_largek.json")))
  sim = {}
  with open(os.path.join(RES, "restart_sim.csv")) as f:
    for r in csv.DictReader(l for l in f if not l.startswith("#")):
      sim[(int(r["N"]), int(r["k"]))] = r["rate"]
  f6 = os.path.join(ROOT, "results/F6/restart_sim_fixed.csv")
  if os.path.exists(f6):
    with open(f6) as f:
      for r in csv.DictReader(l for l in f if not l.startswith("#")):
        sim.setdefault((int(r["N"]), int(r["k"])), r["rate_new"])
  pts = {}
  for r in rows: pts.setdefault(r["point"], []).append(r)
  out = []
  for point, rs in pts.items():
    N, k, th = int(rs[0]["N"]), int(rs[0]["k"]), int(rs[0]["threads"])
    e = [p for p in prof if p["N"] == N and p["kmin"] <= k <= p["kmax"]][0]
    B = [b["buckets"] for b in buckets if b["kmin"] <= k <= b["kmax"]][0]
    meas = [r for r in rs if r["phase"] == "measured" and r["valid"] == "1"]
    if not meas: continue  # point still running
    ok = sum(1 for r in rs if r["verify_ok"] == "1")
    sel = [max(float(r["s0_select_ms"]), float(r["s1_select_ms"])) for r in meas]
    tot = [float(r["u_total_ms"]) for r in meas]
    restarts = sum(int(r["restarts"]) for r in rs)
    executed = sum(int(r["restarts"]) + (0 if r["failed"] == "1" else 1) for r in rs)
    mats = [float(r["s0_prov_mb"]) for r in rs if r["restarts"] == "0"]
    lk = level_keys(N, e)
    out.append(dict(
        N=N, k=k, threads=th, kclass="%d-%d" % (e["kmin"], e["kmax"]),
        levels=" ".join("%s:%d" % tuple(x) for x in e["levels"]),
        caps="/".join(map(str, e["caps"])),
        keys_per_doc=round(e["prov_keys"] / N, 3),
        keys_l1=round(lk[0], 3), keys_l2=round(lk[1], 3), keys_l3=round(lk[2], 3),
        keys_final=round(lk[3], 3), pir_buckets=B,
        mat_mib_attempt=round(statistics.median(mats), 1) if mats else "",
        dealer_s=round(statistics.mean(float(r["dealer_s"]) for r in rs), 2),
        rounds=round(statistics.mean(float(r["ss_rounds"]) for r in meas), 2),
        ss_mib=round(statistics.mean((float(r["ss_s0_bytes"]) + float(r["ss_s1_bytes"])) / 2 ** 20
                                     for r in meas), 2),
        up_kib=round(statistics.mean((float(r["us_query_up_bytes"]) + float(r["us_pir_up_bytes"])) / 1024
                                     for r in meas), 1),
        down_kib=round(statistics.mean((float(r["us_query_down_bytes"]) + float(r["us_pir_down_bytes"])) / 1024
                                       for r in meas), 1),
        level_ms=round(q([sum(float(r["s0_level%d_ms" % i]) for i in (1, 2, 3)) + float(r["s0_final_ms"])
                          for r in meas], 0.5), 1),
        select_p50_ms=round(q(sel, 0.5), 1),
        pir_p50_ms=round(q([float(r["u_pir_ms"]) for r in meas], 0.5), 1),
        pir_keygen_ms=round(q([float(r["u_pir_keygen_ms"]) for r in meas], 0.5), 1),
        pir_transfer_ms=round(q([float(r["u_pir_transfer_ms"]) for r in meas], 0.5), 1),
        pir_decode_ms=round(q([float(r["u_pir_decode_ms"]) for r in meas], 0.5), 1),
        pir_answer_ms=round(q([float(r["s0_pir_answer_ms"]) for r in meas], 0.5), 1),
        total_p50_ms=round(q(tot, 0.5), 1), total_p95_ms=round(q(tot, 0.95), 1),
        n=len(meas), verified="%d/%d" % (ok, len(rs)),
        restarts_real="%d/%d" % (restarts, executed),
        restart_sim=sim.get((N, k), "")))
  out.sort(key=lambda r: (r["N"], -r["threads"], r["k"]))
  with open(os.path.join(RES, "summary.csv"), "w", newline="") as f:
    f.write("\n".join(HEADER) + "\n")
    w = csv.DictWriter(f, fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(out)
  cols = ["N", "k", "threads", "keys_per_doc", "mat_mib_attempt", "dealer_s", "rounds", "ss_mib",
          "up_kib", "down_kib", "level_ms", "select_p50_ms", "pir_p50_ms", "total_p50_ms",
          "verified", "restarts_real", "restart_sim"]
  print("| " + " | ".join(cols) + " |")
  print("|" + "---|" * len(cols))
  for r in out: print("| " + " | ".join(str(r[c]) for c in cols) + " |")


if __name__ == "__main__":
  main()
