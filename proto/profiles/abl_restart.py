#!/usr/bin/env python3
"""Simulated per-attempt restart rate of the ablation baselines.

Runs --trials attempts (default 10^6) of the rank-only simulator
(sim.attempt, with the final-capacity check) per (baseline, N, k) on the
levels and caps of baseline_profiles.json, and copies the retrieval
profile's rows at the same (N, k) from results/F6/restart_sim_fixed.csv
(the same simulator and trial count). Writes
results/ablation/restart_sim.csv.
"""
import argparse
import csv
import json
import multiprocessing as mp
import os

import restart_study
import sim

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "../..")
OUT = os.path.join(ROOT, "results/ablation/restart_sim.csv")
FIXED = os.path.join(ROOT, "results/F6/restart_sim_fixed.csv")
KS = [1, 16, 100, 1024]

HEADER = [
    "# Simulated per-attempt restart rate (rank-only simulator with the final-capacity check).",
    "# profile: retrieval (profiles.json, copied from results/F6/restart_sim_fixed.csv) or a baseline of baseline_profiles.json.",
    "# N: corpus size.",
    "# k: simulated k.",
    "# levels: level types and sample sizes; caps: capacities of the sets leaving each level (last = final capacity F).",
    "# attempts: simulated attempts.",
    "# restarts / rate: restarted attempts and their fraction.",
    "# ub95: exact one-sided 95% upper bound of rate (Clopper-Pearson).",
    "# p_all_restart_A2: probability that both of A = 2 attempts restart (rate squared).",
]


def job(a):
  name, N, k, levels, caps, trials, seed = a
  sim.random.seed(seed)
  fails = sum(not sim.attempt(N, k, levels, caps)[0] for _ in range(trials))
  return name, N, k, fails


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--trials", type=int, default=10 ** 6)
  ap.add_argument("--procs", type=int, default=max(1, mp.cpu_count() - 1))
  args = ap.parse_args()
  with open(os.path.join(HERE, "baseline_profiles.json")) as f:
    base = [p for p in json.load(f) if not p.get("sim_only")]
  with open(os.path.join(HERE, "profiles.json")) as f:
    retr = json.load(f)
  jobs, seed = [], 9000
  for p in base:
    for k in KS:
      if k > p["N"] // 32: continue
      seed += 1
      jobs.append((p["profile"], p["N"], k, [tuple(x) for x in p["levels"]],
                   p["caps"], args.trials, seed))
  with mp.Pool(args.procs) as pool:
    res = pool.map(job, jobs, chunksize=1)
  rows = []
  with open(FIXED) as f:
    fixed = list(csv.DictReader(l for l in f if not l.startswith("#")))
  for N in sorted({p["N"] for p in base}):
    for k in KS:
      r = [x for x in fixed if int(x["N"]) == N and int(x["k"]) == k]
      e = [x for x in retr if x["N"] == N and x["kmin"] <= k <= x["kmax"]]
      if not r or not e: continue
      n, fl = int(r[0]["attempts"]), int(r[0]["restarts_new"])
      rows.append(("retrieval", N, k, e[0]["levels"], e[0]["caps"], n, fl))
  for name, N, k, fl in res:
    p = [x for x in base if x["profile"] == name and x["N"] == N][0]
    rows.append((name, N, k, p["levels"], p["caps"], args.trials, fl))
  os.makedirs(os.path.dirname(OUT), exist_ok=True)
  with open(OUT, "w", newline="") as f:
    f.write("\n".join(HEADER) + "\n")
    w = csv.writer(f)
    w.writerow(["profile", "N", "k", "levels", "caps", "attempts", "restarts",
                "rate", "ub95", "p_all_restart_A2"])
    for name, N, k, lv, caps, n, fl in rows:
      rate = fl / n
      w.writerow([name, N, k, " ".join("%s:%d" % tuple(x) for x in lv),
                  "/".join(map(str, caps)), n, fl, "%.6f" % rate,
                  "%.6f" % restart_study.upper95(fl, n),
                  "%.3e" % (rate * rate)])
      print(name, N, k, fl, "%.4f" % rate)


if __name__ == "__main__":
  main()
