#!/usr/bin/env python3
"""Restart study of the large-k rows (profiles_largek.json).

Same as restart_study.py: --trials simulated attempts (default 10^6) per
row at the class's smallest and largest k, with the exact one-sided 95%
upper bound. The trials of one (row, k) are split into chunks with their
own seeds so all processes stay busy. Output: a CSV with a header comment
per column (--out).
"""
import argparse
import json
import multiprocessing as mp
import os
import random

import sim
from restart_study import upper95

HERE = os.path.dirname(os.path.abspath(__file__))
CHUNK = 50000


def job(a):
  N, k, levels, caps, n, seed = a
  random.seed(seed)
  sim.random.seed(seed)
  return sum(not sim.attempt(N, k, levels, caps)[0] for _ in range(n))


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--trials", type=int, default=10 ** 6)
  ap.add_argument("--out", required=True)
  ap.add_argument("--procs", type=int, default=max(1, mp.cpu_count() - 1))
  args = ap.parse_args()
  with open(os.path.join(HERE, "profiles_largek.json")) as f:
    prof = json.load(f)
  keys, jobs, seed = [], [], 7700000
  for p in prof:
    lv = [tuple(x) for x in p["levels"]]
    for k in (p["kmin"], p["kmax"]):
      keys.append((p, k))
      for c in range(0, args.trials, CHUNK):
        seed += 1
        jobs.append((len(keys) - 1, (p["N"], k, lv, p["caps"], min(CHUNK, args.trials - c), seed)))
  with mp.Pool(args.procs) as pool:
    res = pool.map(job, [j for _, j in jobs], chunksize=1)
  fails = [0] * len(keys)
  for (i, _), x in zip(jobs, res): fails[i] += x
  with open(args.out, "w") as f:
    f.write("# Simulated restart rate of the large-k profile rows (proto/profiles/lk_restart.py).\n"
            "# N: corpus size. class: k range of the row. k: simulated k (kmin and kmax of the row).\n"
            "# levels: level types and sample sizes. caps: capacities (last = final-stage F).\n"
            "# keys_per_doc: provisioned comparison keys / N. attempts: simulated attempts.\n"
            "# restarts / rate: restarted attempts and their fraction. ub95: exact one-sided 95% upper bound.\n"
            "# p_all_restart_A2: rate squared (both of A = 2 independent attempts restart).\n")
    f.write("N,class,k,levels,caps,keys_per_doc,attempts,restarts,rate,ub95,p_all_restart_A2\n")
    for (p, k), x in zip(keys, fails):
      r = x / args.trials
      line = "%d,%d-%d,%d,%s,%s,%.3f,%d,%d,%.6f,%.6f,%.3g" % (
          p["N"], p["kmin"], p["kmax"], k, " ".join("%s:%d" % tuple(l) for l in p["levels"]),
          "/".join(map(str, p["caps"])), p["prov_keys"] / p["N"], args.trials, x, r,
          upper95(x, args.trials), r * r)
      f.write(line + "\n")
      print(line)


if __name__ == "__main__":
  main()
