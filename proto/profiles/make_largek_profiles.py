#!/usr/bin/env python3
"""Selection profiles for the large-k classes (k above 1024).

Same method as make_profiles.py: one fixed three-level profile per
(N, k class); the caps are the Q quantile of each level's set size at the
largest k of the class (8000 calibration trials); a profile is valid when
its simulated per-attempt restart rate is at most 5% at the smallest and
the largest k of the class (3000 trials each); the valid profile with the
fewest provisioned keys is kept.

Differences, both forced by large k:
- The grid is wider. Large k leaves sets of about k after level 1, so
  later levels need larger samples. Level 1 is P1 with m1 in 256..2048;
  level 2 is P1 or P2 with m2 in 128..4096; level 3 is F with m3 in
  16..256, or P1 / P2 with m3 in 512..2048. The small-k grid's
  m1 > m2 > m3 ordering is dropped.
- The grid has 528 shapes per class, so every shape is first screened with
  300 calibration trials; the SCREEN shapes with the fewest provisioned keys
  then run the full method above. Screening only orders the shapes; caps
  and restart rates of the kept row come from the full run.
- A shape whose level input capacity is below the next level's sample size
  is dropped (the dealer refuses it; the small-k grid never produced one).

Classes: (2^j + 1, 2^(j+1)) for 2^(j+1) from 2 min(1024, N/32) up to
KMAX[N] (N/4 at 2^14, 2^17 and 2^20, N/32 at 2^22). The frozen rows of profiles.json are not touched;
gen_profiles.py appends these rows after them. Output: profiles_largek.json
next to this script (fixed seeds, byte for byte reproducible).
"""
import argparse
import json
import multiprocessing as mp
import os

import sim

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "profiles_largek.json")

KMAX = {2 ** 20: 2 ** 18, 2 ** 22: 2 ** 17, 2 ** 14: 2 ** 12, 2 ** 17: 2 ** 15}
SCREEN = 24


def classes(N):
  # Doubling classes start above the small-k range min(1024, N/32), so
  # N = 2^14 (small-k range up to 512) starts with (513, 1024).
  top = min(1024, N // 32)
  out, lo, hi = [], top + 1, 2 * top
  while hi <= KMAX[N]:
    out.append((lo, hi))
    lo, hi = hi + 1, 2 * hi
  return out


def grid():
  l3 = [("F", m) for m in (16, 32, 64, 128, 256)]
  l3 += [(t, m) for t in ("P1", "P2") for m in (512, 1024, 2048)]
  out = []
  for m1 in (256, 512, 1024, 2048):
    for t2 in ("P1", "P2"):
      for m2 in (128, 256, 512, 1024, 2048, 4096):
        for t3 in l3:
          out.append([("P1", m1), (t2, m2), t3])
  return out


def fits(levels, caps):
  """The dealer needs each level's input capacity to hold its sample."""
  return all(caps[l - 1] >= levels[l][1] for l in (1, 2))


def screen_job(a):
  N, kc, levels, seed = a
  sim.random.seed(seed)
  caps = sim.calib_caps(N, kc[1], levels, 300)
  pk = sim.prov_keys(N, levels, caps) if fits(levels, caps) else float("inf")
  return (N, kc, levels, pk)


def full_job(a):
  N, kc, levels, seed = a
  sim.random.seed(seed)
  caps = sim.calib_caps(N, kc[1], levels, 8000)
  pk = sim.prov_keys(N, levels, caps)
  rr = max(sim.restart_rate(N, k, levels, caps, 3000) for k in kc)
  return (N, kc, levels, caps, pk, rr, sim.rounds(levels))


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--ns", default="1048576,4194304")
  ap.add_argument("--procs", type=int, default=max(1, mp.cpu_count() - 1))
  ap.add_argument("--out", default=OUT)
  args = ap.parse_args()
  Ns = [int(x) for x in args.ns.split(",")]
  jobs, seed = [], 900000
  for N in Ns:
    for kc in classes(N):
      for lv in grid():
        seed += 1
        jobs.append((N, kc, lv, seed))
  with mp.Pool(args.procs) as pool:
    scr = pool.map(screen_job, jobs, chunksize=4)
    full = []
    seed = 1900000
    for N in Ns:
      for kc in classes(N):
        rows = sorted([r for r in scr if r[0] == N and r[1] == kc], key=lambda r: r[3])
        for r in rows[:SCREEN]:
          seed += 1
          full.append((N, kc, r[2], seed))
    res = pool.map(full_job, full, chunksize=1)
  prof = []
  for N in Ns:
    for kc in classes(N):
      rows = [r for r in res if r[0] == N and r[1] == kc and r[5] <= 0.05
              and fits(r[2], r[3])]
      if not rows:
        print(f"N={N} class {kc}: no valid profile")
        continue
      b = min(rows, key=lambda r: r[4])
      prof.append(dict(N=N, kmin=kc[0], kmax=kc[1],
                       levels=[list(x) for x in b[2]], caps=b[3],
                       eps=sim.EPS, z=sim.Z, q=sim.Q, prov_keys=b[4],
                       keys_per_doc=round(b[4] / N, 3),
                       restart_sim=round(b[5], 4), rounds=b[6]))
  with open(args.out, "w") as f: json.dump(prof, f, indent=1)
  for p in prof:
    print("%8d %7d-%-7d %-28s caps=%-26s keys/doc=%.2f restart=%.3f "
          "rounds=%d" % (p["N"], p["kmin"], p["kmax"],
                         " ".join("%s:%d" % tuple(x) for x in p["levels"]),
                         "/".join(map(str, p["caps"])), p["keys_per_doc"],
                         p["restart_sim"], p["rounds"]))


if __name__ == "__main__":
  main()
