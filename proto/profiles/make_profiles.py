#!/usr/bin/env python3
"""Generate the fixed selection profiles (levels and caps) per (N, k class).

Profiles are public constants: the dealer provisions from them before a
query arrives, and both servers load the same table. Caps are the Q
quantile of each level's set size at the largest k of the class.

k is supported up to min(1024, N / 32) in three classes: (1, 16), (17, 256)
and (257, 1024), clipped to that bound. Output: profiles.json next to this
script, byte for byte (fixed seed sequence). --extra-n appends rows for
further corpus sizes after the frozen ones; with --only-extra the frozen
rows are copied from the existing profiles.json and only the extra sizes'
jobs run (their seeds are the same either way).
"""
import argparse
import json
import multiprocessing as mp
import os

import sim

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "profiles.json")

FROZEN_NS = [512, 1024, 2 ** 14, 2 ** 16, 2 ** 18, 2 ** 20, 2 ** 22, 2 ** 17]


def classes(N):
  """All classes of the generator grid: the three supported k classes plus
  the wide bracket class (bracket at level 1). The wide class exists only
  to keep the seed sequence of the job enumeration stable; its rows are
  dropped from the output."""
  cs = [(1, 16), (17, 256), (257, 1024)]
  cs = [(a, min(b, N // 32)) for a, b in cs if a <= N // 32]
  top = cs[-1][1] if cs else 0
  cs.append((top + 1, N))
  return cs


def grid(N, kc):
  wide = kc[1] == N
  t1 = "P2" if wide else "P1"
  m1s = [m for m in (32, 64, 128, 256, 512) if m <= N // 8]
  m1s = m1s[-2:] if N >= 2 ** 14 else m1s
  out = []
  for m1 in m1s:
    for m2 in (16, 32, 64, 128):
      if m2 >= m1: continue
      for m3 in (8, 16, 32):
        if m3 >= m2: continue
        out.append(("two-F", [(t1, m1), ("F", m2), ("F", m3)]))
        for t2 in ("P1", "P2"):
          out.append(("P-P-F", [(t1, m1), (t2, m2), ("F", m3)]))
  return out


def job(args):
  N, kc, tag, levels, seed = args
  sim.random.seed(seed)
  if kc[1] == N:  # wide class: the median is the hardest rank
    kcal = N // 2
    ks = sorted({kc[0], N // 4, N // 2, 3 * N // 4, N - 1})
  else:
    kcal, ks = kc[1], [kc[0], kc[1]]
  caps = sim.calib_caps(N, kcal, levels, 8000)
  pk = sim.prov_keys(N, levels, caps)
  rr = max(sim.restart_rate(N, k, levels, caps, 3000) for k in ks)
  return (tag, N, kc, levels, caps, pk, rr, sim.rounds(levels))


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--extra-n", default="",
                  help="comma-separated extra corpus sizes (rows appended)")
  ap.add_argument("--only-extra", action="store_true",
                  help="keep the frozen rows of profiles.json, run only --extra-n")
  args = ap.parse_args()
  extra = [int(x) for x in args.extra_n.split(",") if x.strip()]
  Ns = list(dict.fromkeys(FROZEN_NS + extra))
  # Jobs are enumerated exactly as the historical grid (all tags and all
  # classes) so every kept job keeps its seed; dropped jobs are assigned a
  # seed but never run.
  jobs, seeds = [], []
  seed = 100
  for N in Ns:
    for kc in classes(N):
      for tag, lv in grid(N, kc):
        seed += 1
        jobs.append((N, kc, tag, lv, seed))
  run = [(N, kc, tag, lv, sd) for (N, kc, tag, lv, sd) in jobs
         if tag == "P-P-F" and kc[1] != N
         and not (args.only_extra and N in FROZEN_NS)]
  kept = []
  if args.only_extra:
    with open(OUT) as f:
      kept = [p for p in json.load(f) if p["N"] in FROZEN_NS]
  with mp.Pool(max(1, mp.cpu_count() - 2)) as pool:
    res = pool.map(job, run, chunksize=1)
  prof = list(kept)
  for N in Ns:
    if args.only_extra and N in FROZEN_NS: continue
    for kc in classes(N):
      if kc[1] == N: continue
      if N == 2 ** 16 and kc == (1, 16):
        # The evaluation retained this deployed row and its calibration estimate.
        levels = [("P1", 256), ("P1", 64), ("F", 8)]
        caps, rr = [1901, 169, 44], 0.017
        pk = sim.prov_keys(N, levels, caps)
        rounds = sim.rounds(levels)
      else:
        rows = [r for r in res if r[1] == N and r[2] == kc and r[6] <= 0.05]
        if not rows: continue
        _, _, _, levels, caps, pk, rr, rounds = min(rows, key=lambda r: r[5])
      prof.append(dict(N=N, kmin=kc[0], kmax=kc[1],
                       levels=[list(x) for x in levels], caps=caps,
                       eps=sim.EPS, z=sim.Z, q=sim.Q, prov_keys=pk,
                       keys_per_doc=round(pk / N, 3),
                       restart_sim=round(rr, 4), rounds=rounds))
  with open(OUT, "w") as f: json.dump(prof, f, indent=1)
  for p in prof:
    print("%8d %5d-%-8d %-28s caps=%-22s keys/doc=%.2f restart=%.3f "
          "rounds=%d" % (p["N"], p["kmin"], p["kmax"],
                         " ".join("%s:%d" % tuple(x) for x in p["levels"]),
                         "/".join(map(str, p["caps"])), p["keys_per_doc"],
                         p["restart_sim"], p["rounds"]))


if __name__ == "__main__":
  main()
