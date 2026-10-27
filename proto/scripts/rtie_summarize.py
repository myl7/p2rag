#!/usr/bin/env python3
"""Aggregate the sharded tie-matrix logs (results/rtie/*.log).

Prints one row per (N, mode, variant, class): wrong, exhausted, per-k
expected, per-attempt restart rate p next to the profile's restart_sim,
plus the summed branch totals. Exits nonzero if any block has wrong > 0.
"""
import glob
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
LOGS = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    HERE, "../../results/rtie")

blk = re.compile(
    r"tie-exhaustive N=(\d+) mode=(\d+) v(\d+) class (\d+)-(\d+): "
    r"wrong=(\d+) exhausted=(\d+) \(per-k expected ([\d.]+)\) p=([\d.]+) "
    r"\(restart_sim ([\d.]+)\) cases=(\d+) attempts=(\d+) overflows=(\d+)")
brn = re.compile(
    r"tie-exhaustive N=(\d+) mode=(\d+) v(\d+) branch totals: "
    r"fin_lvl=(\d+)/(\d+)/(\d+) takeall=(\d+) final=(\d+) skip_final=(\d+) "
    r"p2_bucket=(\d+)/(\d+)/(\d+) restart_lvl=(\d+)/(\d+)/(\d+)/(\d+)")

rows = {}
branches = {}
for path in sorted(glob.glob(os.path.join(LOGS, "*.log"))):
    for line in open(path, errors="replace"):
        m = blk.search(line)
        if m:
            g = m.groups()
            key = (int(g[0]), int(g[1]), int(g[2]), int(g[3]), int(g[4]))
            r = rows.setdefault(
                key, [0] * 8)
            r[0] += int(g[5])   # wrong
            r[1] += int(g[6])   # exhausted
            r[2] += float(g[7])  # per-k expected
            r[3] += int(g[10])  # cases
            r[4] += int(g[11])  # attempts
            r[5] += int(g[12])  # overflows
            r[6] = float(g[9])  # restart_sim (same per key)
            continue
        m = brn.search(line)
        if m:
            g = [int(x) for x in m.groups()]
            key = (g[0], g[1], g[2])
            b = branches.setdefault(key, [0] * 13)
            for i, v in enumerate(g[3:]):
                b[i] += v

bad = 0
print("N,mode,variant,class,wrong,exhausted,perk_expected,attempts,"
      "overflows,p,restart_sim,ratio")
for key in sorted(rows):
    N, mode, var, kmin, kmax = key
    r = rows[key]
    p = r[5] / r[4] if r[4] else 0.0
    bad += r[0]
    print("%d,%d,%d,%d-%d,%d,%d,%.2f,%d,%d,%.4f,%.4f,%.2fx" %
          (N, mode, var, kmin, kmax, r[0], r[1], r[2], r[4], r[5], p, r[6],
           r[6] / p if p else 0.0))
print()
print("branch totals per (N, mode, variant): fin_lvl/takeall/final/"
      "skip_final/p2_bucket/restart_lvl")
for key in sorted(branches):
    b = branches[key]
    print("N=%d mode=%d v%d: fin=%d/%d/%d takeall=%d final=%d skip=%d "
          "p2b=%d/%d/%d rst=%d/%d/%d" % (key[0], key[1], key[2], b[0], b[1],
                                          b[2], b[3], b[4], b[5], b[6], b[7],
                                          b[8], b[9], b[10], b[11]))
sys.exit(1 if bad else 0)
