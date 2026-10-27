#!/usr/bin/env python3
"""Aggregate the sharded tie-matrix logs (results/tie/*.log).

Prints one row per (N, mode, class): wrong, exhausted, per-k expected,
per-attempt restart rate p next to the profile's restart_sim, plus the
summed branch totals. Exits nonzero if any block has wrong > 0.
"""
import glob
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
LOGS = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    HERE, "../../results/tie")

blk = re.compile(
    r"tie-exhaustive N=(\d+) mode=(\d+) class (\d+)-(\d+): "
    r"wrong=(\d+) exhausted=(\d+) \(per-k expected ([\d.]+)\) p=([\d.]+) "
    r"\(restart_sim ([\d.]+)\) cases=(\d+) attempts=(\d+) overflows=(\d+)")
brn = re.compile(
    r"tie-exhaustive N=(\d+) mode=(\d+) branch totals: "
    r"fin_lvl=(\d+)/(\d+)/(\d+) takeall=(\d+) final=(\d+) skip_final=(\d+) "
    r"p2_bucket=(\d+)/(\d+)/(\d+) restart_lvl=(\d+)/(\d+)/(\d+)/(\d+)")

rows = {}
branches = {}
for path in sorted(glob.glob(os.path.join(LOGS, "*.log"))):
    for line in open(path, errors="replace"):
        m = blk.search(line)
        if m:
            key = (int(m.group(1)), int(m.group(2)), int(m.group(3)),
                   int(m.group(4)))
            r = rows.setdefault(key, [0] * 8)
            r[0] += int(m.group(5))  # wrong
            r[1] += int(m.group(6))  # exhausted
            r[2] = max(r[2], float(m.group(7)))  # per-k expected
            r[3] += int(m.group(11))  # cases
            r[4] += int(m.group(12))  # attempts
            r[5] += int(m.group(13))  # overflows
            r[6] = max(r[6], float(m.group(9)))  # restart_sim
            continue
        m = brn.search(line)
        if m:
            key = (int(m.group(1)), int(m.group(2)))
            b = branches.setdefault(key, [0] * 13)
            vals = [int(x) for x in m.groups()[2:]]
            for i, v in enumerate(vals):
                b[i] += v

bad = 0
print("N,mode,class,wrong,exhausted,expected_exh,p,restart_sim,cases,"
      "attempts,overflows")
for key in sorted(rows):
    r = rows[key]
    wrong, exhausted, exp, cases, att, ovf, rsim = (r[0], r[1], r[2], r[3],
                                                    r[4], r[5], r[6])
    bad += wrong
    print("%d,%d,%d-%d,%d,%d,%.2f,%.4f,%.4f,%d,%d,%d" % (
        key[0], key[1], key[2], key[3], wrong, exhausted, exp,
        att and ovf / att or 0.0, rsim, cases, att, ovf))
print()
print("N,mode,fin_lvl,takeall,final,skip_final,p2_bucket,restart_lvl")
for key in sorted(branches):
    b = branches[key]
    print("%d,%d,%d/%d/%d,%d,%d,%d,%d/%d/%d,%d/%d/%d/%d" % (
        key[0], key[1], b[0], b[1], b[2], b[3], b[4], b[5],
        b[6], b[7], b[8], b[9], b[10], b[11], b[12]))
sys.exit(1 if bad else 0)
