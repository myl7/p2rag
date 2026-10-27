#!/usr/bin/env python3
"""Revision 3/4 T6b: aggregate results/v2_tune.csv, compare with V0
(matrix_d2.csv) at the same points, apply the decision rule:
choose the nested-sampling final stage (code flag V2) iff its
provisioned material at N=2^20 is <= 1/3 of V0's 51 GB and its mean
latency over RTT 1+10 ms at 2^18 is <= 1.15x V0's."""

import csv
import re
import sys
from collections import defaultdict


def e2e(rows):
    per = defaultdict(dict)
    for r in rows:
        per[(r["run_id"], r["repeat"])][int(r["party"])] = float(r["e2e_ms"])
    return [max(v.values()) for v in per.values()]


def stat(v):
    if not v:
        return None
    mu = sum(v) / len(v)
    sd = (sum((x - mu) ** 2 for x in v) / len(v)) ** 0.5
    return mu, sd, len(v)


tune = list(csv.DictReader(open(sys.argv[1])))
v0 = [r for r in csv.DictReader(open(sys.argv[2]))
      if r["run_id"].startswith("dm_") and int(r["N"]) == 2 ** 18
      and int(r["threads"]) == 36 and float(r["delay_ms"]) in (0.5, 5.0)
      and float(r["bw_mbps"]) == 0]

# V0 baseline: mean over RTT 1+10, both k.
v0m, _, _ = stat(e2e(v0))
print(f"V0 baseline 2^18 RTT{{1,10}} both k: mean {v0m:.1f} ms "
      f"({len(e2e(v0))} queries)")

cfgs = defaultdict(lambda: defaultdict(list))
prov20 = defaultdict(list)
for r in tune:
    m = re.match(r"v2t_(h1-\d+_s2-\d+_m3-\d+_h3-\d+_c3f-\d+_c4f-\d+)", r["run_id"])
    if not m:
        continue
    cfg = m.group(1)
    N, k, thr = int(r["N"]), int(r["k"]), int(r["threads"])
    d, bw = float(r["delay_ms"]), float(r["bw_mbps"])
    if bw != 0:
        continue
    per = cfgs[cfg][(N, k, d)]
    per.append(r)

print(f"\n{'config':44s} {'mean 1+10ms':>11s} {'vs V0':>6s} "
      f"{'prov 2^20 GB':>12s} {'regens':>6s}")
best = None
for cfg in sorted(cfgs):
    pts = []
    ok = True
    regens = 0
    for (N, k, d), rows in sorted(cfgs[cfg].items()):
        s = stat(e2e(rows))
        regens += sum(int(float(r["regens"] or 0)) for r in rows) // 2
        if N == 2 ** 18 and d in (0.5, 5.0):
            pts.append(s[0])
        if N == 2 ** 20:
            for r in rows:
                prov20[cfg].append(float(r["provisioned_mb"]))
    mean = sum(pts) / len(pts) if pts else float("nan")
    prov = max(prov20[cfg]) / 1024 if prov20[cfg] else float("nan")
    ratio = mean / v0m if v0m else float("nan")
    print(f"{cfg:44s} {mean:11.1f} {ratio:5.2f}x {prov:12.2f} {regens:6d}")
    if best is None or mean < best[1]:
        best = (cfg, mean, ratio, prov)

# The rule qualifies ANY config: material <= 51/3 GB and latency
# <= 1.15x V0. Among qualifiers, take the lowest mean latency.
qual = []
for cfg2, rows2 in cfgs.items():
    pts2 = [stat(e2e(rows2)) for (N, k, d), rows2 in sorted(cfgs[cfg2].items())
            if N == 2 ** 18 and d in (0.5, 5.0)]
    pts2 = [s[0] for s in pts2 if s]
    if not pts2 or not prov20[cfg2]:
        continue
    m2 = sum(pts2) / len(pts2)
    pv2 = max(prov20[cfg2]) / 1024
    if pv2 <= 51 / 3 and m2 / v0m <= 1.15:
        qual.append((m2, cfg2, pv2))
qual.sort()
print()
if qual:
    m2, cfg2, pv2 = qual[0]
    print(f"DECISION: nested sampling final stage WINS with {cfg2}: "
          f"mean {m2:.1f} ms ({m2/v0m:.2f}x V0), provisioned at 2^20 "
          f"{pv2:.1f} GB (limit {51/3:.1f}); {len(qual)} of "
          f"{len(cfgs)} configs qualify")
else:
    print("DECISION: keep direct all-pairs final stage (no config "
          "meets both thresholds)")
