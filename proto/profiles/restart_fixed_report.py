#!/usr/bin/env python3
"""Assemble results/F6/restart_sim_fixed.csv and restart_sim_vs_real.csv.

Inputs: the raw output of restart_study.py run with the fixed simulator
(sim rows plus real rows) and the old F6 restart_sim.csv.
"""
import csv
import sys

from restart_study import binom_cdf

raw, old, out, out_real = sys.argv[1:5]


def cp(x, n, alpha=0.05):
    """Two-sided exact (Clopper-Pearson) interval."""
    def bis(f, lo, hi):
        for _ in range(60):
            mid = (lo + hi) / 2
            if f(mid): lo = mid
            else: hi = mid
        return (lo + hi) / 2
    lo = 0.0 if x == 0 else bis(lambda p: 1 - binom_cdf(x - 1, n, p) < alpha / 2, 0.0, x / n)
    hi = 1.0 if x >= n else bis(lambda p: binom_cdf(x, n, p) > alpha / 2, x / n, 1.0)
    return lo, hi


rows = list(csv.DictReader(open(raw)))
oldm = {(r["N"], r["class"], r["k"]): r for r in csv.DictReader(open(old))}
cols = ["N", "class", "k", "attempts", "restarts_new", "rate_new", "ub95_new",
        "restarts_old", "rate_old", "delta_pts", "p_all_restart_A1", "p_all_restart_A2",
        "p_all_restart_A2_ub95"]
res = []
for r in rows:
    if r["source"] != "sim": continue
    o = oldm.get((r["N"], r["class"], r["k"]))
    rate, ub = float(r["rate"]), float(r["ub95"])
    ro = float(o["rate"]) if o else float("nan")
    res.append(dict(N=r["N"], **{"class": r["class"]}, k=r["k"], attempts=r["attempts"],
                    restarts_new=r["restarts"], rate_new=r["rate"], ub95_new=r["ub95"],
                    restarts_old=o["restarts"] if o else "", rate_old=o["rate"] if o else "",
                    delta_pts="%.3f" % (100 * (rate - ro)),
                    p_all_restart_A1="%.6g" % rate, p_all_restart_A2="%.4g" % rate ** 2,
                    p_all_restart_A2_ub95="%.4g" % ub ** 2))
hdr = """# Fixed restart simulator, 10^6 attempts per (N, class, k); k is the smallest and largest k of each profile row.
# N: corpus size.
# class: k range of the profile row (kmin-kmax).
# k: simulated k.
# attempts: simulated attempts.
# restarts_new / rate_new: restarted attempts and rate with the final-capacity check on the skipped-level path.
# ub95_new: exact one-sided 95% upper bound of rate_new.
# restarts_old / rate_old: same for the F6 simulator without that check (results/F6/restart_sim.csv, independent run).
# delta_pts: (rate_new - rate_old) in percentage points.
# p_all_restart_A1: probability that the only attempt restarts (A = 1), equal to rate_new.
# p_all_restart_A2: probability that both attempts restart (A = 2), rate_new squared (attempts are independent).
# p_all_restart_A2_ub95: ub95_new squared.
"""
with open(out, "w", newline="") as f:
    f.write(hdr)
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(res)
rc = ["N", "k", "queries", "attempts", "restarts", "rate", "ci95_lo", "ci95_hi",
      "sim_rate_new", "sim_in_ci", "sim_rate_old", "old_in_ci"]
rr = []
simm = {(r["N"], r["k"]): r for r in res}
for r in rows:
    if not r["source"].startswith("real"): continue
    x, n = int(r["restarts"]), int(r["attempts"])
    lo, hi = cp(x, n)
    s = simm.get((r["N"], r["k"]))
    sn = float(s["rate_new"]) if s else None
    so = float(s["rate_old"]) if s and s["rate_old"] else None
    rr.append(dict(N=r["N"], k=r["k"], queries=r["source"].split("(")[1].split()[0],
                   attempts=n, restarts=x, rate="%.5f" % (x / n), ci95_lo="%.5f" % lo,
                   ci95_hi="%.5f" % hi,
                   sim_rate_new=s["rate_new"] if s else "",
                   sim_in_ci=str(lo <= sn <= hi) if s else "n/a",
                   sim_rate_old=s["rate_old"] if s else "",
                   old_in_ci=str(lo <= so <= hi) if so is not None else "n/a"))
with open(out_real, "w", newline="") as f:
    f.write("# Measured per-attempt restart rate of the real protocol (restart_real.csv) with an exact two-sided 95% binomial interval,\n"
            "# against the new and old simulated rate of the same (N, k). attempts = executed attempts, restarts = restarted attempts.\n")
    w = csv.DictWriter(f, fieldnames=rc); w.writeheader(); w.writerows(rr)
