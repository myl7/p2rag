#!/usr/bin/env python3
"""Rank-only simulator for the shuffle-then-compare top-k selection.

After the secret shuffle every value the selection opens depends only on a
uniformly random order. So cost and restart behaviour can be simulated on
ranks alone: rank 1 is the highest score, and the ranks of any set of
positions form a uniformly random subset.

A design is a list of selection levels. Level types:
  P1  one pivot below the k-th element (one-sided),
  P2  two pivots bracketing the k-th element,
  F   full-sample partition: every candidate is compared with all m sample
      slots, one opening gives the whole bucket partition.
The last set gets all pairs.

One fixed profile (levels and caps) per k class: the dealer provisions
before it sees k, so caps are the q-quantile of each level's set size at
the largest k of the class, from many trials. A top or bottom bracket
bucket is a valid candidate set.
"""
import bisect
import math
import multiprocessing as mp
import random
import sys

KEY_B = 1223  # bytes per provisioned key incl. masks; at 2^18 = 4500 MB
ELEM_B = 64     # per-element shuffle and mask material, estimate

EPS = 3e-3   # one-sided pivot failure target per level
Z = 3.0      # bracket half-width in standard deviations
Q = 0.995    # capacity quantile


def binom_tail(n, p, t):
  """P(Bin(n, p) >= t)."""
  if t <= 0: return 1.0
  if n <= 0 or p <= 0: return 0.0
  q = 1.0 - p
  term, s = q ** n, 0.0
  for i in range(min(t, n + 1)):
    s += term
    term *= (n - i) / (i + 1) * p / q
  return max(0.0, 1.0 - s)


def sample_ranks(n, m):
  return sorted(random.sample(range(1, n + 1), m))


LOG_UNDERFLOW = -700.0  # below this, q ** n underflows the double range


def onesided_t(kk, m, n):
  """Smallest t >= 1 with binom_tail(kk - 1, m / n, t) <= EPS, capped at m.

  One pass over the partial sums of binom_tail: the sum for t is the sum
  for t - 1 plus one more term of the same recurrence, so the result is
  bit-identical to calling binom_tail for every t. When q ** (kk - 1)
  would underflow (expected sample count above about 700, only at large
  k), the terms run in the log domain instead; the plain path is unchanged.
  """
  nn, p, t = kk - 1, m / n, 1
  if nn <= 0: return 1
  q = 1.0 - p
  logp = nn * math.log(q) < LOG_UNDERFLOW
  if logp: lt = nn * math.log(q)
  else: term = q ** nn
  s, i = 0.0, 0
  while True:
    while i < min(t, nn + 1):
      if logp:
        s += math.exp(lt)
        lt += math.log((nn - i) / (i + 1) * p / q) if nn - i > 0 else -math.inf
      else:
        s += term
        term *= (nn - i) / (i + 1) * p / q
      i += 1
    if not (max(0.0, 1.0 - s) > EPS and t < m): return t
    t += 1


def attempt(N, k, levels, caps, trace=None):
  n, kk, used = N, k, 0
  for lvl, (typ, m) in enumerate(levels):
    if kk >= n: return True, used, ""
    if n <= m:
      # The code skips the level and goes to the final stage, which still
      # needs the set to fit the final capacity F = caps[2].
      if n > caps[-1]: return False, used, "capF"
      return True, used + n * (n - 1) // 2, ""
    S = sample_ranks(n, m)
    used += m * (m - 1) // 2
    if typ == "F":
      used += (n - m) * m
      i = bisect.bisect_left(S, kk)
      if i < m and S[i] == kk: return True, used, ""
      up = S[i - 1] if i > 0 else 0
      lo = S[i] if i < m else n + 1
      n_next, kk = lo - up - 1, kk - up
    elif typ == "P1":
      P = S[onesided_t(kk, m, n) - 1]
      used += n - m
      if P == kk: return True, used, ""
      if P < kk: return False, used, "pivot"
      n_next = P - 1
    else:
      lam = kk * m / n
      d = Z * math.sqrt(max(lam * (1.0 - kk / n), 1.0))
      th = max(1, math.floor(lam - d))
      tl = min(m, max(th + 1, math.ceil(lam + d)))
      PH, PL = S[th - 1], S[tl - 1]
      used += 2 * (n - m)
      if kk in (PH, PL): return True, used, ""
      if kk < PH: n_next = PH - 1
      elif kk > PL: n_next, kk = n - PL, kk - PL
      else: n_next, kk = PL - PH - 1, kk - PH
    if trace is not None: trace[lvl].append(n_next)
    if n_next > caps[lvl]: return False, used, "cap%d" % (lvl + 2)
    n = n_next
  if kk >= n: return True, used, ""
  return True, used + n * (n - 1) // 2, ""


def per_elem(typ, m):
  return {"P1": 1, "P2": 2, "F": m}[typ]


def prov_keys(N, levels, caps):
  keys, n_in = 0, N
  for lvl, (typ, m) in enumerate(levels):
    keys += m * (m - 1) // 2 + (n_in - m) * per_elem(typ, m)
    n_in = caps[lvl]
  return keys + n_in * (n_in - 1) // 2


def rounds(levels):
  r = 3  # dot, shuffle A, shuffle B carrying the masked opening of z
  for lvl, (typ, _) in enumerate(levels):
    if typ == "F": r += 1 if lvl == 0 else 2
    else: r += 3 if lvl == 0 else 4
  return r + 2  # final: compact, open ranks


def calib_caps(N, kmax, levels, trials):
  caps = [N] * len(levels)
  for lvl in range(len(levels)):
    trace = [[] for _ in levels]
    for _ in range(trials): attempt(N, kmax, levels, caps, trace)
    xs = sorted(trace[lvl])
    if xs: caps[lvl] = xs[min(len(xs) - 1, int(Q * len(xs)))]
  return caps


def restart_rate(N, k, levels, caps, trials):
  fails = 0
  for _ in range(trials): fails += not attempt(N, k, levels, caps)[0]
  return fails / trials


def gb(keys, N):
  return (keys * KEY_B + N * ELEM_B) / 1e9


def eval_cfg(job):
  N, kcls, levels, seed, ctrials, etrials = job
  random.seed(seed)
  caps = calib_caps(N, kcls[1], levels, ctrials)
  pk = prov_keys(N, levels, caps)
  rr = max(restart_rate(N, k, levels, caps, etrials) for k in kcls)
  return (N, kcls, levels, caps, pk, rr, rounds(levels))


def level_grid(N):
  out = []
  for m1 in (256, 512):
    for m2 in (16, 32, 64, 128):
      out.append([("P1", m1), ("F", m2)])
      for m3 in (16, 32, 64):
        out.append([("P1", m1), ("F", m2), ("F", m3)])
      for t2 in ("P1", "P2"):
        for m3 in (16, 32, 64):
          out.append([("P1", m1), (t2, max(m2, 64)), ("F", m3)])
        for t3 in ("P1", "P2"):
          out.append([("P1", m1), (t2, max(m2, 64)), (t3, 64)])
  uniq = []
  for lv in out:
    if lv not in uniq: uniq.append(lv)
  return uniq


def main():
  ctrials = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
  etrials = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
  Ns = [2 ** 18, 2 ** 20, 2 ** 22, 5233329]
  kclasses = [(1, 16), (17, 100), (101, 1024)]
  jobs = []
  seed = 7
  for N in Ns:
    for kc in kclasses:
      for lv in level_grid(N):
        seed += 1
        jobs.append((N, kc, lv, seed, ctrials, etrials))
  with mp.Pool(max(1, mp.cpu_count() - 2)) as pool:
    res = pool.map(eval_cfg, jobs, chunksize=1)
  print("N,kclass,levels,caps,prov_GB,keys_per_doc,restart,rounds")
  for N in Ns:
    for kc in kclasses:
      rows = [r for r in res if r[0] == N and r[1] == kc and r[5] <= 0.05]
      if not rows: continue
      r = min(rows, key=lambda r: r[4])
      print("%d,%d-%d,%s,%s,%.2f,%.2f,%.3f,%d" %
            (N, kc[0], kc[1], " ".join("%s:%d" % x for x in r[2]),
             "/".join(map(str, r[3])), gb(r[4], N), r[4] / N, r[5], r[6]))


if __name__ == "__main__":
  main()
