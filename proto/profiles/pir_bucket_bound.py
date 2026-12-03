#!/usr/bin/env python3
"""Bucket counts B of the batch PIR for the large-k classes.

The placement of k indices into B buckets (each index has a uniform
3-subset of candidate buckets) fails only if some t indices have all their
candidates inside t - 1 buckets (Hall). The union bound of Lemma 7 is

  delta(k, B) = sum_{t=4..k} C(k,t) C(B,t-1) (C(t-1,3)/C(B,3))^t.

.agents/proofs/cuckoo_bound.py evaluates it in exact rational arithmetic,
which is too slow for k beyond a few thousand. This script evaluates the
same sum in the log domain (lgamma, log-sum-exp), checks it against the
exact values of the deployed classes, and finds per class the smallest B
with log2 delta(kmax, B) <= TARGET. delta grows with k, so the B of kmax
covers the whole class. The float error of the log-domain sum is far below
the margin MARGIN (bits) that is added to the target.

Output: the rows to append to pir_buckets.json (printed as JSON) and a
CSV with the bound per class (--csv).
"""
import argparse
import json
import math

TARGET = -41.0   # log2 failure bound required per class
MARGIN = 0.01    # bits of slack for the float evaluation


def lcomb(n, r):
  return math.lgamma(n + 1) - math.lgamma(r + 1) - math.lgamma(n - r + 1)


def log2_delta(k, B):
  if k < 4: return -math.inf
  lb3 = lcomb(B, 3)
  best, acc = -math.inf, []
  for t in range(4, k + 1):
    if t - 1 > B: break  # C(B, t-1) = 0
    v = lcomb(k, t) + lcomb(B, t - 1) + t * (lcomb(t - 1, 3) - lb3)
    acc.append(v)
    best = max(best, v)
  s = sum(math.exp(v - best) for v in acc)
  return (best + math.log(s)) / math.log(2)


def min_buckets(k, target=TARGET - MARGIN):
  lo, hi = k, 4 * k + 64  # delta(k, k) is huge; 4k is far below target
  while log2_delta(k, hi) > target: hi *= 2
  while lo < hi:
    mid = (lo + hi) // 2
    if log2_delta(k, mid) <= target: hi = mid
    else: lo = mid + 1
  return lo


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--kmax", default="2048,4096,8192,16384,32768,65536,131072,262144")
  ap.add_argument("--csv", default="")
  args = ap.parse_args()
  # The deployed classes, against the exact values of cuckoo_bound.py.
  for k, B, exact in [(16, 112, -42.1), (256, 432, -42.5), (1024, 1632, -46.8)]:
    print(f"check k={k} B={B}: log2 delta = {log2_delta(k, B):.3f} (exact {exact})")
  rows, out, lo = [], [], 1025
  for kmax in [int(x) for x in args.kmax.split(",")]:
    B = min_buckets(kmax)
    d = log2_delta(kmax, B)
    dm1 = log2_delta(kmax, B - 1)
    rows.append({"kmin": lo, "kmax": kmax, "buckets": B})
    out.append((lo, kmax, B, d, dm1, B / kmax))
    print(f"class {lo}-{kmax}: B = {B} (B/k = {B / kmax:.3f}), log2 delta = {d:.3f}, at B-1: {dm1:.3f}")
    lo = kmax + 1
  print(json.dumps(rows))
  if args.csv:
    with open(args.csv, "w") as f:
      f.write("# PIR bucket count per large-k class (proto/profiles/pir_bucket_bound.py).\n"
              "# kmin, kmax: the k class. buckets: smallest B with log2 delta(kmax, B) <= -41.01.\n"
              "# log2_delta: log2 of the Lemma 7 union bound at (kmax, B). log2_delta_Bm1: same at B - 1.\n"
              "# B_over_kmax: buckets / kmax.\n")
      f.write("kmin,kmax,buckets,log2_delta,log2_delta_Bm1,B_over_kmax\n")
      for r in out: f.write("%d,%d,%d,%.3f,%.3f,%.4f\n" % r)


if __name__ == "__main__":
  main()
