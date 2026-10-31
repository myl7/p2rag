#!/usr/bin/env python3
"""Analytic cost of the Agarwal et al. (CCS 2024) selection with our key size.

Theorem 5.1 of the CCS paper (2+1 parties, shuffle then compare-aggregate):
  online bits (both parties)  = 2 v_A (l' + ceil(log n)) + 2 n (l' + 2 p)
  offline bits (dealer -> both) = 6 n (l' + p) + 4 n ceil(log n)
                                + 2 l' (v_A - n) + 2 e_A (KeySize + ceil(log n))
Selection complexity from the abstract of the CCS paper:
  maximum: 2 n l PRG calls, 4 n l + 2 n log n bits -> e_A = n,     v_A = n
  median:  15.6 n l PRG calls, 6 n l + 4 n log n   -> e_A = 7.8 n, v_A = 2 n
Both over 9 online rounds (plus 1 to open p - a for our dot product).

Our instantiation: elements are composite keys (34-bit score, b-bit index,
b = log2 N), so l = 34 + b and l' = l + 1; KeySize is our compact DCF key
(measured with p2rag_dcf_bench: 1067 B at 52 bits, 1107 B at 54 bits) plus
the 4-byte mask share our key entries carry; the payload p is the document
index plus the 128-bit document key. One DCF key per comparison.

Writes results/ablation/agarwal_estimate.csv.
"""
import csv
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "../../results/ablation/agarwal_estimate.csv")
SCORE_BITS = 34
KEY_ENTRY_B = {18: 1071, 20: 1111}  # compact key + 4-byte share, per width
OLD_KEY_B = 672  # pre-revision estimate: l' = 35, (l'(128+2+log n)+128) bits
ALGS = {"max": (1.0, 1.0), "median": (7.8, 2.0)}
ROUNDS = 9 + 1


def cost(N, alg):
  b = int(math.log2(N))
  lp = SCORE_BITS + b + 1
  p = b + 128
  e_per, v_per = ALGS[alg]
  e_a, v_a = e_per * N, v_per * N
  key_bits = 8 * KEY_ENTRY_B[b]
  on = 2 * v_a * (lp + b) + 2 * N * (lp + 2 * p)
  off = (6 * N * (lp + p) + 4 * N * b + 2 * lp * (v_a - N) +
         2 * e_a * (key_bits + b))
  off_old = off - 2 * e_a * (key_bits - 8 * OLD_KEY_B)
  return dict(N=N, alg=alg, comp_bits=lp - 1, key_entry_bytes=KEY_ENTRY_B[b],
              keys_per_doc=e_per, dealer_gib_per_server=off / 2 / 8 / 2 ** 30,
              dealer_gib_per_server_old_key=off_old / 2 / 8 / 2 ** 30,
              online_mib_per_party=on / 2 / 8 / 2 ** 20, rounds=ROUNDS)


HEADER = [
    "# Analytic Agarwal et al. CCS 2024 selection cost (Theorem 5.1), one DCF key per comparison.",
    "# N: corpus size.",
    "# alg: max (their maximum protocol, the k = 1 case) or median (their hardest rank, a bound for every k).",
    "# comp_bits: composite-key width l (34-bit score plus log2 N index bits); the DCF domain is l + 1 bits.",
    "# key_entry_bytes: our compact DCF key plus its 4-byte mask share, measured with p2rag_dcf_bench.",
    "# keys_per_doc: comparisons e_A / N, one dealer key each.",
    "# dealer_gib_per_server: offline dealer material per server per selection (GiB).",
    "# dealer_gib_per_server_old_key: the same with the 672-byte key of the pre-revision estimate.",
    "# online_mib_per_party: online inter-server bytes sent per party (MiB), including the payload shuffle.",
    "# rounds: 9 online rounds of their protocol plus 1 for the dot-product opening.",
]


def main():
  os.makedirs(os.path.dirname(OUT), exist_ok=True)
  rows = [cost(N, a) for N in (2 ** 18, 2 ** 20) for a in ("max", "median")]
  with open(OUT, "w", newline="") as f:
    f.write("\n".join(HEADER) + "\n")
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    for r in rows:
      w.writerow({k: (round(v, 3) if isinstance(v, float) else v)
                  for k, v in r.items()})
  for r in rows: print(r)


if __name__ == "__main__":
  main()
