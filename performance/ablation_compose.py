"""Ablation composition: attribute P2RAG's speedup to its components.

Inputs:
- ../datasets/results/*/ablation_rounds.csv  piece,query,k,xi,s,rounds,c
  (rounds = rounds until first acceptance k <= c <= k+xi, uncapped, cap 64;
  the s column in the CSV uses the pre-floor formula and is ignored here)
- p2rag_phases_36t.csv  n,repeat,dotprod_ms,round_ms,gen_ms,verify_ms,total_ms
- ../../prag/results/prag_36t.csv  n,k,time_s_batch36 (per-query = /36)

Cost model, consistent with the main perf figure: the protocol runs a fixed
S(xi) = max(ceil(log2(N/(k+xi))), S_FLOOR) iterations per query session, so
one session costs T = dotprod + (S+1)*round + verify. A query whose bisection
needs r rounds uses ceil(r/S) sessions (the user resumes the interval in the
next query when not accepted). Expected time = mean over queries of
ceil(r/S) * T.

Outputs: LaTeX ablation table rows + a two-row figure: (a) rounds CDF on
trec-covid for k = 16 and 1024, (b) per-query server-time composition
(similarity calculation / bisection iterations / verification) on the 6
datasets at the default k = 16, xi = k.
"""

import math
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
# IMPL = os.path.normpath(os.path.join(HERE, "..", ".."))
IMPL = os.path.normpath(os.path.join(HERE, "..", "third_party"))
S_FLOOR = 10

PIECE_N = {
    "scidocs": 25657,
    "fiqa": 57638,
    "esci-65536": 65536,
    "esci-131072": 131072,
    "trec-covid": 171332,
    "lotte-science-262144": 262144,
}
PIECE_LABEL = {
    "scidocs": "scidocs",
    "fiqa": "fiqa",
    "esci-65536": "esci-s",
    "esci-131072": "esci-l",
    "trec-covid": "trec-covid",
    "lotte-science-262144": "lotte-sci",
}

# Unified paper palette. xi curves run hot -> cold as the slack loosens.
XI_COLORS = ["#F54927", "#F5A427", "#469F19", "#19899F", "#B027F5"]
# PHASE_COLORS = {"dot": "#27D3F5", "iter": "#B027F5", "ver": "#F54927"}
# Lighter purple for the wide iteration bar so the in-bar labels stay readable.
PHASE_COLORS = {"dot": "#27D3F5", "iter": "#D293F7", "ver": "#F54927"}
INK = "#3A3A3A"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman",
                   "Liberation Serif", "DejaVu Serif"],
    "font.size": 8,
    "axes.labelsize": 8,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.grid": True,
    "grid.linewidth": 0.3,
    "grid.alpha": 0.5,
})


def load_rounds():
    frames = []
    res_root = os.path.join(HERE, "..", "datasets", "results")
    for sub in sorted(os.listdir(res_root)):
        p = os.path.join(res_root, sub, "ablation_rounds.csv")
        if os.path.exists(p):
            frames.append(pd.read_csv(p))
    return pd.concat(frames, ignore_index=True)


def load_phases():
    df = pd.read_csv(os.path.join(HERE, "p2rag_phases_36t.csv"))
    return df.groupby("n")[["dotprod_ms", "round_ms", "verify_ms"]].mean()


def s_of(n: int, k: int, xi: int) -> int:
    return max(math.ceil(math.log2(n / (k + xi))), S_FLOOR)


def session_ms(ph, s: int) -> float:
    return ph["dotprod_ms"] + (s + 1) * ph["round_ms"] + ph["verify_ms"]


def xi_label(xi: int, k: int) -> str:
    if xi == 0:
        return "$\\xi{=}0$"
    if xi == k:
        return "$\\xi{=}k$"
    if xi == 2 * k:
        return "$\\xi{=}2k$"
    if 4 * xi == k:
        return "$\\xi{=}k/4$"
    if 2 * xi == k:
        return "$\\xi{=}k/2$"
    return f"$\\xi{{=}}{xi}$"


def main():
    rounds = load_rounds()
    phases = load_phases()
    prag = pd.read_csv(os.path.join(IMPL, "prag", "results", "prag_36t.csv"))
    prag["time_ms"] = prag["time_s_batch36"] / 36.0 * 1000.0

    piece = "trec-covid"
    n = PIECE_N[piece]
    ph = phases.loc[n]
    sub = rounds[rounds["piece"] == piece]
    print(f"% Ablation on {piece} (N={n}); per-query times in ms")
    print(r"% k & xi & S & accept-1-query % & mean rounds & E[sessions] & E[time] & vs xi=0")
    for k in sorted(sub["k"].unique()):
        sk = sub[sub["k"] == k]
        prag_t = prag[(prag["n"] == n) & (prag["k"] == k)]["time_ms"]
        base_cost = None
        lines = []
        for xi in sorted(sk["xi"].unique()):
            g = sk[sk["xi"] == xi]
            s = s_of(n, k, xi)
            r = g["rounds"].to_numpy()
            sessions = np.ceil(r / s)
            acc1 = (r <= s).mean() * 100
            cost = sessions.mean() * session_ms(ph, s)
            if base_cost is None:
                base_cost = cost
            lines.append(
                f"{k} & {xi} & {s} & {acc1:.0f}\\% & {r.mean():.1f} & "
                f"{sessions.mean():.2f} & {cost:.0f} & "
                f"{base_cost / cost:.2f}$\\times$"
            )
        if len(prag_t):
            print(f"% PRAG at k={k}: {prag_t.mean():.0f} ms "
                  f"(vs xi=0: {prag_t.mean() / base_cost:.1f}x)")
        print("\n".join(lines) + "\n")

    # PRAG attribution on every piece with PRAG data
    print("% PRAG / p2rag(xi=0) / p2rag(xi=k) per-query ms:")
    for pc, n_ in PIECE_N.items():
        sub_ = rounds[rounds["piece"] == pc]
        if sub_.empty or n_ not in phases.index:
            continue
        ph_ = phases.loc[n_]
        for k in sorted(sub_["k"].unique()):
            pt = prag[(prag["n"] == n_) & (prag["k"] == k)]["time_ms"]
            if not len(pt):
                continue
            row = {}
            for xi in (0, k):
                g = sub_[(sub_["k"] == k) & (sub_["xi"] == xi)]
                if g.empty:
                    continue
                s = s_of(n_, k, xi)
                sess = np.ceil(g["rounds"].to_numpy() / s)
                row[xi] = sess.mean() * session_ms(ph_, s)
            if 0 in row and k in row:
                print(f"%   {pc} k={k}: PRAG {pt.mean():.0f} | xi=0 {row[0]:.0f} "
                      f"({pt.mean()/row[0]:.0f}x) | xi=k {row[k]:.0f} "
                      f"({row[0]/row[k]:.2f}x more)")

    # Phase share at default xi=k, k=16
    print("% Phase shares (xi=k, k=16):")
    shares = []
    for pc, n_ in PIECE_N.items():
        if n_ not in phases.index:
            continue
        p = phases.loc[n_]
        s = s_of(n_, 16, 16)
        tot = session_ms(p, s)
        shares.append((PIECE_LABEL[pc],
                       p["dotprod_ms"] / tot * 100,
                       (s + 1) * p["round_ms"] / tot * 100,
                       p["verify_ms"] / tot * 100,
                       tot))
        print(f"%   {pc}: dotprod {shares[-1][1]:.0f}%, "
              f"iterations {shares[-1][2]:.0f}%, "
              f"verify {shares[-1][3]:.0f}%  (total {tot:.0f} ms)")

    # Figure: (a) rounds CDF pair, (b) phase-composition stacked bars
    fig = plt.figure(figsize=(3.4, 3.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05],
                          hspace=0.62, wspace=0.08,
                          left=0.135, right=0.985, top=0.93, bottom=0.10)

    ax16 = fig.add_subplot(gs[0, 0])
    ax1k = fig.add_subplot(gs[0, 1], sharey=ax16)
    for ax, k in zip((ax16, ax1k), [16, 1024]):
        sk = sub[sub["k"] == k]
        for xi, color in zip(sorted(sk["xi"].unique()), XI_COLORS):
            g = sk[sk["xi"] == xi]
            r = g["rounds"].to_numpy()
            xs = np.arange(1, 25)
            cdf = [(r <= x).mean() for x in xs]
            ax.plot(xs, cdf, color=color, lw=1.0, label=xi_label(xi, k))
            ax.axvline(s_of(n, k, xi), color=color, lw=0.5, ls=":", alpha=0.8)
        ax.set_xlim(1, 24)
        ax.set_ylim(-0.04, 1.04)
        ax.set_xlabel("Iterations", labelpad=0.5)
        ax.set_title(f"$k{{=}}{k}$", fontsize=8, pad=2)
    ax16.set_ylabel("Accepted CDF", labelpad=1)
    plt.setp(ax1k.get_yticklabels(), visible=False)
    ax1k.tick_params(axis="y", length=0)
    ax1k.legend(frameon=False, borderpad=0.1, labelspacing=0.12,
                handlelength=1.1, loc="lower right", fontsize=5.5)

    axc = fig.add_subplot(gs[1, :])
    labels = [s[0] for s in shares]
    dot = np.array([s[1] for s in shares])
    itr = np.array([s[2] for s in shares])
    ver = np.array([s[3] for s in shares])
    tot = np.array([s[4] for s in shares])
    y = np.arange(len(labels))[::-1]
    axc.barh(y, dot, color=PHASE_COLORS["dot"], edgecolor="white", lw=0.5,
             height=0.62, label="similarity calc.")
    axc.barh(y, itr, left=dot, color=PHASE_COLORS["iter"], edgecolor="white",
             lw=0.5, height=0.62, label="bisection iter.")
    axc.barh(y, ver, left=dot + itr, color=PHASE_COLORS["ver"],
             edgecolor="white", lw=0.5, height=0.62, label="verification")
    for yi, it, dt, tt in zip(y, itr, dot, tot):
        axc.text(dt + it / 2, yi, f"{it:.0f}%",
                 ha="center", va="center", color=INK, fontsize=6)
        axc.text(101, yi, f"{tt/1000:.2f}s" if tt >= 1000 else f"{tt:.0f}ms",
                 ha="left", va="center", color=INK, fontsize=6)
    axc.set_yticks(y)
    axc.set_yticklabels(labels, fontsize=6.5)
    axc.set_xlim(0, 118)
    axc.set_xticks([0, 25, 50, 75, 100])
    axc.set_xlabel("Share of per-query server time (%)", labelpad=1)
    axc.grid(False)
    axc.tick_params(length=1.5, pad=1.5)
    for sp in ("top", "right"):
        axc.spines[sp].set_visible(False)
    axc.legend(frameon=False, ncol=3, fontsize=5.8, loc="upper center",
               bbox_to_anchor=(0.44, 1.28), columnspacing=0.9,
               handlelength=1.0, handletextpad=0.4)

    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(HERE, f"ablation_rounds.{ext}"), dpi=300)
    print("saved ablation_rounds.pdf/png")


if __name__ == "__main__":
    main()
