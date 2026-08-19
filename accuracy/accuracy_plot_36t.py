"""Accuracy figure: judged precision of the extra documents vs the float
top-k reference, per dataset, vs k.

Reads all datasets/results/*/accuracy.csv. The containment result (the
k' = k + xi retrieval always contains the float top-k; containment = 1.0
for all 6,500 accepted query points) is stated in text, not plotted.

Design: 2x3 small multiples, one hue per dataset from the unified paper
palette. Panel background = 75%-white tint of the dataset hue, extras
curve = deep variant of the same hue (solid, with 95% Wilson band of the
pooled proportion), float top-k reference = ink dashed.
"""

import glob
import math
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.normpath(os.path.join(HERE, "..", "datasets", "results"))

# Unified paper palette: 4 brand hues + 2 in-family hues (amber, magenta).
# bg = 25% hue + 75% white; deep = 65% hue (thin strokes on tinted bg).
PAL = {
    "red":     dict(main="#F54927", bg="#FCD2C9", deep="#9F2F19"),
    "amber":   dict(main="#F5A427", bg="#FCE8C9", deep="#9F6B19"),
    "green":   dict(main="#6CF527", bg="#DAFCC9", deep="#469F19"),
    "cyan":    dict(main="#27D3F5", bg="#C9F4FC", deep="#19899F"),
    "purple":  dict(main="#B027F5", bg="#EBC9FC", deep="#72199F"),
    "magenta": dict(main="#F527A0", bg="#FCC9E7", deep="#9F1968"),
}
INK = "#3A3A3A"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman",
                   "Liberation Serif", "DejaVu Serif"],
    "font.size": 8,
    "axes.labelsize": 8,
    "legend.fontsize": 6.5,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
})

PANELS = [
    ("scidocs", "scidocs", "red"),
    ("fiqa", "fiqa", "amber"),
    ("esci-65536", "esci-s", "green"),
    ("esci-131072", "esci-l", "cyan"),
    ("trec-covid", "trec-covid", "purple"),
    ("lotte-science-262144", "lotte-sci", "magenta"),
]


def wilson(x, n, z=1.96):
    if n <= 0:
        return np.nan, np.nan
    p = x / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def pooled_prec(sub):
    ks = sorted(sub["k"].unique())
    ep, tp, lo, hi = [], [], [], []
    for k in ks:
        g = sub[sub["k"] == k]
        ej, ejr = g["extra_judged"].sum(), g["extra_judged_rel"].sum()
        tj, tjr = g["topk_judged"].sum(), g["topk_judged_rel"].sum()
        ep.append(ejr / ej if ej > 0 else np.nan)
        tp.append(tjr / tj if tj > 0 else np.nan)
        l, h = wilson(ejr, ej)
        lo.append(l)
        hi.append(h)
    return (np.array(ks), np.array(ep), np.array(tp),
            np.array(lo), np.array(hi))


def main():
    fs = sorted(glob.glob(os.path.join(RES, "*", "accuracy.csv")))
    df = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    ok = df[df["accepted"] == 1]

    fig, axes = plt.subplots(2, 3, figsize=(3.4, 2.3), sharex=True, sharey=True)
    for ax, (piece, label, hue) in zip(axes.flat, PANELS):
        pal = PAL[hue]
        sub = ok[ok["piece"] == piece]
        ks, ep, tp, lo, hi = pooled_prec(sub)

        # ax.set_facecolor(pal["bg"])
        # ax.grid(True, color="white", linewidth=0.6)
        # White panel background; only the Wilson band carries the hue.
        ax.grid(True, color="0.88", linewidth=0.5)
        ax.set_axisbelow(True)
        for sp in ax.spines.values():
            sp.set_color(pal["deep"])
            sp.set_linewidth(0.5)

        ax.plot(ks, tp, ls="--", color=INK, lw=0.8, label="float top-$k$")
        m = ~np.isnan(lo)
        ax.fill_between(ks[m], lo[m], hi[m], color=pal["main"], alpha=0.18,
                        lw=0)
        ax.plot(ks, ep, ls="-", color=pal["deep"], lw=1.0, marker="o",
                ms=2.2, mfc=pal["main"], mec=pal["deep"], mew=0.5,
                label="extra docs")

        ax.set_xscale("log", base=2)
        ax.set_xticks([4, 64, 1024, 16384])
        ax.set_xticklabels(["$2^2$", "$2^6$", "$2^{10}$", "$2^{14}$"])
        ax.minorticks_off()
        ax.set_ylim(-0.04, 1.04)
        ax.set_title(label, fontsize=7.5, pad=1.5, color=pal["deep"])
        ax.tick_params(length=1.5, pad=1.5, color=pal["deep"])
    for ax in axes[1]:
        ax.set_xlabel("$k$", labelpad=0)
    for ax in axes[:, 0]:
        ax.set_ylabel("Judged prec.", labelpad=1)

    handles = [
        plt.Line2D([], [], color=INK, ls="-", lw=1.0, marker="o", ms=2.2,
                   mfc="white", mec=INK, mew=0.5, label="extra documents"),
        plt.Line2D([], [], color=INK, ls="--", lw=0.8, label="float top-$k$"),
    ]
    axes[0, 1].legend(handles=handles, frameon=False, borderpad=0.1,
                      labelspacing=0.15, handlelength=1.3,
                      loc="lower left", fontsize=5.5)

    plt.tight_layout(pad=0.2, h_pad=0.5, w_pad=0.4)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(HERE, f"accuracy_36t.{ext}"), dpi=300)
    print("saved accuracy_36t.pdf/png\n")

    # Summary numbers for the text
    print("containment min:", ok["containment"].min(),
          "| accepted:", int(df["accepted"].sum()), "/", len(df))
    for piece, label, _ in PANELS:
        sub = ok[ok["piece"] == piece]
        small = sub[sub["k"] <= 1024]
        ej, ejr = small["extra_judged"].sum(), small["extra_judged_rel"].sum()
        tj, tjr = small["topk_judged"].sum(), small["topk_judged_rel"].sum()
        big = sub[sub["k"] > 1024]
        bej, bejr = big["extra_judged"].sum(), big["extra_judged_rel"].sum()
        btj, btjr = big["topk_judged"].sum(), big["topk_judged_rel"].sum()
        print(f"{label}: k<=1024 extras {ejr}/{ej} ({ejr/max(ej,1):.3f}) "
              f"topk {tjr}/{tj} ({tjr/max(tj,1):.3f}) | k>1024 extras "
              f"{bejr}/{bej} ({bejr/max(bej,1):.3f}) "
              f"topk {btjr}/{btj} ({btjr/max(btj,1):.3f})")


if __name__ == "__main__":
    main()
