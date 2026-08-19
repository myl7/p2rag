"""Reconstruction figure: cosine similarity of the idealized counting-oracle
attacker's least-squares reconstruction vs the number of query directions D,
averaged over 25 targets, on 3 datasets.

The curve data below is the published data of fig/leakage_recon.pdf,
recovered exactly from the vector paths of that PDF (the original
generating script was lost; gridline anchors give the affine map back to
data coordinates, accurate to ~1e-4). The only change is layout: the
figure height is 4/5 of the original (user request, 2026-08-19).

Output: leakage_recon.pdf/png in this directory; copy to paper/fig/.
"""

import os

import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

# Unified paper palette (same hues as the accuracy/performance figures).
RED = "#F54927"
CYAN = "#27D3F5"
PURPLE = "#B027F5"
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
})

M = 1024
D = np.array([8, 16, 32, 64, 128, 256, 512, 768, 1024, 1152])

CURVES = [
    # label, color, marker, reconstructed cosine per D
    ("scidocs ($N$ = 25.7K)", RED, "o",
     [0.0823, 0.1237, 0.1717, 0.2490, 0.3512, 0.4902,
      0.7005, 0.8647, 0.9701, 1.0000]),
    ("esci-l ($N$ = 131K)", CYAN, "s",
     [0.0828, 0.1145, 0.1672, 0.2481, 0.3554, 0.5008,
      0.7104, 0.8659, 0.9903, 1.0000]),
    ("lotte-sci ($N$ = 262K)", PURPLE, "^",
     [0.0665, 0.0949, 0.1537, 0.2301, 0.3342, 0.4922,
      0.7027, 0.8672, 0.9997, 1.0000]),
]


def main():
    # Original: 3.519 x 1.955 in; height compressed to 4/5.
    fig, ax = plt.subplots(figsize=(3.519, 1.955 * 0.8))

    ax.grid(True, color="0.85", linewidth=0.6)
    ax.set_axisbelow(True)

    ax.axvline(M, color="0.45", ls=(0, (4, 2.5)), lw=0.8)
    ax.text(M * 0.97, 0.06, "$D = m$", color="0.45", fontsize=7,
            ha="right", va="bottom")

    for label, color, marker, ys in CURVES:
        ax.plot(D, ys, color=color, lw=1.1, marker=marker, ms=3.0,
                mfc=color, mec="black", mew=0.3, label=label)

    ax.set_xscale("log", base=2)
    ax.set_xlim(2 ** 2.64, 2 ** 10.53)
    ax.set_xticks([2 ** e for e in range(3, 11)])
    ax.set_xticklabels([f"$2^{{{e}}}$" for e in range(3, 11)])
    ax.minorticks_off()
    ax.set_ylim(0, 1.03)
    ax.set_xlabel("Query directions $D$ (one fake prompt each)", labelpad=1.5)
    ax.set_ylabel("Reconstructed cosine", labelpad=2)
    ax.tick_params(length=2, pad=2)

    ax.legend(loc="upper left", frameon=True, fancybox=True,
              edgecolor="0.8", borderpad=0.4, labelspacing=0.3,
              handlelength=1.6)

    plt.tight_layout(pad=0.15)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(HERE, f"leakage_recon.{ext}"), dpi=300)
    print("saved leakage_recon.pdf/png")


if __name__ == "__main__":
    main()
