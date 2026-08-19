"""Performance figure: server time vs k on 6 real datasets, 5 systems.

Inputs (this directory unless noted):
- p2rag_36t.csv                dataset,n,k,s,time_ms
- p2rag_phases_36t.csv         n,repeat,dotprod_ms,round_ms,gen_ms,verify_ms,total_ms
  (7 repeats per n; per-repeat composition T_r = dot_r + (S+1)*round_r + ver_r
  gives the std shown as P2RAG's error bars)
- ../../prag/results/prag_36t.csv          n,k,time_s_batch36 (per-query = /36)
- ../../securerag-costmodel/results/securerag_36t.csv   dataset,n,k,time_ms
- ../../remoterag-costmodel/results/remoterag_36t.csv   dataset,n,k,time_ms
- ../../pir-rag/results/pirrag_36t.csv                  dataset,n,k,time_ms

Layout: 2x3 panels ordered by N. Each panel has a broken x axis: the main
region covers k = 4..256 (all systems), the broken region covers
k in {1024, 4096, 16384} (P2RAG only, where 2k <= N) and is tinted with
P2RAG's background color to mark the ours-only region.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
# IMPL = os.path.normpath(os.path.join(HERE, "..", ".."))
IMPL = os.path.normpath(os.path.join(HERE, "..", "third_party"))

# Unified paper palette (brand hues + in-family magenta; deep = 65% hue).
RED = "#F54927"
RED_BG50 = "#FDE8E4"   # red tint further mixed toward white for the region
PURPLE = "#B027F5"
GREEN_DEEP = "#469F19"
GREEN = "#6CF527"
CYAN_DEEP = "#19899F"
CYAN = "#27D3F5"
MAGENTA = "#F527A0"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman",
                   "Liberation Serif", "DejaVu Serif"],
    "font.size": 8,
    "axes.labelsize": 8,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.grid": True,
    "grid.linewidth": 0.3,
    "grid.alpha": 0.5,
})

DATASETS = [
    ("scidocs", 25657),
    ("fiqa", 57638),
    ("esci-65536", 65536),
    ("esci-131072", 131072),
    ("trec-covid", 171332),
    ("lotte-science-262144", 262144),
]
PANEL_TITLES = {
    "scidocs": "scidocs ($N{=}25{,}657$)",
    "fiqa": "fiqa ($N{=}57{,}638$)",
    "esci-65536": "esci-s ($N{=}65{,}536$)",
    "esci-131072": "esci-l ($N{=}131{,}072$)",
    "trec-covid": "trec-covid ($N{=}171{,}332$)",
    "lotte-science-262144": "lotte-sci ($N{=}262{,}144$)",
}
MAIN_KS = [4, 8, 16, 32, 64, 128, 256]
BIG_KS = [1024, 4096, 16384]

SYSTEMS = [
    # name, line color, marker face, marker, linestyle
    ("P$^2$RAG", RED, RED, "o", "-"),
    ("PRAG", PURPLE, PURPLE, "s", "--"),
    ("PIR-RAG", GREEN_DEEP, GREEN, "^", "--"),
    ("SecureRAG", CYAN_DEEP, CYAN, "v", "--"),
    ("RemoteRAG", MAGENTA, MAGENTA, "D", "--"),
]


def load_all():
    p2 = pd.read_csv(os.path.join(HERE, "p2rag_36t.csv"))
    ph = pd.read_csv(os.path.join(HERE, "p2rag_phases_36t.csv"))
    prag = pd.read_csv(os.path.join(IMPL, "prag", "results", "prag_36t.csv"))
    prag["time_ms"] = prag["time_s_batch36"] / 36.0 * 1000.0
    sec = pd.read_csv(os.path.join(IMPL, "securerag-costmodel", "results", "securerag_36t.csv"))
    rem = pd.read_csv(os.path.join(IMPL, "remoterag-costmodel", "results", "remoterag_36t.csv"))
    pir = pd.read_csv(os.path.join(IMPL, "pir-rag", "results", "pirrag_36t.csv"))
    return p2, ph, prag, sec, rem, pir


def series(df, n, by_dataset=False, dataset=None):
    if by_dataset:
        sub = df[df["dataset"] == dataset]
    else:
        sub = df[df["n"] == n]
    sub = sub.groupby("k", as_index=False)["time_ms"].mean().sort_values("k")
    return sub["k"].to_numpy(), sub["time_ms"].to_numpy()


def p2_series_err(p2, ph, dataset, n):
    """P2RAG mean composition per k plus std over per-repeat compositions."""
    sub = p2[p2["dataset"] == dataset].sort_values("k")
    reps = ph[ph["n"] == n]
    ks, ts, es = [], [], []
    for _, row in sub.iterrows():
        s = int(row["s"])
        t_r = (reps["dotprod_ms"] + (s + 1) * reps["round_ms"]
               + reps["verify_ms"]).to_numpy()
        ks.append(int(row["k"]))
        ts.append(float(row["time_ms"]))
        es.append(t_r.std(ddof=1))
    return np.array(ks), np.array(ts), np.array(es)


def main():
    p2, ph, prag, sec, rem, pir = load_all()

    fig = plt.figure(figsize=(7.0, 3.6))
    outer = fig.add_gridspec(2, 3, hspace=0.52, wspace=0.30,
                             left=0.065, right=0.995, top=0.87, bottom=0.11)

    handles = {}
    for idx, (ds, n) in enumerate(DATASETS):
        gs = outer[idx // 3, idx % 3].subgridspec(1, 2, width_ratios=[4.2, 1.4],
                                                  wspace=0.06)
        ax = fig.add_subplot(gs[0])
        axb = fig.add_subplot(gs[1], sharey=ax)
        axb.set_facecolor(RED_BG50)

        p2k, p2t, p2e = p2_series_err(p2, ph, ds, n)
        data = {
            "PRAG": series(prag, n),
            "PIR-RAG": series(pir, n, True, ds),
            "SecureRAG": series(sec, n, True, ds),
            "RemoteRAG": series(rem, n, True, ds),
        }
        for name, color, mface, marker, ls in SYSTEMS[1:]:
            ks, ts = data[name]
            if len(ks) == 0:
                continue
            m = np.isin(ks, MAIN_KS)
            (h,) = ax.plot(ks[m], ts[m], color=color, marker=marker, ls=ls,
                           lw=0.9, ms=2.6, mfc=mface, mec=color,
                           markeredgewidth=0.5)
            handles[name] = h

        name, color, mface, marker, ls = SYSTEMS[0]
        m = np.isin(p2k, MAIN_KS)
        h = ax.errorbar(p2k[m], p2t[m], yerr=p2e[m], color=color,
                        marker=marker, ls=ls, lw=1.25, ms=3.0,
                        elinewidth=0.6, capsize=1.2, zorder=5)
        # handles[name] = h
        # The errorbar container renders a vertical error bar through the
        # marker in the legend, which the plot itself barely shows (the
        # bars are mostly smaller than the markers). Use the Line2D only.
        handles[name] = h[0]
        b = np.isin(p2k, BIG_KS)
        if b.any():
            axb.errorbar(p2k[b], p2t[b], yerr=p2e[b], color=color,
                         marker=marker, ls=ls, lw=1.25, ms=3.0,
                         elinewidth=0.6, capsize=1.2, zorder=5)

        for a in (ax, axb):
            a.set_xscale("log", base=2)
            a.set_yscale("log")
        ax.set_ylim(20, 4e6)
        ax.set_xlim(4 / 1.45, 256 * 1.45)
        ax.set_xticks([4, 16, 64, 256])
        ax.set_xticklabels(["$2^2$", "$2^4$", "$2^6$", "$2^8$"])
        axb.set_xlim(1024 / 1.7, 16384 * 1.7)
        axb.set_xticks([1024, 4096, 16384])
        axb.set_xticklabels(["$2^{10}$", "$2^{12}$", "$2^{14}$"])
        ax.minorticks_off()
        axb.minorticks_off()
        axb.grid(True, color="white", linewidth=0.5, alpha=1.0)
        axb.set_axisbelow(True)
        plt.setp(axb.get_yticklabels(), visible=False)
        axb.tick_params(axis="y", length=0)

        # Broken-axis marks
        ax.spines["right"].set_visible(False)
        axb.spines["left"].set_visible(False)
        d = 0.7
        kw = dict(marker=[(-1, -d), (1, d)], markersize=5, linestyle="none",
                  color="k", mec="k", mew=0.7, clip_on=False)
        ax.plot([1, 1], [0, 1], transform=ax.transAxes, **kw)
        axb.plot([0, 0], [0, 1], transform=axb.transAxes, **kw)

        ax.set_title(PANEL_TITLES[ds], fontsize=8, pad=2.5)
        if idx % 3 == 0:
            ax.set_ylabel("Server time (ms)")
        if idx >= 3:
            ax.set_xlabel("$k$", labelpad=0.5)
            ax.xaxis.set_label_coords(0.62, -0.17)

    order = [s[0] for s in SYSTEMS if s[0] in handles]
    fig.legend([handles[n] for n in order], order, ncol=5,
               loc="upper center", bbox_to_anchor=(0.5, 1.005),
               frameon=False, columnspacing=1.6, handlelength=1.8)

    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(HERE, f"performance_36t.{ext}"), dpi=300)
    print("saved performance_36t.pdf/png")


if __name__ == "__main__":
    main()
