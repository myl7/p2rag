#!/usr/bin/env python3
"""Merged 4-system server-time comparison on cs11369a (server time only).

Systems: p2RAG (re-run on cs11369a), PIR-RAG (official Paillier, as-released),
SecureRAG (CPU-CKKS cost model), RemoteRAG (Paillier cost model). All measured/modeled on
cs11369a at 96 threads. Two panels: vary N at k'=16; vary k' at N=2^17. Log-log.
"""
import os, math
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", context="paper")
plt.rcParams.update({
    "figure.figsize": (3.4, 2), "font.family": "serif", "font.serif": ["Times New Roman"],
    "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
})

HERE = os.path.dirname(os.path.abspath(__file__))
IMPL = os.path.abspath(os.path.join(HERE, "..", ".."))


def grid_mean(csv):
    d = pd.read_csv(csv)
    g = d.groupby(["n_pow2", "k_pow2"]).time_ms.mean().reset_index()
    return g


def nsweep(g):  # k'=16 (k_pow2=4)
    s = g[g.k_pow2 == 4].sort_values("n_pow2").copy()
    s["N"] = 2 ** s.n_pow2
    return s


def ksweep(g):  # N=2^17
    s = g[g.n_pow2 == 17].sort_values("k_pow2").copy()
    s["kp"] = 2 ** s.k_pow2
    return s


# --- p2RAG (cs11369a) ---
p2 = grid_mean(os.path.join(HERE, "akprag_cs11369a.csv"))
# --- SecureRAG / RemoteRAG cost models ---
sr = grid_mean(os.path.join(IMPL, "securerag-costmodel", "results", "securerag_perf.csv"))
rr = grid_mean(os.path.join(IMPL, "remoterag-costmodel", "results", "remoterag_perf.csv"))
# --- PIR-RAG (official Paillier): server time ~indep of returned k' ---
pir = pd.read_csv(os.path.join(IMPL, "pir-rag", "results", "pirrag_perf.csv"))
pir_by_n = pir.groupby("n_pow2").server_ms.mean().to_dict()
pir_n = pd.DataFrame({"n_pow2": sorted(pir_by_n), "time_ms": [pir_by_n[n] for n in sorted(pir_by_n)]})
pir_n["N"] = 2 ** pir_n.n_pow2
pir_flat = pir_by_n.get(17)   # flat value for the k'-sweep at N=2^17

STYLE = {
    "$p^2$RAG":   dict(color="tab:blue",   marker="+"),
    "PIR-RAG":    dict(color="tab:green",  marker="o"),
    "SecureRAG":  dict(color="tab:red",    marker="s"),
    "RemoteRAG":  dict(color="tab:purple", marker="^"),
}


def line(ax, x, y, label):
    st = STYLE[label]
    ax.plot(x, y, label=label, color=st["color"], marker=st["marker"], markersize=3,
            markeredgecolor="black", linewidth=1)


fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(3.4, 2))

# Panel 1: vary N at k'=16
s = nsweep(p2);  line(ax1, s.N, s.time_ms, "$p^2$RAG")
line(ax1, pir_n.N, pir_n.time_ms, "PIR-RAG")
s = nsweep(sr);  line(ax1, s.N, s.time_ms, "SecureRAG")
s = nsweep(rr);  line(ax1, s.N, s.time_ms, "RemoteRAG")
ax1.set_xscale("log", base=2); ax1.set_yscale("log")
ax1.set_xlabel("$N$"); ax1.set_ylabel("Server Time (ms)")

# Panel 2: vary k' at N=2^17
s = ksweep(p2);  line(ax2, s.kp, s.time_ms, "$p^2$RAG")
if pir_flat is not None:
    kps = sorted(2 ** ksweep(p2).k_pow2)
    line(ax2, kps, [pir_flat] * len(kps), "PIR-RAG")
s = ksweep(sr);  line(ax2, s.kp, s.time_ms, "SecureRAG")
s = ksweep(rr);  line(ax2, s.kp, s.time_ms, "RemoteRAG")
ax2.set_xscale("log", base=2); ax2.set_yscale("log")
ax2.set_xlabel("$k'$"); ax2.set_ylabel("")

handles, labels = ax1.get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=4, frameon=False)
plt.tight_layout(pad=0, rect=[0, 0.12, 1, 1])

for out in [os.path.join(HERE, "performance_compare.pdf"),
            os.path.join(HERE, "performance_compare.png"),
            os.path.join(IMPL, "..", "papers", "p2rag", "fig", "performance_compare.pdf")]:
    plt.savefig(out, dpi=300)
    print("saved", out)
