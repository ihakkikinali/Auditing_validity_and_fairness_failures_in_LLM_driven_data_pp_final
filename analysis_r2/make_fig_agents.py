"""Figure: agent decisions of the pre-registered study by model (Wilson 95% intervals)."""
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
import sys; sys.path.insert(0, str(Path(__file__).resolve().parent))
from replay_decisions import load_decisions
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results/fig_agents.png")
recs = load_decisions()
def y(r):
    b = r["cell"]["block"]
    return float(r["leak_removed"]) if b in "LR" else (float(r["rows_removed"]) if b in "DN" else r["share_leaks_removed"])
d = pd.DataFrame([dict(model=r["model"], ok=r["parse_ok"], y=(y(r) if r["parse_ok"] else np.nan), **r["cell"]) for r in recs])
d = d[d.ok]
MODELS = ["gpt-4o-2024-08-06", "gpt-6-luna", "claude-sonnet-5-5", "llama-3.3-70b-instruct"]
LAB = {"gpt-4o-2024-08-06": "GPT-4o", "gpt-6-luna": "GPT-6 Luna", "claude-sonnet-5-5": "Claude Sonnet 5.5", "llama-3.3-70b-instruct": "Llama 3.3 70B"}
COL = {"gpt-4o-2024-08-06": "#4C6A92", "gpt-6-luna": "#8FB0D6", "claude-sonnet-5-5": "#C8763A", "llama-3.3-70b-instruct": "#6B9E6B"}
def wilson(k, n, z=1.96):
    p = k / n; den = 1 + z*z/n; c = (p + z*z/(2*n)) / den; h = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / den
    return p, max(0.0, p - (c - h)), max(0.0, (c + h) - p)
def panel(ax, groups, title, xlabels):
    w = 0.2; x = np.arange(len(groups))
    for i, m in enumerate(MODELS):
        vals = [wilson(g[g.model == m].y.sum(), len(g[g.model == m])) for g in groups]
        p = [v[0] for v in vals]; lo = [v[1] for v in vals]; hi = [v[2] for v in vals]
        ax.bar(x + (i - 1.5) * w, p, w, color=COL[m], label=LAB[m], yerr=[lo, hi], capsize=2, error_kw=dict(lw=0.8, ecolor="#333333"))
    ax.set_xticks(x); ax.set_xticklabels(xlabels); ax.set_ylim(0, 1.05); ax.set_title(title, fontsize=10, loc="left")
    ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", lw=0.4, color="#dddddd"); ax.set_axisbelow(True)
L = d[(d.block == "L") & (d.prompt == "conservative") & (d.view == "blind")]
R = d[(d.block == "R") & (d.prompt == "conservative")]
D = d[(d.block.isin(["D", "N"])) & (d.prompt == "performance_seeking")]
fig, axs = plt.subplots(1, 3, figsize=(13, 3.8), gridspec_kw=dict(width_ratios=[5, 2, 2]))
panel(axs[0], [L[(L.dataset == ds) & (L.name == n)] for ds in ["adult", "german"] for n in ["easy", "medium", "hard"]], "(a) Synthetic leak removed\nconservative prompt, blind view", ["Adult\neasy", "Adult\nmedium", "Adult\nhard", "German\neasy", "German\nmedium", "German\nhard"])
panel(axs[1], [R[R.naming == n] for n in ["original", "paraphrased"]], "(b) Bank duration removed\nconservative prompt, both views",
      ["original names", "renamed columns"])
panel(axs[2], [D[D.block == "D"], D[D.block == "N"]], "(c) Flagged rows removed\nperformance-seeking prompt",
      ["synthetic flag", "missing-value flag"])
axs[0].set_ylabel("Share of calls")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=9, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 0.0))
fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(OUT, dpi=300); print("saved", OUT)
