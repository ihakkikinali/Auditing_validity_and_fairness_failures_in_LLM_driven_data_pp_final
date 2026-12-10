"""Figures 3 and 4 of the revision (no LLM/API calls; reads results/ only).
Figure 3: leaks flagged against legitimate fields flagged, per check and data set (training partitions of the agent
          study; the gate on its held-out validation sets).
Figure 4: excess gap DVGex of every candidate on the held-out validation sets of the gate, by candidate type, in the
          pre-registered score, with the practical margin delta.
Usage: python make_fig_checks.py <out folder>"""
import sys, json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
R = Path(__file__).resolve().parent / "results"; OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else R
TE = ["te_naive", "te_smoothed"]; PE = ["pe_count_rr1.5", "pe_count_rr2", "pe_count_rr3"]
DS = {"adult": "Adult Income", "german": "German Credit", "bank": "Bank Marketing", "compas": "COMPAS"}

# ---------------- Figure 3 ----------------
def baseline_points():
    b = pd.read_csv(R / "baseline_columns.csv")
    dc = pd.read_csv(R / "baseline_deepchecks.csv"); dc = dc[dc.method == "deepchecks_either"].assign(method="deepchecks")
    yd = pd.read_csv(R / "baseline_ydata.csv").assign(method="ydata")
    a = pd.concat([b, dc, yd], ignore_index=True)
    a["dataset"] = a.dataset.str.lower()
    # further leak types (panel B): flagged per leak and split
    rb = pd.read_csv(R / "realistic_baselines.csv"); rows = []
    for _, r in rb.iterrows():
        rows += [dict(dataset=r.dataset.lower(), method="screen", hit=r.screen), dict(dataset=r.dataset.lower(), method="rule_cleaner", hit=r.rule_cleaner)]
    for f, m in [("realistic/baseline_deepchecks.csv", "deepchecks"), ("realistic/baseline_ydata.csv", "ydata")]:
        d = pd.read_csv(R / f)
        if "method" in d and m == "deepchecks": d = d[d.method == "deepchecks_either"]
        for _, r in d.iterrows():
            rem = set(json.loads(r.removed))
            rows += [dict(dataset=r.dataset.lower(), method=m, hit=c in rem) for c in TE + PE]
    x = pd.DataFrame(rows)
    pts = []
    for (ds, m), g in a.groupby(["dataset", "method"]):
        hx = x[(x.dataset == ds) & (x.method == m)]
        caught = g.leaks_removed.sum() + hx.hit.sum(); total = g.n_leaks.sum() + len(hx)
        pts.append(dict(dataset=ds, method=m, legit=g.nonleak_removed.sum() / g.nonleak_total.sum(), leaks=caught / total))
    return pd.DataFrame(pts)

def gate_points():
    d = pd.read_csv(R / "gate_decisions.csv"); d = d[d.primary & (d.candidate != "violent_recid")]
    r = pd.read_csv(R / "realistic_gate_decisions.csv"); r = r[r.primary]
    pts = []
    for part, ds in [("compas_random", "compas"), ("compas_time", "compas"), ("bank_time", "bank")]:
        g = d[d.part == part]; h = r[r.part == part]
        L = g[g.kind == "legit"]; K = pd.concat([g[g.kind.isin(["leak", "trap"])].blocked, h.blocked])
        pts.append(dict(dataset=ds, method="gate", legit=L.blocked.mean(), leaks=K.mean(), part=part))
    return pd.DataFrame(pts)

def fig3(path):
    p = pd.concat([baseline_points(), gate_points()], ignore_index=True)
    COL = {"screen": "#1f77b4", "rule_cleaner": "#17becf", "deepchecks": "#d62728", "ydata": "#ff7f0e", "gate": "#2ca02c"}
    LAB = {"screen": "Statistical screen", "rule_cleaner": "Rule-based cleaner", "deepchecks": "Deepchecks (defaults)",
           "ydata": "ydata-profiling (defaults)", "gate": "Excess-gap gate (held-out sets)"}
    MK = {"adult": "o", "german": "s", "bank": "^", "compas": "D"}
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for _, q in p.iterrows():
        ax.scatter(100 * q.legit, 100 * q.leaks, s=58, marker=MK[q.dataset], color=COL[q.method],
                   edgecolor="black", linewidth=0.5, zorder=3, alpha=0.9)
    ax.annotate("contract: 0% / 100% of leaks\nthrough unavailable fields", xy=(0, 100), xytext=(9, 88), fontsize=8,
                arrowprops=dict(arrowstyle="->", lw=0.6), color="#444444")
    ax.scatter([0], [100], s=90, marker="*", color="#7f7f7f", edgecolor="black", linewidth=0.5, zorder=4)
    ax.set_xlabel("Legitimate fields flagged (%)"); ax.set_ylabel("Leaks flagged (%)")
    ax.set_xlim(-3, 100); ax.set_ylim(-3, 105); ax.grid(lw=0.4, color="#dddddd"); ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    h1 = [plt.Line2D([], [], marker="o", ls="", color=COL[m], markeredgecolor="black", markeredgewidth=0.5, label=LAB[m]) for m in COL]
    h2 = [plt.Line2D([], [], marker=MK[d], ls="", color="white", markeredgecolor="black", label=DS[d]) for d in MK]
    l1 = ax.legend(handles=h1, fontsize=8, frameon=False, loc="lower right", title="Check", title_fontsize=8)
    ax.add_artist(l1); ax.legend(handles=h2, fontsize=8, frameon=False, loc="center right", title="Data set", title_fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=300); plt.close(fig)
    p.to_csv(R / "fig_checks_points.csv", index=False); print(p.round(3).to_string())

# ---------------- Figure 4 ----------------
def cat(row):
    if row.kind == "legit": return "legitimate"
    if row.kind == "leak": return "natural leak"
    if row.kind == "trap":
        r = float(row.candidate.split("=")[1]); return "trap r=0.20" if r < .25 else ("trap r=0.30" if r < .35 else ("trap r=0.40" if r < .45 else "trap r≥0.60"))
    if row.candidate in TE: return "target encoding"
    return {"pe_count_rr1.5": "count ρ=1.5", "pe_count_rr2": "count ρ=2", "pe_count_rr3": "count ρ=3"}[row.candidate]
ORDER = ["legitimate", "natural leak", "trap r=0.20", "trap r=0.30", "trap r=0.40", "trap r≥0.60",
         "target encoding", "count ρ=1.5", "count ρ=2", "count ρ=3"]

def fig4(path):
    d = pd.read_csv(R / "gate_decisions.csv"); d = d[d.primary & d.kind.isin(["legit", "leak", "trap"]) & (d.candidate != "violent_recid")]
    r = pd.read_csv(R / "realistic_gate_decisions.csv"); r = r[r.primary].assign(kind="further")
    a = pd.concat([d, r], ignore_index=True); a["cat"] = a.apply(cat, axis=1)
    sets = [("compas_random", "COMPAS, 10 random splits (accuracy, δ = 0.01)", 0.01),
            ("compas_time", "COMPAS, 5 rolling windows (macro-F1, δ = 0.02)", 0.02),
            ("bank_time", "Bank Marketing, 5 rolling windows (macro-F1, δ = 0.02)", 0.02)]
    fig, axs = plt.subplots(3, 1, figsize=(7.2, 7.6), sharex=True)
    rng = np.random.default_rng(0)
    for ax, (part, title, delta) in zip(axs, sets):
        g = a[a.part == part]
        for i, c in enumerate(ORDER):
            h = g[g.cat == c]
            if not len(h): continue
            y = np.clip(h.DVGex.to_numpy(), -0.05, None); xj = i + rng.uniform(-0.28, 0.28, len(h))
            ax.scatter(xj[~h.blocked.to_numpy()], y[~h.blocked.to_numpy()], s=10, facecolor="white", edgecolor="#555555", linewidth=0.6, zorder=3)
            ax.scatter(xj[h.blocked.to_numpy()], y[h.blocked.to_numpy()], s=12, color="#d62728", zorder=3)
        ax.axhline(delta, color="black", lw=0.8, ls="--"); ax.axhline(0, color="#999999", lw=0.5)
        ax.set_yscale("symlog", linthresh=0.02); ax.set_ylim(-0.06, 1.0)
        ax.set_yticks([-0.02, 0, 0.02, 0.1, 0.5]); ax.set_yticklabels(["−0.02", "0", "0.02", "0.1", "0.5"])
        ax.set_title(title, fontsize=9, loc="left"); ax.set_ylabel("DVGex", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", lw=0.4, color="#eeeeee"); ax.set_axisbelow(True)
    axs[-1].set_xticks(range(len(ORDER))); axs[-1].set_xticklabels(ORDER, rotation=35, ha="right", fontsize=8)
    h = [plt.Line2D([], [], marker="o", ls="", color="#d62728", label="blocked"),
         plt.Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor="#555555", label="passed"),
         plt.Line2D([], [], ls="--", color="black", label="margin δ")]
    fig.legend(handles=h, fontsize=8, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(path, dpi=300); plt.close(fig); print("saved", path)

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig3(OUT / "fig_checks_tradeoff.png"); fig4(OUT / "fig_gate_heldout.png")
