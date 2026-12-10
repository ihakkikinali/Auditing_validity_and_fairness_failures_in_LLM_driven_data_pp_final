"""Summarise legit_calibration.py outputs: false-block and detection rates of DVGex gates,
family-wise false blocks over candidate sets, end-to-end policy comparison and refit cost."""
import glob, json, numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import norm
R = Path(__file__).parent.parent / "results"
d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(R / "calib_*_*_*.csv")))], ignore_index=True)
d = d[~d.candidate.isna()]
Z = norm.ppf(0.95); DELTA = {"acc": 0.01, "mf1": 0.02}
SCREENED = {"Adult": ["age", "fnlwgt", "education", "education.num", "marital.status", "occupation", "relationship",
                      "sex", "capital.gain", "capital.loss", "hours.per.week"],
            "German": ["Checking_account", "Duration"],
            "Bank": ["month", "pdays", "previous", "poutcome", "emp.var.rate", "cons.price.idx", "cons.conf.idx",
                     "euribor3m", "nr.employed"]}
d["g_binom"] = d.DVGex > Z * d.se_binom
d["g_boot"] = d.DVGex > Z * d.se_boot
d["g_boot_delta"] = d.g_boot & (d.DVGex > d.score.map(DELTA))
d["g_delta_only"] = d.DVGex > d.score.map(DELTA)
GATES = ["g_binom", "g_boot", "g_boot_delta"]
OUT = {}

def rate(x): return f"{int(x.sum())}/{len(x)} ({100*x.mean():.1f}%)"

# ── Table A: candidate-level false blocks (legit) and detection (leak), classifier-averaged gate
rows = []
for (ds, ss, sk), g in d[d.clf == "avg"].groupby(["dataset", "deploy_set", "score"]):
    L, K = g[g.kind == "legit"], g[g.kind == "leak"]
    r = dict(dataset=ds, deploy_set=ss, score=sk, n_seeds=g.seed.nunique(),
             legit_DVGex_mean=L.DVGex.mean(), legit_DVGex_p95=L.DVGex.quantile(.95), legit_DVGex_max=L.DVGex.max(),
             leak_DVGex_min=K.DVGex.min(), se_boot_med=L.se_boot.median(), se_binom_med=L.se_binom.median())
    for gt in GATES + ["g_delta_only"]:
        if gt == "g_binom" and sk != "acc": continue
        r[f"FB_{gt}"] = rate(L[gt]); r[f"DET_{gt}"] = rate(K[gt])
    rows.append(r)
A = pd.DataFrame(rows); A.to_csv(R / "calib_tableA_avg.csv", index=False)

# per-classifier gate (block if the gate fires for ANY of the four classifiers) vs averaged gate
rows = []
for (ds, ss, sk), g in d[d.clf != "avg"].groupby(["dataset", "deploy_set", "score"]):
    for kind in ["legit", "leak"]:
        h = g[g.kind == kind].groupby(["seed", "candidate"])
        rows.append(dict(dataset=ds, deploy_set=ss, score=sk, kind=kind,
                         any_clf_boot_delta=rate(h.g_boot_delta.any()), mean_single_clf_boot_delta=f"{100*g[g.kind==kind].g_boot_delta.mean():.1f}%"))
Apc = pd.DataFrame(rows); Apc.to_csv(R / "calib_tableA_perclf.csv", index=False)

# ── Table B: family-wise false block per audit = any legit candidate in the screened set blocked
rows = []
for (ds, ss, sk), g in d[(d.clf == "avg") & (d.kind == "legit")].groupby(["dataset", "deploy_set", "score"]):
    g = g[g.candidate.isin(SCREENED[ds])]; m = g.candidate.nunique()
    zb = norm.ppf(1 - 0.05 / m)
    g = g.assign(g_bonf=(g.DVGex > zb * g.se_boot) & (g.DVGex > DELTA[sk]))
    au = g.groupby("seed")
    rows.append(dict(dataset=ds, deploy_set=ss, score=sk, m_candidates=m,
                     FWER_boot=rate(au.g_boot.any()), FWER_boot_delta=rate(au.g_boot_delta.any()),
                     FWER_bonf_delta=rate(au.g_bonf.any())))
Bt = pd.DataFrame(rows); Bt.to_csv(R / "calib_tableB_familywise.csv", index=False)

# ── Table C: end-to-end policy comparison on the primary deployment set of each dataset
prim = {"Adult": "unshifted", "German": "unshifted", "Bank": "chronological"}
tm = pd.concat([pd.read_csv(f) for f in glob.glob(str(R / "calib_times_*.csv"))])
fit = tm.groupby("dataset").fit_sec.mean()
rows = []
for ds, ss in prim.items():
    for sk in ["acc", "mf1"]:
        g = d[(d.clf == "avg") & (d.dataset == ds) & (d.deploy_set == ss) & (d.score == sk)]
        L, K = g[g.kind == "legit"], g[g.kind == "leak"]
        Ls = L[L.candidate.isin(SCREENED[ds])]
        n_s = len(SCREENED[ds]); fs = fit.get(ds.lower(), np.nan)
        # P3: screen -> DVGex gate on screened candidates; unscreened legit are never blocked; all leaks are screened
        fb3 = Ls.g_boot_delta.sum() / len(L) if len(L) else np.nan
        rows += [dict(dataset=ds, deploy_set=ss, score=sk, policy="P1 schema contract only (complete)",
                      legit_blocked="0%", leak_passed="0%", refits_per_audit=0),
                 dict(dataset=ds, deploy_set=ss, score=sk, policy="P2 statistical screen only",
                      legit_blocked=f"{100*L.candidate.isin(SCREENED[ds]).mean():.0f}%", leak_passed="0%", refits_per_audit=0),
                 dict(dataset=ds, deploy_set=ss, score=sk, policy="P3 screen + DVGex gate (no contract)",
                      legit_blocked=f"{100*fb3:.1f}%", leak_passed=f"{100*(1-K.g_boot_delta.mean()):.1f}%",
                      refits_per_audit=(n_s + 1) * 4, sec_per_audit=round((n_s + 1) * 4 * fs, 1)),
                 dict(dataset=ds, deploy_set=ss, score=sk, policy="P4 screen + availability check",
                      legit_blocked="0%", leak_passed="0% if contract lists the field, else 100%", refits_per_audit=0)]
C = pd.DataFrame(rows); C.to_csv(R / "calib_tableC_policies.csv", index=False)
OUT["fit_sec_mean"] = fit.round(2).to_dict()
OUT["seeds"] = d.groupby("dataset").seed.nunique().to_dict()
json.dump(OUT, open(R / "calib_numbers.json", "w"), indent=2)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
for name, t in [("A", A), ("A per-clf", Apc), ("B", Bt), ("C", C)]:
    print("=====", name); print(t.round(4).to_string(index=False))
print(OUT)
