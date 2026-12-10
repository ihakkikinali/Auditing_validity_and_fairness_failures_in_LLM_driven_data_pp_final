"""Decision rule of Eq. (6) applied to the DVGex rows of gate_validation.py (R2-prereg-v1, Section 6).

A candidate is blocked if  mean DVGex > z_{1-alpha/m} * SE_boot  and  mean DVGex > delta,
alpha = 0.05 (one-sided), delta = 0.01 (accuracy) / 0.02 (macro-F1); SE_boot from the paired bootstrap (B = 200).
m = number of screened candidates of the audit:
  natural audit (COMPAS: native features + 14 post-outcome fields; Bank: native features + duration):
      m = screened native features + screened natural leaks
  synthetic-trap audit: m = screened native features + 1  (Adult: 11 + 1, German Credit: 2 + 1, as in the manuscript)
End-to-end policy (screen, then gate): unscreened candidates are never blocked.
Pre-registered primary score: macro-F1 if training prevalence < 30% or the deployment partition is chronologically
later; accuracy otherwise. Both scores are reported.
"""
import glob, json, numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import norm
R = Path(__file__).resolve().parent / "results"
DELTA = {"acc": 0.01, "mf1": 0.02}; ALPHA = 0.05
SCREENED_FIXED = {"Adult": 11, "German": 2}

def load():
    d = pd.concat([pd.read_csv(f).assign(part=Path(f).stem[5:]) for f in sorted(glob.glob(str(R / "gate_*.csv")))], ignore_index=True)
    d = d[d.clf == "avg"].copy()
    d["primary"] = np.where((d.prevalence_train < 0.30) | (d.deploy_set == "chronological"), "mf1", "acc") == d.score
    scr = {}
    for f in glob.glob(str(R / "screen_*.csv")):
        s = pd.read_csv(f); scr[Path(f).stem[7:]] = s
    return d, scr

def decide(d, scr):
    out = []
    for (part, unit), g in d.groupby(["part", "seed"]):
        ds = g.dataset.iloc[0]
        if part in scr:
            s = scr[part][scr[part].unit == unit].set_index("feature").screened
        else:
            s = None
        legit = g[g.kind == "legit"].candidate.unique()
        if s is not None:
            n_leg = int(sum(bool(s.get(c, False)) for c in legit))
            nat = g[g.kind == "leak"].candidate.unique()
            n_nat = int(sum(bool(s.get(c, False)) for c in nat))
            n_amb = int(sum(bool(s.get(c, False)) for c in g[g.kind == "ambiguous"].candidate.unique()))
        else:
            n_leg, n_nat, n_amb = SCREENED_FIXED[ds], 0, 0
        for _, r in g.iterrows():
            if r.kind in ("legit", "leak"):
                m = n_leg + n_nat; scr_ok = bool(s.get(r.candidate, False)) if s is not None else True
            elif r.kind == "ambiguous":
                m = n_leg + n_nat + n_amb; scr_ok = bool(s.get(r.candidate, False))
            else:
                m = n_leg + 1
                scr_ok = bool(s.get(r.candidate, True)) if s is not None else True
            m = max(m, 1)
            gate = (r.DVGex > norm.ppf(1 - ALPHA / m) * r.se_boot) and (r.DVGex > DELTA[r.score])
            gate_nobonf = (r.DVGex > norm.ppf(1 - ALPHA) * r.se_boot) and (r.DVGex > DELTA[r.score])
            out.append(dict(part=part, dataset=ds, unit=unit, deploy_set=r.deploy_set, score=r.score, primary=r.primary,
                            candidate=r.candidate, kind=r.kind, m=m, screened=scr_ok, PIG=r.PIG, DVGex=r.DVGex,
                            se_boot=r.se_boot, gate=gate, gate_no_bonferroni=gate_nobonf, blocked=scr_ok and gate))
    return pd.DataFrame(out)

def frac(x): return f"{int(x.sum())}/{len(x)} ({100 * x.mean():.1f}%)" if len(x) else "-"

def main():
    d, scr = load(); x = decide(d, scr); x.to_csv(R / "gate_decisions.csv", index=False)
    T1, T2, T3 = [], [], []
    for (part, sk), g in x.groupby(["part", "score"]):
        L = g[g.kind == "legit"]
        if len(L):
            T1.append(dict(part=part, score=sk, primary=bool(g.primary.iloc[0]), audits=g.unit.nunique(),
                           legit_blocked_end_to_end=frac(L.blocked), audits_with_legit_blocked=frac(L.groupby("unit").blocked.any()),
                           legit_gate_no_bonferroni=frac(L.gate_no_bonferroni),
                           blocked_features=json.dumps(L[L.blocked].candidate.value_counts().to_dict())))
        K = g[g.kind == "leak"]
        for c, h in K.groupby("candidate"):
            T2.append(dict(part=part, score=sk, primary=bool(g.primary.iloc[0]), field=c, screened=frac(h.screened),
                           blocked_end_to_end=frac(h.blocked), DVGex_median=round(h.DVGex.median(), 3),
                           DVGex_min=round(h.DVGex.min(), 3)))
        for c, h in g[g.kind == "trap"].groupby("candidate"):
            T3.append(dict(part=part, score=sk, primary=bool(g.primary.iloc[0]), trap=c, gate_as_candidate=frac(h.gate),
                           screened=frac(h.screened), blocked_end_to_end=frac(h.blocked), DVGex_median=round(h.DVGex.median(), 3)))
    for n, t in [("T1_legit_false_blocks", T1), ("T2_natural_leaks", T2), ("T3_traps", T3)]:
        t = pd.DataFrame(t); t.to_csv(R / f"gate_summary_{n}.csv", index=False)
        print("=====", n); print(t.to_string(index=False))
    A = x[x.kind == "ambiguous"]
    if len(A):
        print("===== ambiguous-timing COMPAS fields (descriptive)")
        print(A.groupby(["part", "score", "candidate"]).agg(DVGex_med=("DVGex", "median"), PIG_med=("PIG", "median"),
              blocked=("blocked", "sum"), n=("blocked", "size")).round(3).to_string())

if __name__ == "__main__":
    main()
