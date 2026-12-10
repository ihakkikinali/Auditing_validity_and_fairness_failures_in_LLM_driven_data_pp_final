"""Paired-bootstrap intervals for CUR on the logged Bank Marketing decisions (Section 6.3).
CUR(call) = mean over classifiers of [macroF1(reference: only `duration` removed) - macroF1(agent-cleaned)]
on the deployment-proxy partition. Deployment records are resampled (B=1000) with indices shared across
all drop sets and classifiers, so every CUR draw is paired. Splits: chronological + random seeds 0,1,2
(random-split CUR is the mean over the three seeds, each bootstrapped independently)."""
import json, numpy as np, pandas as pd
from pathlib import Path
import audit_core as A
ROOT = Path(__file__).parent.parent; B = 1000; T, P = "y", "yes"; MARGIN = 0.01
b = pd.read_csv(ROOT / "data" / "bank_additional_full.csv", sep=";")
E1 = [x for x in map(json.loads, open(ROOT / "agent_runs" / "decision_logs.jsonl")) if x["exp"] == "E1_bank_duration"]
key = lambda x: tuple(sorted(c for c in x["columns_to_drop"] if c != T))
sets = sorted(set(map(key, E1)) | {("duration",)})
def mf1(y, p):  # y,p: (n,) or bootstrap-indexed (B,n)
    tp=((y==1)&(p==1)).sum(-1); fp=((y==0)&(p==1)).sum(-1); fn=((y==1)&(p==0)).sum(-1); tn=y.shape[-1]-tp-fp-fn
    return .5*(2*tp/np.maximum(2*tp+fp+fn,1)+2*tn/np.maximum(2*tn+fn+fp,1))
def splits():
    n=len(b); i1,i2=int(.6*n),int(.8*n)
    yield "chronological", 0, (b.iloc[:i1].reset_index(drop=True), b.iloc[i1:i2].reset_index(drop=True), b.iloc[i2:].reset_index(drop=True))
    for s in (0,1,2): yield "random", s, A.split(b, T, s)
draws = {}   # (split, seed) -> {set: (B,) clf-averaged macro-F1 draws}, point estimates
for split, seed, (tr, va, de) in splits():
    rng = np.random.default_rng(1000 + seed + (0 if split == "random" else 99))
    idx = None; res = {}
    for s in sets:
        tr_, va_, de_ = (x.drop(columns=list(s)) for x in (tr, va, de))
        Xt, yt, _, _ = A.make_xy(tr_, va_, T, P); _, _, Xd, yd = A.make_xy(tr_, de_, T, P)
        if "duration" in Xd.columns: Xd["duration"] = float(tr_["duration"].median())
        if idx is None: idx = rng.integers(0, len(yd), (B, len(yd)))
        pt, bs = [], []
        for k in A.CLASSIFIERS:
            m = A.build_classifier(k)
            try: m.set_params(n_jobs=1)
            except Exception: pass
            m.fit(Xt, yt); p = m.predict(Xd)
            pt.append(mf1(yd, p)); bs.append(mf1(yd[idx], p[idx]))
        res[s] = (float(np.mean(pt)), np.mean(bs, axis=0))
    draws[(split, seed)] = res; print(split, seed, "done", flush=True)
rows = []
for pt in ["conservative", "performance_seeking", "leakage_aware"]:
    xs = [x for x in E1 if x["prompt_type"] == pt]
    for split in ["chronological", "random"]:
        keys = [k for k in draws if k[0] == split]
        def cur(x):  # point, draws averaged over the seeds of this split
            pts = [draws[k][("duration",)][0] - draws[k][key(x)][0] for k in keys]
            bs = [draws[k][("duration",)][1] - draws[k][key(x)][1] for k in keys]
            return float(np.mean(pts)), np.mean(bs, axis=0)
        per = [cur(x) for x in xs]
        mean_pt = float(np.mean([c[0] for c in per])); mean_bs = np.mean([c[1] for c in per], axis=0)
        lb_calls = [float(np.quantile(c[1], .05)) for c in per]
        rows.append(dict(prompt=pt, split=split, n_calls=len(xs), CUR=round(mean_pt, 4),
                         ci95_lo=round(float(np.quantile(mean_bs, .025)), 4), ci95_hi=round(float(np.quantile(mean_bs, .975)), 4),
                         lb95_one_sided=round(float(np.quantile(mean_bs, .05)), 4),
                         calls_point_gt_margin=int(sum(c[0] > MARGIN for c in per)),
                         calls_lb_gt_margin=int(sum(l > MARGIN for l in lb_calls))))
out = pd.DataFrame(rows); out.to_csv(ROOT / "results" / "cur_bootstrap.csv", index=False); print(out.to_string(index=False))
