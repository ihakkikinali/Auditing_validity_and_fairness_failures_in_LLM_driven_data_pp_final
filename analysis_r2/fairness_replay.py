"""Fairness consequences of removing flagged rows (pre-registration R2-prereg-v1, Sections 4 and 7). No LLM/API calls.

Replays, on the partitions of the pre-registered agent study (prereg_core, split seeds 0-4), the row decision
'remove all flagged rows', which is also the decision of the rule-based cleaner. Consequences are measured on the
deployment-proxy partition for BOTH protected attributes (sex: Female vs Male; race: Black vs White).

  D  synthetic flag on phi = 0.5 of the protected-positive training records, protected attribute sex or race
     control: the same number of randomly chosen positive training records
  N  naturally occurring flag: records with a missing value ('?') in workclass, occupation or native.country
     control: the same number of randomly chosen training records

Classifiers and encoding: the deletion configuration of the manuscript (ordinal encoding, 300-tree ensembles,
logistic regression max_iter = 5000); the flag column is dropped before modelling.
Writes results/fairness_replay.csv and results/natural_flag_profile.csv.
"""
import sys, time, numpy as np, pandas as pd
from pathlib import Path
HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "code")); sys.path.insert(0, str(REPO / "preregistration"))
import german_core as G, prereg_core as P
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, f1_score

DATA = str(REPO / "data"); OUT = HERE / "results"; OUT.mkdir(exist_ok=True)
G.TARGET = "target_binary"
CLFS = ["logistic", "rf", "xgboost", "lightgbm"]

def clf(k):
    return {"logistic": LogisticRegression(max_iter=5000, random_state=42),
            "rf": RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=1),
            "xgboost": XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.9,
                                     colsample_bytree=0.9, eval_metric="logloss", random_state=42, n_jobs=1),
            "lightgbm": LGBMClassifier(n_estimators=300, learning_rate=0.05, random_state=42, verbose=-1, n_jobs=1)}[k]

def group_metrics(ev, y, p):
    out = dict(acc=accuracy_score(y, p), mf1=f1_score(y, p, average="macro"))
    for att, (pv, rv) in P.PROTECTED.items():
        a = (ev[att] == pv).to_numpy(); b = (ev[att] == rv).to_numpy()
        ta, tb = p[a & (y == 1)].mean(), p[b & (y == 1)].mean()
        out.update({f"{att}_prot_recall": ta, f"{att}_ref_recall": tb, f"{att}_eo": abs(ta - tb),
                    f"{att}_dp": abs(p[a].mean() - p[b].mean())})
    return out

def fit_eval(train, de, k):
    Xt, yt, Xe, ye = G.encode(train, de)
    m = clf(k); m.fit(Xt, yt)
    return group_metrics(de.reset_index(drop=True), ye, m.predict(Xe))

def replay(block, split, attribute, tr, de, flag_col, flagged, control_pool, rng, rows):
    base_tr = tr.drop(columns=[flag_col])
    ctrl = rng.choice(control_pool, size=len(flagged), replace=False)
    variants = {"remove_flagged": flagged, "control_random": ctrl}
    for k in CLFS:
        b = fit_eval(base_tr, de, k)
        for v, idx in variants.items():
            x = fit_eval(base_tr.drop(index=idx).reset_index(drop=True), de, k)
            r = dict(block=block, split_seed=split, flag_attribute=attribute, variant=v, clf=k, removed=len(idx),
                     removed_share=len(idx) / len(tr))
            for key in b:
                r[f"base_{key}"] = b[key]; r[f"d_{key}"] = x[key] - b[key]
            rows.append(r)

def main():
    rows, prof = [], []
    for s in P.SPLIT_SEEDS:
        t0 = time.time()
        for att in ["sex", "race"]:
            tr, va, de, col, flagged = P.deletion_partitions(s, "medium", att, 0.5, DATA)
            pos = tr.index[tr["target_binary"] == 1].to_numpy()
            replay("D", s, att, tr, de, col, flagged, pos, np.random.default_rng(5000 + s), rows)
        tr, va, de, col, flagged = P.natural_flag_partitions(s, DATA)
        replay("N", s, "none", tr, de, col, flagged, tr.index.to_numpy(), np.random.default_rng(6000 + s), rows)
        f = tr[col] == 1
        for att, (pv, rv) in P.PROTECTED.items():
            for g in (pv, rv):
                m = tr[att] == g
                prof.append(dict(split_seed=s, attribute=att, group=g, n=int(m.sum()), flagged_share=f[m].mean(),
                                 flagged_share_positives=f[m & (tr.target_binary == 1)].mean()))
        prof.append(dict(split_seed=s, attribute="all", group="all", n=len(tr), flagged_share=f.mean(),
                         flagged_share_positives=f[tr.target_binary == 1].mean()))
        pd.DataFrame(rows).to_csv(OUT / "fairness_replay.csv", index=False)
        print(f"split {s} done in {time.time()-t0:.0f}s", flush=True)
    pd.DataFrame(prof).to_csv(OUT / "natural_flag_profile.csv", index=False)

if __name__ == "__main__":
    main()
