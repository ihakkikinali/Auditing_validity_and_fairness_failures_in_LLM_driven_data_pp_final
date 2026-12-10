"""Deepchecks baseline (run in an environment with deepchecks 0.19.1, scikit-learn 1.5.2, numpy 1.26).
Reads the partitions exported by baselines.py and applies the default conditions of two Deepchecks checks:
  FeatureLabelCorrelation        : flag a feature if its PPS with the label on the training partition >= 0.8
  FeatureLabelCorrelationChange  : flag if training PPS >= 0.7 or |training PPS - validation PPS| >= 0.2
Writes results/baseline_deepchecks.csv. No LLM/API calls."""
import json, sys, warnings, pandas as pd
from pathlib import Path
warnings.filterwarnings("ignore")
from deepchecks.tabular import Dataset
from deepchecks.tabular.checks import FeatureLabelCorrelation, FeatureLabelCorrelationChange
EXPORT = Path(sys.argv[1]); OUT = Path(sys.argv[2])
man = pd.read_csv(EXPORT / "manifest.csv"); rows = []
for _, u in man.iterrows():
    tr = pd.read_csv(EXPORT / f"{u.file}_train.csv", keep_default_na=False, na_values=[""])
    va = pd.read_csv(EXPORT / f"{u.file}_val.csv", keep_default_na=False, na_values=[""])
    t = u.target; pos = u.pos
    for x in (tr, va):
        x[t] = (x[t].astype(str) == str(pos)).astype(int)
    cats = [c for c in tr.columns if c != t and tr[c].dtype == object]
    dtr = Dataset(tr, label=t, cat_features=cats); dva = Dataset(va, label=t, cat_features=cats)
    v1 = FeatureLabelCorrelation(random_state=42).run(dtr).value
    v2 = FeatureLabelCorrelationChange(random_state=42).run(dtr, dva).value
    leaks = json.loads(u.leaks); feats = [c for c in tr.columns if c != t]
    f1 = sorted(c for c in feats if v1.get(c, 0) >= 0.8)
    f2 = sorted(c for c in feats if v2["train"].get(c, 0) >= 0.7 or abs(v2["train-test difference"].get(c, 0)) >= 0.2)
    for method, drop in [("deepchecks_FLC", f1), ("deepchecks_FLC_change", f2), ("deepchecks_either", sorted(set(f1) | set(f2)))]:
        rows.append(dict(block=u.block, dataset=u.dataset, r=u.r, split_seed=u.split_seed, method=method,
                         n_features=len(feats), n_leaks=len(leaks), leaks_removed=len(set(drop) & set(leaks)),
                         nonleak_removed=len(set(drop) - set(leaks)), nonleak_total=len(feats) - len(leaks),
                         removed=json.dumps(drop), pps_leaks=json.dumps({c: round(v1.get(c, 0), 3) for c in leaks})))
    print(u.file, u.block, u.dataset, u.r, u.split_seed, "FLC:", f1[:6], flush=True)
pd.DataFrame(rows).to_csv(OUT / "baseline_deepchecks.csv", index=False)
