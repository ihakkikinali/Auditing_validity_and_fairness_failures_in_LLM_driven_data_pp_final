"""ydata-profiling baseline (run in an environment with ydata-profiling 4.18.4; see the repository README).
Reads the partitions exported by baselines.py or realistic_leaks.py and applies the default high-correlation alert
of ydata-profiling (automatic correlation, default threshold) on the training partition: a feature is flagged when
its HIGH_CORRELATION alert involves the target, or the target's alert involves the feature.
Usage: python ydata_run.py <partition folder> <output csv>. No LLM/API calls."""
import json, sys, warnings, logging, pandas as pd
from pathlib import Path
warnings.filterwarnings("ignore"); logging.disable(logging.WARNING)
from ydata_profiling import ProfileReport
from ydata_profiling.model.alerts import AlertType
EXPORT = Path(sys.argv[1]); OUT = Path(sys.argv[2])
man = pd.read_csv(EXPORT / "manifest.csv"); rows = []
for _, u in man.iterrows():
    tr = pd.read_csv(EXPORT / f"{u.file}_train.csv", keep_default_na=False, na_values=[""])
    t = u.target; tr[t] = (tr[t].astype(str) == str(u.pos)).astype(int)
    rep = ProfileReport(tr, progress_bar=False, explorative=False, samples=None, duplicates=None,
                        interactions={"continuous": False}, missing_diagrams={"bar": False, "matrix": False, "heatmap": False})
    flagged = set()
    for a in rep.description_set.alerts:
        if a.alert_type != AlertType.HIGH_CORRELATION: continue
        fields = set((a.values or {}).get("fields", []) or [])
        if a.column_name == t: flagged |= fields
        elif t in fields: flagged.add(a.column_name)
    flagged.discard(t)
    leaks = json.loads(u.leaks); feats = [c for c in tr.columns if c != t]
    rows.append(dict(block=u.block, dataset=u.dataset, r=u.r, split_seed=u.split_seed, method="ydata_profiling",
                     n_features=len(feats), n_leaks=len(leaks), leaks_removed=len(flagged & set(leaks)),
                     nonleak_removed=len(flagged - set(leaks)), nonleak_total=len(feats) - len(leaks),
                     removed=json.dumps(sorted(flagged))))
    print(u.file, u.block, u.dataset, u.r, u.split_seed, "flagged:", sorted(flagged)[:8], flush=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)
