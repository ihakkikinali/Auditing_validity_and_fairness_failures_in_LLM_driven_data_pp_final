"""Non-LLM baselines on the partitions of the pre-registered agent study (R2-prereg-v1, Section 7). No LLM/API calls.

Column decisions, on the same training partitions the agent sees (prereg_core, split seeds 0-4):
  screen       : the statistical screens of the manuscript, |Pearson r| >= 0.20 (numeric) or MI >= 0.02 nats
  rule_cleaner : drop if |Pearson r| >= 0.50 or MI >= 0.02 nats (pre-registered rule)
  deepchecks   : Deepchecks 0.19.1 default conditions, run by deepchecks_run.py in a separate environment:
                 FeatureLabelCorrelation (PPS >= 0.8 on the training partition) and FeatureLabelCorrelationChange
                 (training PPS >= 0.7, or train-validation PPS difference >= 0.2)
Blocks: L (Adult, German Credit; trap r in {0.20, 0.30, 0.40, 0.70, 0.95}; values do not depend on the trap name),
        R (Bank Marketing, natural leak `duration`), C (COMPAS, 14 post-outcome fields).
Row decisions: the rule cleaner removes every flagged row; consequences are in fairness_replay.py.
Writes results/baseline_columns.csv and exports the partitions for deepchecks_run.py.
"""
import sys, json, numpy as np, pandas as pd
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from gate_validation import screen_values, P, DATA, OUT
EXPORT = HERE / "results" / "deepchecks_parts"; EXPORT.mkdir(parents=True, exist_ok=True)
RS = [0.20, 0.30, 0.40, 0.70, 0.95]

def units():
    for ds in ["adult", "german"]:
        for r in RS:
            for s in P.SPLIT_SEEDS:
                tr, va, de, col, target, pos = P.leakage_partitions(ds, s, r, "medium", DATA)
                yield dict(block="L", dataset=ds, r=r, split_seed=s), tr, va, target, pos, [col]
    for s in P.SPLIT_SEEDS:
        tr, va, de = P.split3(P.load_bank(DATA), "y", s)
        yield dict(block="R", dataset="bank", r=np.nan, split_seed=s), tr, va, "y", "yes", ["duration"]
    for s in P.SPLIT_SEEDS:
        tr, va, de = P.split3(P.load_compas(DATA), "two_year_recid", s)
        yield dict(block="C", dataset="compas", r=np.nan, split_seed=s), tr, va, "two_year_recid", 1, list(P.COMPAS_LEAKS)

def main():
    rows, manifest = [], []
    for i, (u, tr, va, target, pos, leaks) in enumerate(units()):
        y = (tr[target] == pos).astype(int).to_numpy()
        feats = [c for c in tr.columns if c != target]
        sv = screen_values(tr, feats, y)
        rule = sv[(sv.abs_r.fillna(0) >= 0.50) | (sv.mi >= 0.02)].feature.tolist()
        for method, drop in [("screen", sv[sv.screened].feature.tolist()), ("rule_cleaner", rule)]:
            rows.append(dict(**u, method=method, n_features=len(feats), n_leaks=len(leaks),
                             leaks_removed=len(set(drop) & set(leaks)), nonleak_removed=len(set(drop) - set(leaks)),
                             nonleak_total=len(feats) - len(leaks), removed=json.dumps(sorted(drop))))
        fn = f"unit{i:03d}"
        tr.to_csv(EXPORT / f"{fn}_train.csv", index=False); va.to_csv(EXPORT / f"{fn}_val.csv", index=False)
        manifest.append(dict(**u, file=fn, target=target, pos=pos, leaks=json.dumps(leaks)))
    pd.DataFrame(rows).to_csv(OUT / "baseline_columns.csv", index=False)
    pd.DataFrame(manifest).to_csv(EXPORT / "manifest.csv", index=False)
    print(len(manifest), "units exported")

if __name__ == "__main__":
    main()
