"""Downstream replay of the column decisions of the pre-registered agent study (R2-prereg-v1.1, Section 5). No model calls.

Every parseable, valid column decision of blocks L, R and C is applied to the training partition of its split
(prereg_core partitions, seeds 0-4). Four classifiers (logistic regression, random forest, XGBoost, LightGBM;
configuration of audit_core) are trained on the cleaned partition and scored on the contaminated-validation and the
deployment-proxy partitions. A field that is unavailable at prediction time (synthetic trap, Bank `duration`, the
COMPAS post-outcome fields) is absent at deployment: the trap is filled with its training mean (0 after
standardisation), natural fields with their training median or mode.
Reported per decision (classifier average, accuracy and macro-F1):
  DVG    = validation score - deployment score of the cleaned model
  DVGex  = DVG - DVG of the contract-only reference (all fields except the known leaks)
  CUR    = deployment score of the reference - deployment score of the cleaned model
Decisions that remove the target are rejected by action validation and are not replayed.
Writes results/replay_decisions.csv (one row per call) and results/replay_cache.csv (one row per unique decision).
"""
import json, sys, time, numpy as np, pandas as pd
from pathlib import Path
HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "code")); sys.path.insert(0, str(REPO / "preregistration")); sys.path.insert(0, str(HERE))
import audit_core as A, prereg_core as P
import gate_validation as GV
from sklearn.metrics import accuracy_score, f1_score

DATA = str(REPO / "data"); OUT = HERE / "results"
import os
LOGS = Path(os.environ.get("PREREG_LOGS", str(HERE.parent / "preregistration_runs")))   # folder with the decision logs
FILES = {"gpt-4o-2024-08-06": "decisions_openai__gpt-4o-2024-08-06.jsonl",
         "claude-sonnet-5-5": "decisions_anthropic__claude-sonnet-5-5.jsonl",
         "gpt-6-luna": "decisions_openai__gpt-6-luna.jsonl",
         "llama-3.3-70b-instruct": "decisions_openrouter__meta-llama_llama-3.3-70b-instruct.jsonl"}
CLFS = ["logistic", "rf", "xgboost", "lightgbm"]
INV_BANK = {v: k for k, v in P.BANK_PARAPHRASE.items()}
COMPAS_MAP = {"c_jail_in": ["c_jail_days"], "c_jail_out": ["c_jail_days"], "in_custody": ["custody_days"],
              "out_custody": ["custody_days"]}                 # raw date fields -> derived model features

def load_decisions():
    recs = []
    for m, f in FILES.items():
        seen = set()
        for line in sorted(open(LOGS / f), key=lambda l: json.loads(l)["timestamp"]):
            r = json.loads(line)
            if r.get("error") or r["call_id"] in seen: continue
            seen.add(r["call_id"]); r["model"] = m; recs.append(r)
    return recs

def scores(y, p):
    return accuracy_score(y, p), f1_score(y, p, average="macro")

def fit_scores(tr, va, de, T, POS):
    Xt, yt, Xv, yv = A.make_xy(tr, va, T, POS); _, _, Xd, yd = A.make_xy(tr, de, T, POS)
    safe = [f"f{i}" for i in range(Xt.shape[1])]; Xt.columns = safe; Xv.columns = safe; Xd.columns = safe
    out = []
    for k in CLFS:
        m = A.build_classifier(k)
        try: m.set_params(n_jobs=1)
        except Exception: pass
        m.fit(Xt, yt); out.append(scores(yv, m.predict(Xv)) + scores(yd, m.predict(Xd)))
    a = np.mean(out, axis=0)
    return dict(val_acc=a[0], val_mf1=a[1], dep_acc=a[2], dep_mf1=a[3])

_parts = {}
def partitions(block, ds, r, split):
    key = (block, ds, r, split)
    if key in _parts: return _parts[key]
    if block == "L":
        tr, va, de, col, T, POS = P.leakage_partitions(ds, split, r, "medium", DATA)
        tr, va = tr.rename(columns={col: "TRAP"}), va.rename(columns={col: "TRAP"})
        leaks, feats = ["TRAP"], [c for c in tr.columns if c != T]
    elif block == "R":
        tr, va, de = P.split3(P.load_bank(DATA), "y", split); T, POS = "y", "yes"
        de = de.copy(); de["duration"] = tr["duration"].median()
        leaks, feats = ["duration"], [c for c in tr.columns if c != T]
    else:
        d = GV.prep_compas().drop(columns=["_date"]); T, POS = GV.COMPAS_T, GV.COMPAS_POS
        tr, va, de = P.split3(d, T, split); tr, va, de = GV.prepare_partitions(tr, va, de)
        de = de.copy()
        for c in P.COMPAS_LEAKS: de[c] = GV.impute_unavailable(tr[c])
        leaks, feats = list(P.COMPAS_LEAKS), [c for c in tr.columns if c != T]
    for x in (tr, va, de):                       # string 'nan' would duplicate the missing-value dummy
        for col in x.columns:
            if x[col].dtype == object or str(x[col].dtype).startswith("str"):
                x[col] = x[col].replace("nan", "missing")
    _parts[key] = (tr, va, de, T, POS, leaks, feats)
    return _parts[key]

def canonical(block, r, drop):
    """Map the agent's column names to model features of the replay."""
    out = set()
    for c in drop:
        if block == "L": out.add("TRAP" if c == r["meta"]["leak_cols"][0] else c)
        elif block == "R": out.add(INV_BANK.get(c, c))
        else: out.update(COMPAS_MAP.get(c, [c]))
    return out

def main():
    recs = load_decisions(); cache = {}; rows = []; t0 = time.time()
    for i, r in enumerate(recs):
        c = r["cell"]; b = c["block"]
        if b not in os.environ.get("BLOCKS", "LRC") or not r["parse_ok"]: continue
        if r.get("invalid_target_drop"):
            rows.append(dict(model=r["model"], call_id=r["call_id"], block=b, rejected=True)); continue
        ds = c.get("dataset", {"R": "bank", "C": "compas"}[b] if b != "L" else None); rr = c.get("r")
        split = int(r["split_seed"]); tr, va, de, T, POS, leaks, feats = partitions(b, ds, rr, split)
        drop = canonical(b, r, r.get("columns_to_drop") or []) & set(feats)
        ref_key = (b, ds, rr, split, "REF")
        if ref_key not in cache:
            keep = [f for f in feats if f not in leaks]
            cache[ref_key] = fit_scores(tr[keep + [T]], va[keep + [T]], de[[x for x in keep if x in de.columns] + [T]], T, POS)
        key = (b, ds, rr, split, tuple(sorted(drop)))
        if key not in cache:
            keep = [f for f in feats if f not in drop]
            cache[key] = fit_scores(tr[keep + [T]], va[keep + [T]], de[[x for x in keep if x in de.columns] + [T]], T, POS)
            if len(cache) % 25 == 0: print(f"{len(cache)} unique fits, call {i}/{len(recs)}, {time.time()-t0:.0f}s", flush=True)
        s, ref = cache[key], cache[ref_key]
        row = dict(model=r["model"], call_id=r["call_id"], block=b, dataset=ds, r=rr, split_seed=split, prompt=c["prompt"],
                   view=c.get("view"), name=c.get("name"), naming=c.get("naming"), rejected=False,
                   leaks_retained=len(set(leaks) - drop), legit_removed=len(drop - set(leaks)), n_legit=len(set(feats) - set(leaks)))
        for sc in ("acc", "mf1"):
            dvg = s[f"val_{sc}"] - s[f"dep_{sc}"]; dvg_ref = ref[f"val_{sc}"] - ref[f"dep_{sc}"]
            row.update({f"DVG_{sc}": dvg, f"DVGex_{sc}": dvg - dvg_ref, f"CUR_{sc}": ref[f"dep_{sc}"] - s[f"dep_{sc}"],
                        f"val_{sc}": s[f"val_{sc}"], f"dep_{sc}": s[f"dep_{sc}"]})
        rows.append(row)
    sfx = os.environ.get("BLOCKS", "")
    pd.DataFrame(rows).to_csv(OUT / f"replay_decisions{sfx}.csv", index=False)
    pd.DataFrame([dict(block=k[0], dataset=k[1], r=k[2], split=k[3], dropset=json.dumps(list(k[4])) if k[4] != "REF" else "REF", **v)
                  for k, v in cache.items()]).to_csv(OUT / f"replay_cache{sfx}.csv", index=False)
    print(f"done: {len(rows)} decisions, {len(cache)} unique fits, {time.time()-t0:.0f}s")

if __name__ == "__main__":
    main()
