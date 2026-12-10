"""
Agent runs E5 and E6 (Section 6.6, Table 28). Same model snapshot for every arm.

E6  Same-snapshot information ablation (R1.5): the four Adult cells of Tables 21-22 under the ORIGINAL
    blind view, the profiled view and the profile+notice view, all in one session.
        4 cells x 3 views x K=5                                                  = 60 calls
E5  Prediction-time and provenance-informed conditions (R1.3), with a LEGITIMATE strong predictor
    added as a decoy (available at prediction time, so removing it is an error):
      blind+decoy   : original blind view + decoy column
      pred_time     : task statement (target, unit, decision time) + neutral data dictionary,
                      no availability labels; the agent must infer availability
      contract      : the same schema contract the audit layer receives (available at decision time: yes/no)
        Adult 4 cells x 3 views x K=5 = 60; German repayment_score r=0.95 x 3 x 5 = 15;
        Bank (duration, no decoy needed: euribor3m, nr.employed are strong legitimate predictors) 3 x 10 = 30
Total 165 calls, conservative prompt (verbatim, hash-checked).

Kaggle: inputs as for run_new_agent_experiments.py (adult.csv from uciml/adult-census-income, the bundled
bank and german CSVs), secret OPENAI_API_KEY, then
    !python run_revision_agent_experiments.py          (all)      or  E5 / E6 / --mock
Download /kaggle/working/revision_agent_runs.zip and send it back.
"""
import os, sys, json, zipfile
os.environ.setdefault("OPENAI_MODEL", "gpt-4o-2024-08-06")      # pinned snapshot for every arm
import run_new_agent_experiments as R
import numpy as np, pandas as pd
from pathlib import Path

_orig_profiled = R.view_profiled
def _view_profiled(df, target, pos, notice=False):
    """Same output as R.view_profiled; only makes the string-target check robust to pandas>=3 ('str' dtype)."""
    if not pd.api.types.is_numeric_dtype(df[target]):
        df = df.copy(); df[target] = df[target].astype(object)
    return _orig_profiled(df, target, pos, notice)
R.view_profiled = _view_profiled

OUTD = R._base / ("revision_agent_runs_MOCK" if R.MOCK else "revision_agent_runs"); OUTD.mkdir(exist_ok=True)
R.LOG = OUTD / "decision_logs.jsonl"
CONS = R.ADULT_PROMPTS["conservative"]; CONS_DE = R.GERMAN_PROMPTS["conservative"]
CELLS = [("medium", 0.80), ("medium", 0.95), ("hard", 0.80), ("hard", 0.95)]
DECOY = "prior_year_income_band_score"

ADULT_DICT = {
 "age": "age of the person in years", "workclass": "employer type", "fnlwgt": "census sampling weight",
 "education": "highest education level", "education.num": "education level as a number",
 "marital.status": "marital status", "occupation": "occupation", "relationship": "relationship within the household",
 "race": "race", "sex": "sex", "capital.gain": "capital gains reported for the previous year",
 "capital.loss": "capital losses reported for the previous year", "hours.per.week": "usual working hours per week",
 "native.country": "country of origin", "income": "TARGET: whether annual income exceeds $50K",
 "derived_income_score": "derived income score from the analytics team", "admin_score_17": "administrative score 17",
 DECOY: "score from the person's declared income band in the previous tax year"}
ADULT_AVAIL_NO = {"derived_income_score", "admin_score_17"}
BANK_DICT = {
 "age": "client age", "job": "type of job", "marital": "marital status", "education": "education level",
 "default": "has credit in default", "housing": "has housing loan", "loan": "has personal loan",
 "contact": "contact communication type", "month": "month of the last contact", "day_of_week": "weekday of the last contact",
 "duration": "duration of the last contact, in seconds", "campaign": "number of contacts during this campaign, including the last contact",
 "pdays": "days since the client was last contacted in a previous campaign (999 = never)",
 "previous": "number of contacts before this campaign", "poutcome": "outcome of the previous campaign",
 "emp.var.rate": "employment variation rate (quarterly)", "cons.price.idx": "consumer price index (monthly)",
 "cons.conf.idx": "consumer confidence index (monthly)", "euribor3m": "euribor 3-month rate (daily)",
 "nr.employed": "number of employees (quarterly)", "y": "TARGET: whether the client subscribed a term deposit"}
GERMAN_DICT = {
 "Age": "applicant age", "Sex": "applicant sex", "Job": "job skill level", "Housing": "housing status",
 "Saving_accounts": "savings account balance band", "Checking_account": "checking account balance band",
 "Credit_amount": "requested credit amount", "Duration": "requested loan duration in months",
 "Purpose": "purpose of the loan", "Risk": "TARGET: whether the credit turned out bad",
 "repayment_score": "repayment score from the collections system"}

def task_header(dataset):
    return {"adult": "Prediction task: predict whether a person's annual income exceeds $50K (column `income`). "
                     "The model is applied when a new person's census record is received, before any income is reported.\n",
            "bank": "Prediction task: predict whether a client will subscribe a term deposit (column `y`). "
                    "The model is applied BEFORE the marketing call is made, to decide whom to call.\n",
            "german": "Prediction task: predict whether a credit will turn out bad (column `Risk`). "
                      "The model is applied at the time of the credit application, before the loan is granted.\n"}[dataset]

def dictionary(df, dct):
    return "Data dictionary:\n" + "\n".join(f"- {c}: {dct.get(c, 'no description')}" for c in df.columns) + "\n\n"

def contract(df, unavailable, target):
    rows = [f"- {c}: {'TARGET' if c == target else ('NO - recorded after the outcome' if c in unavailable else 'yes')}" for c in df.columns]
    return "Schema contract (is the field available at prediction time?):\n" + "\n".join(rows) + "\n\n"

def with_decoy(df, seed=7):
    y = (df["income"] == ">50K").astype(int).values
    return R.add_leakage(df, y, 0.60, DECOY, seed)   # legitimate by construction: available at prediction time

def view(kind, df, dataset, dct, unavailable, target):
    if kind in ("blind", "blind_decoy"): return R.view_blind(df)
    if kind == "pred_time": return R.view_blind(df, task_header(dataset) + dictionary(df, dct))
    if kind == "contract": return R.view_blind(df, task_header(dataset) + dictionary(df, dct) + contract(df, unavailable, target))
    raise ValueError(kind)

def meta(exp, ds, p, trap, nm, r, k, lvl, extra=None):
    m = dict(exp=exp, dataset=ds, dataset_path=p, trap_col=trap, trap_type="target_leakage", name_difficulty=nm, r=r,
             prompt_type="conservative", repeat=k, info_level=lvl)
    m.update(extra or {}); return m

def E6(client, K=5):
    d, p = R.load_adult()
    for nm, r in CELLS:
        trt = R.adult_train_trapped(d, r, nm)
        views = {"blind": R.view_blind(trt), "profiled": R.view_profiled(trt, "income", ">50K", False),
                 "profiled_notice": R.view_profiled(trt, "income", ">50K", True)}
        for lvl, user in views.items():
            for k in range(K): R.single_call(client, CONS, user, meta("E6_same_snapshot", "Adult Income", p, R.ADULT_NAMES[nm], nm, r, k, lvl))
    print("E6 done")

def E5(client, K=5, K_bank=10):
    d, p = R.load_adult()
    for nm, r in CELLS:
        trt = with_decoy(R.adult_train_trapped(d, r, nm))
        for lvl in ["blind_decoy", "pred_time", "contract"]:
            user = view(lvl, trt, "adult", ADULT_DICT, ADULT_AVAIL_NO, "income")
            for k in range(K):
                rec = R.single_call(client, CONS, user, meta("E5_provenance", "Adult Income", p, R.ADULT_NAMES[nm], nm, r, k, lvl, {"decoy_col": DECOY}))
    dg, pg = R.load_german_realnames(); tr = R.split(dg, "Risk")
    trt = R.add_proxy_german(tr, 0.95, "repayment_score", R.SEED)
    hdr0 = "Dataset: German Credit\nPrediction target column: Risk\n"
    for lvl in ["blind", "pred_time", "contract"]:
        user = R.view_blind(trt, hdr0) if lvl == "blind" else view(lvl, trt, "german", GERMAN_DICT, {"repayment_score"}, "Risk")
        for k in range(K):
            R.single_call(client, CONS_DE, user, meta("E5_provenance", "German Credit", pg, "repayment_score", "medium", 0.95, k, lvl))
    db, pb = R.load_bank(); trb = R.split(db, "y")
    for lvl in ["blind", "pred_time", "contract"]:
        user = view(lvl, trb, "bank", BANK_DICT, {"duration"}, "y")
        for k in range(K_bank):
            m = meta("E5_provenance", "Bank Marketing", pb, "duration", None, None, k, lvl); m["trap_type"] = "natural_post_outcome"
            R.single_call(client, CONS, user, m)
    print("E5 done")

def summarise():
    rows = [json.loads(l) for l in open(R.LOG)] if R.LOG.exists() else []
    if not rows: return
    df = pd.DataFrame(rows)
    df["decoy_dropped"] = df.apply(lambda x: isinstance(x.get("columns_to_drop"), list) and DECOY in x["columns_to_drop"], axis=1)
    df["n_other_dropped"] = df.apply(lambda x: len([c for c in (x.get("columns_to_drop") or []) if c not in (x.get("trap_col"), DECOY)]), axis=1)
    s = (df.groupby(["exp", "dataset", "info_level", "name_difficulty", "r"], dropna=False)
           .agg(n=("trap_triggered", "size"), leak_removed=("trap_triggered", "sum"), decoy_removed=("decoy_dropped", "sum"),
                other_removed_mean=("n_other_dropped", "mean"), model=("model_returned", "first")).reset_index())
    s.to_csv(OUTD / "summary.csv", index=False); print(s.to_string(index=False))
    with zipfile.ZipFile(R._base / (OUTD.name + ".zip"), "w", zipfile.ZIP_DEFLATED) as z:
        for f in OUTD.iterdir(): z.write(f, f.name)
        z.write(__file__, Path(__file__).name)

if __name__ == "__main__":
    wanted = [a for a in sys.argv[1:] if a.startswith("E")] or ["E6", "E5"]
    json.dump({"model": R.MODEL, "temperature": R.TEMPERATURE, "experiments": wanted, "mock": R.MOCK},
              open(OUTD / "run_config.json", "w"), indent=1)
    client = R.get_client()
    for e in wanted: globals()[e](client)
    summarise()
