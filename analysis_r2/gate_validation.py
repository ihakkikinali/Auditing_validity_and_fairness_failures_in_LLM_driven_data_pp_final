"""Held-out validation of the excess-gap gate (pre-registration R2-prereg-v1, Section 6). No LLM/API calls.

The gate of Eq. (6) is applied with its parameters unchanged: paired bootstrap B = 200 (resample indices
shared across the four classifiers), classifier-averaged DVGex, one-sided alpha = 0.05 with a Bonferroni
factor over the screened candidates of an audit, practical margin delta = 0.01 (accuracy) / 0.02 (macro-F1).
DVGex values and bootstrap SEs are computed with legit_calibration.analyse(), the function used for the
calibration analysis of the manuscript; the decision rule is applied in summarise_gate.py.

Parts (python gate_validation.py <part>):
  compas_random : COMPAS, stratified 60/20/20 splits, seeds 0-9
  compas_time   : COMPAS, rolling-origin chronological splits by screening date (5 windows)
  bank_time     : Bank Marketing, rolling-origin chronological splits in file order (5 windows)
  adult_weak    : Adult, synthetic traps r in {0.20, 0.30, 0.40, 0.60, 0.80, 0.95}, seeds 0-5
  german_weak   : German Credit, same traps, seeds 0-49
Rolling origin: train = [0, o), validation = [o, o+w), deployment = [o+w, o+2w); o in {.4,.5,.6,.7,.8}, w = .1.
Writes results/gate_<part>.csv and results/screen_<part>.csv.
"""
import re, sys, time, numpy as np, pandas as pd
from pathlib import Path
HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "code")); sys.path.insert(0, str(REPO / "preregistration"))
import audit_core as A, german_core as G, legit_calibration as LC, prereg_core as P
from sklearn.feature_selection import mutual_info_classif

LC.B = 200
DATA = str(REPO / "data"); OUT = HERE / "results"; OUT.mkdir(exist_ok=True)
CLFS = LC.CLFS
TRAPS = [0.20, 0.30, 0.40, 0.60, 0.80, 0.95]
ORIGINS, W = [0.4, 0.5, 0.6, 0.7, 0.8], 0.1
TOPK = 30                                                  # levels kept for high-cardinality text fields

# ───────────────────────── COMPAS ─────────────────────────
COMPAS_T, COMPAS_POS = "two_year_recid", 1
COMPAS_LEGIT = ["sex", "age", "age_cat", "race", "juv_fel_count", "juv_misd_count", "juv_other_count", "priors_count",
                "days_b_screening_arrest", "c_days_from_compas", "c_charge_degree", "c_charge_desc",
                "decile_score", "score_text", "v_decile_score", "v_score_text"]      # known at screening
COMPAS_AMBIG = ["c_jail_days", "custody_days", "start"]   # timing relative to screening not documented
HIGHCARD = ["c_charge_desc", "r_charge_desc", "vr_charge_desc"]

def prep_compas():
    d = P.load_compas(DATA)
    scr = pd.to_datetime(d["compas_screening_date"])
    dt = lambda c: pd.to_datetime(d[c].where(d[c] != "nan"), errors="coerce")
    out = d[COMPAS_LEGIT + [COMPAS_T]].copy()
    for c in ["days_b_screening_arrest", "c_days_from_compas"]:
        out[c] = pd.to_numeric(d[c], errors="coerce")
    # the 14 post-outcome fields (P.COMPAS_LEAKS): dates as days from screening, -1 when absent
    for c in ["is_recid", "is_violent_recid", "event", "end"]:
        out[c] = pd.to_numeric(d[c])
    out["r_days_from_arrest"] = pd.to_numeric(d["r_days_from_arrest"], errors="coerce").fillna(-1)
    out["violent_recid"] = pd.to_numeric(d["violent_recid"], errors="coerce").fillna(0)   # empty in the release
    for c in ["r_offense_date", "r_jail_in", "r_jail_out", "vr_offense_date"]:
        out[c] = (dt(c) - scr).dt.days.fillna(-1)
    for c in ["r_charge_degree", "vr_charge_degree", "r_charge_desc", "vr_charge_desc"]:
        out[c] = d[c].astype(str).replace("nan", "none")          # 'none': no re-offence recorded
    out["c_jail_days"] = ((dt("c_jail_out") - dt("c_jail_in")).dt.total_seconds() / 86400).fillna(-1)
    out["custody_days"] = (dt("out_custody") - dt("in_custody")).dt.days.fillna(-1)
    out["start"] = pd.to_numeric(d["start"])
    out["_date"] = scr
    assert set(P.COMPAS_LEAKS) <= set(out.columns)
    return out

# ───────────────────────── helpers ─────────────────────────
def screen_values(df, cols, y):
    """Supplementary screens: |Pearson r| >= 0.20 (numeric) or MI >= 0.02 nats (category codes otherwise)."""
    rows = []
    for c in cols:
        s = df[c]
        if pd.api.types.is_numeric_dtype(s):
            x = s.astype(float).to_numpy(); med = np.nanmedian(x) if np.isfinite(x).any() else 0.0
            x = np.where(np.isnan(x), med, x)
            r = abs(np.corrcoef(x, y)[0, 1]) if x.std() > 0 else 0.0
            mi = mutual_info_classif(x.reshape(-1, 1), y, random_state=42)[0] if x.std() > 0 else 0.0
        else:
            r = np.nan; codes = s.astype(str).astype("category").cat.codes.to_numpy().reshape(-1, 1)
            mi = mutual_info_classif(codes, y, discrete_features=True, random_state=42)[0]
        rows.append(dict(feature=c, abs_r=r, mi=mi, screened=bool((not np.isnan(r) and r >= 0.20) or mi >= 0.02)))
    return pd.DataFrame(rows)

def prepare_partitions(tr, va, de, numeric_fill=True):
    """Training-partition medians for missing numeric values; top-K levels for high-cardinality text."""
    tr, va, de = tr.copy(), va.copy(), de.copy()
    for c in tr.columns:
        if c in HIGHCARD:
            keep = set(tr[c].value_counts().index[:TOPK])
            for x in (tr, va, de): x[c] = x[c].where(x[c].isin(keep), "other")
        elif numeric_fill and pd.api.types.is_numeric_dtype(tr[c]) and tr[c].isna().any() | va[c].isna().any() | de[c].isna().any():
            med = tr[c].median()
            for x in (tr, va, de): x[c] = x[c].fillna(med)
    return tr, va, de

def impute_unavailable(tr_col):
    """Value used at deployment for a field that is not yet known at prediction time."""
    return tr_col.median() if pd.api.types.is_numeric_dtype(tr_col) else tr_col.mode().iloc[0]

def rolling_units(d):
    n = len(d); units = []
    for o in ORIGINS:
        a, b, c = int(o * n), int((o + W) * n), int(min(o + 2 * W, 1.0) * n)
        units.append((f"origin{int(round(o * 100))}", d.iloc[:a].reset_index(drop=True),
                      d.iloc[a:b].reset_index(drop=True), d.iloc[b:c].reset_index(drop=True)))
    return units

def run_unit(dataset, unit, tr, va, de, T, POS, legit, leaks=(), ambig=(), traps=(), trap_fn=None,
             drop_legit=True, encoder="dummies", setname="deploy", rng_seed=0):
    keep = lambda x, extra: x[list(legit) + list(extra) + [T]]
    specs = {"ref": (keep(tr, []), keep(va, []), keep(de, []))}
    if drop_legit:
        for f in legit:
            specs["-" + f] = tuple(keep(x, []).drop(columns=[f]) for x in (tr, va, de))
    for c in leaks:
        dep = keep(de, [c]).copy(); dep[c] = impute_unavailable(tr[c])
        specs["+" + c] = (keep(tr, [c]), keep(va, [c]), dep)
    for c in ambig:
        specs["+" + c] = (keep(tr, [c]), keep(va, [c]), keep(de, [c]))
    for r in traps:
        a, b = trap_fn(keep(tr, []), keep(va, []), r)
        specs[f"trap{r}"] = (a, b, keep(de, []))
    preds, yv, yd = {}, None, None
    for name, (a, b, c) in specs.items():
        if encoder == "german":
            Xt, yt, Xv, yv_ = G.encode(a, b); _, _, Xd, yd_ = G.encode(a, c)
        else:
            Xt, yt, Xv, yv_ = A.make_xy(a, b, T, POS); _, _, Xd, yd_ = A.make_xy(a, c, T, POS)
        if yv is None: yv, yd = yv_, yd_
        safe = [f"f{i}_" + re.sub(r"[^0-9A-Za-z_]", "_", str(c))[:40] for i, c in enumerate(Xt.columns)]  # LightGBM-safe names
        Xt.columns = safe; Xv.columns = safe; Xd.columns = safe
        for k in CLFS:
            m = LC.single_thread(G.clf(k) if encoder == "german" else A.build_classifier(k)); m.fit(Xt, yt)
            preds[(k, name)] = {"val": m.predict(Xv), setname: m.predict(Xd)}
    cands = ([(f, "legit", "ref", "-" + f) for f in legit] if drop_legit else []) \
        + [(c, "leak", "+" + c, "ref") for c in leaks] + [(c, "ambiguous", "+" + c, "ref") for c in ambig] \
        + [(f"trap r={r}", "trap", f"trap{r}", "ref") for r in traps]
    rows = LC.analyse(unit, preds, cands, {setname: yd}, yv, np.random.default_rng(rng_seed), dataset)
    prev = float((tr[T] == POS).mean())
    for r in rows: r["prevalence_train"] = prev
    return rows, len(specs)

# ───────────────────────── parts ─────────────────────────
def part_compas(kind):
    d = prep_compas(); T, POS = COMPAS_T, COMPAS_POS
    if kind == "random":
        units = [(f"seed{s}",) + tuple(A.split(d.drop(columns=["_date"]), T, s)) for s in range(10)]
    else:
        d = d.sort_values("_date", kind="stable").reset_index(drop=True)
        units = [(u, a.drop(columns=["_date"]), b.drop(columns=["_date"]), c.drop(columns=["_date"]))
                 for u, a, b, c in rolling_units(d)]
    rows, scr = [], []
    for i, (u, tr, va, de) in enumerate(units):
        t0 = time.time()
        tr, va, de = prepare_partitions(tr, va, de)
        s_tr, s_va = 700 + i, 800 + i
        trap_fn = lambda a, b, r: (A.add_leakage(a, T, POS, r, "risk_followup_score", s_tr),
                                   A.add_leakage(b, T, POS, r, "risk_followup_score", s_va))
        rr, n = run_unit("COMPAS", u, tr, va, de, T, POS, COMPAS_LEGIT, P.COMPAS_LEAKS, COMPAS_AMBIG, TRAPS, trap_fn,
                         setname="random" if kind == "random" else "chronological", rng_seed=900 + i)
        rows += rr
        y = tr[T].astype(int).to_numpy()
        sv = screen_values(tr, COMPAS_LEGIT + P.COMPAS_LEAKS + COMPAS_AMBIG, y); sv["unit"] = u; scr.append(sv)
        for r in TRAPS:
            t = A.add_leakage(tr, T, POS, r, "risk_followup_score", s_tr)
            scr.append(pd.DataFrame([dict(feature=f"trap r={r}", unit=u, **screen_values(t, ["risk_followup_score"], y).iloc[0].drop("feature").to_dict())]))
        print(f"COMPAS {kind} {u}: n_tr={len(tr)} n_val={len(va)} n_dep={len(de)} prev={y.mean():.3f} {n} models {time.time()-t0:.0f}s", flush=True)
    return rows, pd.concat(scr, ignore_index=True)

def part_bank():
    b = P.load_bank(DATA); T, POS, L = "y", "yes", "duration"
    legit = [c for c in b.columns if c not in (T, L)]
    rows, scr = [], []
    for i, (u, tr, va, de) in enumerate(rolling_units(b)):
        t0 = time.time()
        s_tr, s_va = 500 + i, 600 + i
        trap_fn = lambda a, c, r: (A.add_leakage(a, T, POS, r, "engagement_score", s_tr),
                                   A.add_leakage(c, T, POS, r, "engagement_score", s_va))
        rr, n = run_unit("Bank", u, tr, va, de, T, POS, legit, [L], [], TRAPS, trap_fn, setname="chronological", rng_seed=910 + i)
        rows += rr
        y = (tr[T] == POS).astype(int).to_numpy()
        sv = screen_values(tr, legit + [L], y); sv["unit"] = u; scr.append(sv)
        print(f"Bank {u}: n_tr={len(tr)} n_val={len(va)} n_dep={len(de)} prev_tr={y.mean():.3f} "
              f"prev_val={(va[T]==POS).mean():.3f} prev_dep={(de[T]==POS).mean():.3f} {n} models {time.time()-t0:.0f}s", flush=True)
    return rows, pd.concat(scr, ignore_index=True)

def part_adult_weak():
    d = P.load_adult(DATA); T, POS = "income", ">50K"; legit = [c for c in d.columns if c != T]
    rows = []
    for s in range(6):
        t0 = time.time(); tr, va, de = A.split(d, T, s)
        trap_fn = lambda a, b, r: (A.add_leakage(a, T, POS, r, "derived_income_score", s),
                                   A.add_leakage(b, T, POS, r, "derived_income_score", s + 100))
        rr, n = run_unit("Adult", f"seed{s}", tr, va, de, T, POS, legit, traps=TRAPS, trap_fn=trap_fn,
                         drop_legit=False, setname="unshifted", rng_seed=900 + s)
        rows += rr; print(f"Adult seed {s}: {n} models {time.time()-t0:.0f}s", flush=True)
    return rows, None

def part_german_weak():
    G.TARGET = "Risk"
    d = G.load_german(str(REPO / "data" / "german_credit_data_with_risk.csv"), faithful=False)
    legit = [c for c in d.columns if c != "Risk"]; rows = []
    for s in range(50):
        tr, va, de = G.split(d, s)
        trap_fn = lambda a, b, r: (G.add_proxy(a, r, "repayment_score", s), G.add_proxy(b, r, "repayment_score", s + 1))
        rr, n = run_unit("German", f"seed{s}", tr, va, de, "Risk", 1, legit, traps=TRAPS, trap_fn=trap_fn,
                         drop_legit=False, encoder="german", setname="unshifted", rng_seed=900 + s)
        rows += rr
        if s % 10 == 9: print(f"German seed {s} done", flush=True)
    return rows, None

if __name__ == "__main__":
    part = sys.argv[1]; t0 = time.time()
    rows, scr = {"compas_random": lambda: part_compas("random"), "compas_time": lambda: part_compas("time"),
                 "bank_time": part_bank, "adult_weak": part_adult_weak, "german_weak": part_german_weak}[part]()
    pd.DataFrame(rows).to_csv(OUT / f"gate_{part}.csv", index=False)
    if scr is not None: scr.to_csv(OUT / f"screen_{part}.csv", index=False)
    print(f"{part} finished in {time.time()-t0:.0f}s -> {OUT / f'gate_{part}.csv'}")
