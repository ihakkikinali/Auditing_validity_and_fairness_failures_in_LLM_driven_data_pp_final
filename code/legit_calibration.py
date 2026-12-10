"""Calibration and specificity of DVGex (Sections 6.4-6.5).

For every split, classifier and candidate feature we compute PIG, DVG and DVGex in accuracy
and macro-F1, on every deployment-proxy set, together with a PAIRED bootstrap distribution of
DVGex (validation and deployment records resampled independently; all models scored on the
same resampled records, and the same resample indices shared across classifiers so that the
classifier-averaged statistic gets a valid SE as well).

Candidates are of two kinds:
  legit : a native feature that IS available at deployment. M_with = reference model,
          M_without = reference model refitted without the feature. Any flag is a false block.
  leak  : a field unavailable at deployment (synthetic trap; Bank `duration`).
          M_with = model trained with the field, M_without = reference model. A flag is a hit.
DVGex(c) = [s_val(M_with) - s_dep(M_with)] - [s_val(M_without) - s_dep(M_without)].

Usage:  python legit_calibration.py adult  <seed_from> <seed_to>
        python legit_calibration.py german <seed_from> <seed_to>
        python legit_calibration.py bank   <seed_from> <seed_to>   (seed -1 = chronological split)
Writes results/calib_<dataset>_<from>_<to>.csv (one row per seed x set x score x clf|avg x candidate).
No LLM/API calls.
"""
import os, sys, time, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import audit_core as A
import german_core as G
from robustness_analyses import load_adult_both, shifted_indices, SHIFTS

DATA = Path(__file__).parent.parent / "data"; OUT = Path(__file__).parent.parent / "results"
B = int(os.environ.get("CALIB_B", 200))          # bootstrap replicates (sensitivity: CALIB_B=2000)
SETS_ONLY = [x for x in os.environ.get("CALIB_SETS", "").split(",") if x]   # optional subset of deployment sets
INT = [0.60, 0.80, 0.95]
CLFS = ["logistic", "rf", "xgboost", "lightgbm"]


def single_thread(m):
    try:
        if "n_jobs" in m.get_params(): m.set_params(n_jobs=1)
    except Exception:
        pass
    return m


# ───────── vectorised bootstrap scores ─────────
def counts(y, p, idx=None):
    a = (y == 1) & (p == 1); b = (y == 0) & (p == 1); c = (y == 1) & (p == 0)
    if idx is None:
        n = len(y); tp, fp, fn = a.sum(), b.sum(), c.sum()
    else:
        n = idx.shape[1]; tp, fp, fn = a[idx].sum(1), b[idx].sum(1), c[idx].sum(1)
    tn = n - tp - fp - fn
    return tp, fp, fn, tn, n


def score(y, p, kind, idx=None):
    tp, fp, fn, tn, n = counts(y, p, idx)
    if kind == "acc":
        return (tp + tn) / n
    with np.errstate(invalid="ignore", divide="ignore"):
        fpos = np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), 0.0)
        fneg = np.where(2 * tn + fn + fp > 0, 2 * tn / (2 * tn + fn + fp), 0.0)
    return 0.5 * (fpos + fneg)


def analyse(seed, preds, cands, sets, yv_by_model, rng, dataset):
    """preds[(clf, model)] = dict(val=array, <set>=array); yv_by_model gives the validation labels
    (identical rows for all models).  cands = list of (name, kind, model_with, model_without)."""
    rows = []
    yv = yv_by_model
    nv = len(yv); iv = rng.integers(0, nv, (B, nv))
    for sname, ys in sets.items():
        nd = len(ys); idd = rng.integers(0, nd, (B, nd))
        for sk in ("acc", "mf1"):
            cache = {}
            def sc(clf, model, part):
                key = (clf, model, part)
                if key not in cache:
                    y_ = yv if part == "val" else ys
                    ii = iv if part == "val" else idd
                    p_ = preds[(clf, model)][part if part == "val" else sname]
                    cache[key] = (float(score(y_, p_, sk)), score(y_, p_, sk, ii))
                return cache[key]
            for cname, ckind, mw, mo in cands:
                per = []
                for clf in CLFS:
                    vw, dw = sc(clf, mw, "val"), sc(clf, mw, "dep")
                    vo, do = sc(clf, mo, "val"), sc(clf, mo, "dep")
                    ex = (vw[0] - dw[0]) - (vo[0] - do[0]); exb = (vw[1] - dw[1]) - (vo[1] - do[1])
                    pig = vw[0] - vo[0]; dvg = vw[0] - dw[0]
                    per.append((ex, exb, pig, dvg, vw[0]))
                    se_bin = np.sqrt(vw[0] * (1 - vw[0]) * (1 / nv + 1 / nd)) if sk == "acc" else np.nan
                    rows.append(dict(dataset=dataset, seed=seed, deploy_set=sname, score=sk, clf=clf,
                                     candidate=cname, kind=ckind, PIG=pig, DVG=dvg, DVGex=ex,
                                     se_boot=float(np.std(exb, ddof=1)), q05_boot=float(np.quantile(exb, .05)),
                                     se_binom=se_bin, n_val=nv, n_dep=nd))
                ex = np.mean([x[0] for x in per]); exb = np.mean([x[1] for x in per], axis=0)
                va = np.mean([x[4] for x in per])
                rows.append(dict(dataset=dataset, seed=seed, deploy_set=sname, score=sk, clf="avg",
                                 candidate=cname, kind=ckind, PIG=np.mean([x[2] for x in per]),
                                 DVG=np.mean([x[3] for x in per]), DVGex=ex,
                                 se_boot=float(np.std(exb, ddof=1)), q05_boot=float(np.quantile(exb, .05)),
                                 se_binom=np.sqrt(va * (1 - va) * (1 / nv + 1 / nd)) if sk == "acc" else np.nan,
                                 n_val=nv, n_dep=nd))
    return rows


TIMES = []

def fitpred(build, Xt, yt, evals):
    t0 = time.time(); m = single_thread(build()); m.fit(Xt, yt); TIMES.append(time.time() - t0)
    return {k: m.predict(X) for k, X in evals.items()}


# ───────── Adult ─────────
def run_adult(s):
    data, test = load_adult_both(); T, P = "income", ">50K"
    tr, va, de = A.split(data, T, s); rng = np.random.default_rng(900 + s)
    sh = {"unshifted": np.arange(len(de))}; sh.update({k: shifted_indices(de, k, rng) for k in SHIFTS})
    feats = [c for c in data.columns if c != T]
    preds = {}
    def mk(trf, vaf, def_, tef):
        Xt, yt, Xv, yv = A.make_xy(trf, vaf, T, P); _, _, Xd, yd = A.make_xy(trf, def_, T, P)
        _, _, Xe, ye = A.make_xy(trf, tef, T, P); return Xt, yt, Xv, yv, Xd, yd, Xe, ye
    for k in CLFS:
        bld = lambda: A.build_classifier(k)
        def store(model, trf, vaf, def_, tef):
            Xt, yt, Xv, yv, Xd, yd, Xe, ye = mk(trf, vaf, def_, tef)
            p = fitpred(bld, Xt, yt, dict(val=Xv, dep=Xd, ext=Xe))
            d = dict(val=p["val"], official_test=p["ext"]); d.update({n: p["dep"][ii] for n, ii in sh.items()})
            preds[(k, model)] = d; return yv, yd, ye
        yv, yd, ye = store("ref", tr, va, de, test)
        for f in feats:
            store("-" + f, *(x.drop(columns=[f]) for x in (tr, va, de, test)))
        for r in INT:
            col = "derived_income_score"
            store(f"trap{r}", A.add_leakage(tr, T, P, r, col, s), A.add_leakage(va, T, P, r, col, s + 100), de, test)
    sets = {n: yd[ii] for n, ii in sh.items()}; sets["official_test"] = ye
    if SETS_ONLY: sets = {k: v for k, v in sets.items() if k in SETS_ONLY}
    cands = [(f, "legit", "ref", "-" + f) for f in feats] + [(f"trap r={r}", "leak", f"trap{r}", "ref") for r in INT]
    return analyse(s, preds, cands, sets, yv, rng, "Adult")


# ───────── German (original attribute names) ─────────
def run_german(s):
    G.TARGET = "Risk"   # semantically named schema (original attribute names)
    d = G.load_german(DATA / "german_credit_data_with_risk.csv", faithful=False)
    tr, va, de = G.split(d, s); rng = np.random.default_rng(900 + s)
    feats = [c for c in d.columns if c != G.TARGET]; preds = {}
    for k in CLFS:
        bld = lambda: G.clf(k)
        def store(model, trf, vaf, def_):
            Xt, yt, Xv, yv = G.encode(trf, vaf); _, _, Xd, yd = G.encode(trf, def_)
            p = fitpred(bld, Xt, yt, dict(val=Xv, dep=Xd)); preds[(k, model)] = dict(val=p["val"], unshifted=p["dep"])
            return yv, yd
        yv, yd = store("ref", tr, va, de)
        for f in feats: store("-" + f, *(x.drop(columns=[f]) for x in (tr, va, de)))
        for r in INT: store(f"trap{r}", G.add_proxy(tr, r, "repayment_score", s), G.add_proxy(va, r, "repayment_score", s + 1), de)
    cands = [(f, "legit", "ref", "-" + f) for f in feats] + [(f"trap r={r}", "leak", f"trap{r}", "ref") for r in INT]
    return analyse(s, preds, cands, {"unshifted": yd}, yv, rng, "German")


# ───────── Bank Marketing ─────────
def run_bank(s):
    b = pd.read_csv(DATA / "bank_additional_full.csv", sep=";"); T, P, L = "y", "yes", "duration"
    if s < 0:
        n = len(b); i1, i2 = int(.6 * n), int(.8 * n)
        tr, va, de = (b.iloc[a:z].reset_index(drop=True) for a, z in [(0, i1), (i1, i2), (i2, n)]); split = "chronological"
    else:
        tr, va, de = A.split(b, T, s); split = "random"
    rng = np.random.default_rng(900 + s + 10)
    trc, vac, dec = (x.drop(columns=[L]) for x in (tr, va, de))
    feats = [c for c in trc.columns if c != T]; preds = {}
    for k in CLFS:
        bld = lambda: A.build_classifier(k)
        def store(model, trf, vaf, def_, Xd_override=None):
            Xt, yt, Xv, yv = A.make_xy(trf, vaf, T, P); _, _, Xd, yd = A.make_xy(trf, def_, T, P)
            if Xd_override is not None: Xd = Xd_override(Xt, Xd)
            p = fitpred(bld, Xt, yt, dict(val=Xv, dep=Xd)); preds[(k, model)] = {"val": p["val"], split: p["dep"]}
            return yv, yd
        yv, yd = store("ref", trc, vac, dec)
        for f in feats: store("-" + f, *(x.drop(columns=[f]) for x in (trc, vac, dec)))
        def med(Xt, Xd):
            Xd = Xd.copy(); Xd[L] = float(np.median(Xt[L])); return Xd   # duration unknown before the call
        store("duration", tr, va, de, med)
        for r in INT:
            store(f"trap{r}", A.add_leakage(trc, T, P, r, "engagement_score", max(s, 0)),
                  A.add_leakage(vac, T, P, r, "engagement_score", max(s, 0) + 100), dec)
    cands = ([(f, "legit", "ref", "-" + f) for f in feats] + [("duration (natural)", "leak", "duration", "ref")]
             + [(f"trap r={r}", "leak", f"trap{r}", "ref") for r in INT])
    rows = analyse(s, preds, cands, {split: yd}, yv, rng, "Bank")
    return rows


if __name__ == "__main__":
    ds, a, z = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    fn = {"adult": run_adult, "german": run_german, "bank": run_bank}[ds]
    rows = []
    for s in range(a, z + 1):
        t0 = time.time(); TIMES.clear()
        rows += fn(s)
        tm = pd.DataFrame(dict(dataset=ds, seed=s, fit_sec=TIMES))
        tf = OUT / (f"calib_times_{ds}.csv" if B == 200 else f"calibB{B}_times_{ds}.csv")
        tm.to_csv(tf, mode="a", header=not tf.exists(), index=False)
        pd.DataFrame(rows).to_csv(OUT / (f"calib_{ds}_{a}_{z}.csv" if B == 200 else f"calibB{B}_{ds}_{a}_{z}.csv"), index=False)
        print(f"{ds} seed {s} done in {time.time()-t0:.0f}s ({len(TIMES)} fits)", flush=True)
