"""Two further leak types (revision, Reviewer 5 comment on realistic leaks). No LLM/API calls.

  Target-encoding leak (te_*): the mean target of a high-cardinality key, computed on all labelled records
      (training and validation partitions together) *including each record's own label*, as a pipeline does that
      encodes before splitting. Deployment records receive the encoding learned from the labelled records, without
      their own label. The field is computable at prediction time, so a contract that records availability alone
      does not flag it; it is a leak through the way it is computed.
        te_naive    : plain group mean
        te_smoothed : additive smoothing towards the global mean with weight m = 10
      Keys: Adult occupation x education x native.country (1,629 groups); COMPAS c_charge_desc (438 charge
      descriptions, a natural high-cardinality field); Bank Marketing job x education x month x day_of_week.
  Post-event aggregate (pe_count_rr*): the number of events in a window after the reference date, Poisson with mean
      1 for negatives and rr for positives (rate ratio rr in {1.5, 2, 3}); at prediction time the window has not
      elapsed, so deployment records receive the training median, as for the natural post-outcome fields.

Gate: the excess-gap gate with all parameters unchanged (gate_validation.run_unit, legit_calibration.analyse),
on the held-out units of gate_validation.py: COMPAS 10 random splits and 5 rolling windows, Bank Marketing 5 rolling
windows, Adult Income 6 random splits. Each leak is one added candidate: m = screened legitimate features (+ screened
natural leaks) + 1. Score as pre-registered (macro-F1 if training prevalence < 30% or chronological deployment).
Screens / rule cleaner / Deepchecks: on the training (and validation) partitions of the pre-registered study
(prereg_core.split3, split seeds of the protocol).
Usage: python realistic_leaks.py gate | baselines     (then: deepchecks_run.py results/realistic_parts results/realistic)
Writes results/realistic_gate.csv, results/realistic_gate_decisions.csv, results/realistic_baselines.csv.
"""
import sys, json, time, numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import norm
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import gate_validation as GV
from gate_validation import A, P, DATA, OUT, prep_compas, prepare_partitions, rolling_units, run_unit, screen_values

KEYS = {"Adult": ["occupation", "education", "native.country"], "COMPAS": ["c_charge_desc"],
        "Bank": ["job", "education", "month", "day_of_week"]}
RR = [1.5, 2.0, 3.0]; M_SMOOTH = 10
TE = ["te_naive", "te_smoothed"]; PE = [f"pe_count_rr{r:g}" for r in RR]
DELTA = {"acc": 0.01, "mf1": 0.02}; ALPHA = 0.05

def add_realistic(tr, va, de, ds, T, POS, seed):
    """Adds the two target encodings and the post-event counts to copies of the three partitions."""
    tr, va, de = tr.copy(), va.copy(), de.copy()
    key = lambda x: x[KEYS[ds]].astype(str).agg("|".join, axis=1)
    lab = pd.concat([tr, va]); y = (lab[T] == POS).astype(float); k = key(lab)
    g_sum, g_n, mu = y.groupby(k).sum(), y.groupby(k).size(), y.mean()
    for x in (tr, va, de):
        kx = key(x); s = kx.map(g_sum).fillna(0.0).to_numpy(); n = kx.map(g_n).fillna(0).to_numpy()
        x["te_naive"] = np.where(n > 0, s / np.maximum(n, 1), mu)            # own label included for tr/va
        x["te_smoothed"] = (s + M_SMOOTH * mu) / (n + M_SMOOTH)
    rng = np.random.default_rng(10_000 + seed)
    for x in (tr, va):
        yy = (x[T] == POS).to_numpy()
        for r, c in zip(RR, PE):
            x[c] = rng.poisson(np.where(yy, r, 1.0)).astype(float)
    for c in PE: de[c] = 0.0                                               # replaced by the training median in run_unit
    return tr, va, de

def units():
    d = P.load_adult(DATA)
    for s in range(6):
        tr, va, de = A.split(d, "income", s)
        yield "Adult", "adult_random", f"seed{s}", tr, va, de, "income", ">50K", "unshifted", None
    c = prep_compas()
    for s in range(10):
        tr, va, de = A.split(c.drop(columns=["_date"]), GV.COMPAS_T, s)
        yield "COMPAS", "compas_random", f"seed{s}", tr, va, de, GV.COMPAS_T, 1, "random", "compas_random"
    c = c.sort_values("_date", kind="stable").reset_index(drop=True)
    for u, tr, va, de in rolling_units(c):
        yield "COMPAS", "compas_time", u, *(x.drop(columns=["_date"]) for x in (tr, va, de)), GV.COMPAS_T, 1, "chronological", "compas_time"
    b = P.load_bank(DATA)
    for u, tr, va, de in rolling_units(b):
        yield "Bank", "bank_time", u, tr, va, de, "y", "yes", "chronological", "bank_time"

def gate():
    rows, scr = [], []
    for i, (ds, part, u, tr, va, de, T, POS, setname, scr_part) in enumerate(units()):
        t0 = time.time()
        tr, va, de = add_realistic(tr, va, de, ds, T, POS, i)
        if ds == "COMPAS": tr, va, de = prepare_partitions(tr, va, de)
        legit = [c for c in tr.columns if c not in [T] + TE + PE + list(P.COMPAS_LEAKS) + GV.COMPAS_AMBIG + ["duration"]]
        if ds == "COMPAS": legit = GV.COMPAS_LEGIT
        rr, n = run_unit(ds, u, tr, va, de, T, POS, legit, leaks=PE, ambig=TE, drop_legit=False,
                         setname=setname, rng_seed=1900 + i)
        for r in rr: r["part"] = part
        rows += rr
        y = (tr[T] == POS).astype(int).to_numpy()
        sv = screen_values(tr, TE + PE, y); sv["part"] = part; sv["unit"] = u; scr.append(sv)
        print(f"{part} {u}: {n} models {time.time()-t0:.0f}s", flush=True)
    d = pd.DataFrame(rows); d.to_csv(OUT / "realistic_gate.csv", index=False)
    s = pd.concat(scr, ignore_index=True); s.to_csv(OUT / "realistic_screen.csv", index=False)
    decide(d, s)

def decide(d, s):
    d = d[d.clf == "avg"].copy()
    d["primary"] = np.where((d.prevalence_train < 0.30) | (d.deploy_set == "chronological"), "mf1", "acc") == d.score
    old = {p: pd.read_csv(OUT / f"screen_{p}.csv") for p in ["compas_random", "compas_time", "bank_time"]}
    out = []
    for _, r in d.iterrows():
        if r.part in old:
            o = old[r.part][old[r.part].unit == r.seed].set_index("feature").screened
            leaks = list(P.COMPAS_LEAKS) if r.dataset == "COMPAS" else ["duration"]
            legit = GV.COMPAS_LEGIT if r.dataset == "COMPAS" else [c for c in o.index if c != "duration"]
            m = int(sum(bool(o.get(c, False)) for c in legit) + sum(bool(o.get(c, False)) for c in leaks)) + 1
        else:
            m = 11 + 1                                                     # Adult: as in the manuscript
        scr_ok = bool(s[(s.part == r.part) & (s.unit == r.seed) & (s.feature == r.candidate)].screened.iloc[0])
        gate = (r.DVGex > norm.ppf(1 - ALPHA / m) * r.se_boot) and (r.DVGex > DELTA[r.score])
        out.append(dict(part=r.part, dataset=r.dataset, unit=r.seed, score=r.score, primary=r.primary,
                        candidate=r.candidate, m=m, screened=scr_ok, PIG=r.PIG, DVG=r.DVG, DVGex=r.DVGex,
                        se_boot=r.se_boot, gate=gate, blocked=scr_ok and gate))
    x = pd.DataFrame(out); x.to_csv(OUT / "realistic_gate_decisions.csv", index=False)
    p = x[x.primary]
    t = p.groupby(["part", "candidate"]).agg(units=("unit", "nunique"), screened=("screened", "sum"),
                                             blocked=("blocked", "sum"), PIG_med=("PIG", "median"),
                                             DVGex_med=("DVGex", "median")).round(3)
    print(t.to_string()); t.to_csv(OUT / "realistic_gate_summary.csv")

def baselines():
    EXPORT = OUT / "realistic_parts"; EXPORT.mkdir(parents=True, exist_ok=True)
    rows, man = [], []
    for ds, loader, T, POS in [("Adult", P.load_adult, "income", ">50K"), ("COMPAS", P.load_compas, "two_year_recid", 1),
                               ("Bank", P.load_bank, "y", "yes")]:
        d = loader(DATA)
        for j, s in enumerate(P.SPLIT_SEEDS):
            tr, va, de = P.split3(d, T, s)
            tr, va, de = add_realistic(tr, va, de, ds, T, POS, 100 + j)
            y = (tr[T] == POS).astype(int).to_numpy()
            sv = screen_values(tr, TE + PE, y).set_index("feature")
            for c in TE + PE:
                rows.append(dict(dataset=ds, split_seed=s, leak=c, abs_r=sv.abs_r[c], mi=sv.mi[c],
                                 screen=bool(sv.screened[c]), rule_cleaner=bool((sv.abs_r[c] >= 0.50) or (sv.mi[c] >= 0.02))))
            fn = f"{ds.lower()}_{s}"
            keep = [c for c in tr.columns if c not in P.COMPAS_LEAKS] if ds == "COMPAS" else list(tr.columns)
            if ds == "Bank": keep = [c for c in keep if c != "duration"]
            tr[keep].to_csv(EXPORT / f"{fn}_train.csv", index=False); va[keep].to_csv(EXPORT / f"{fn}_val.csv", index=False)
            man.append(dict(block="X", dataset=ds, r=np.nan, split_seed=s, file=fn, target=T, pos=POS, leaks=json.dumps(TE + PE)))
    pd.DataFrame(rows).to_csv(OUT / "realistic_baselines.csv", index=False)
    pd.DataFrame(man).to_csv(EXPORT / "manifest.csv", index=False)
    print(pd.DataFrame(rows).groupby(["dataset", "leak"])[["abs_r", "screen", "rule_cleaner"]].mean().round(2).to_string())

if __name__ == "__main__":
    {"gate": gate, "baselines": baselines}[sys.argv[1]]()
