"""Sensitivity of the confirmatory contrasts to the dependence between calls (revision; no LLM/API calls).

The pre-registered exact tests treat every call as an independent observation. Calls are not independent: the two
calls of a cell in one split receive the identical input, and all cells of a split share the same data partition.
This script repeats each contrast at two coarser levels.
  input level : the two identical calls are averaged (unit = cell x split); group labels are permuted among the units
                of the same split (stratified permutation, 20,000 draws; statistic = difference in means), Holm over
                the seven contrasts of a model, as for the pre-registered tests.
  split level : per split, mean of group 1 minus mean of group 2; number of the five splits with the hypothesised sign;
                exact sign-flip test over the 2^5 sign patterns (smallest attainable p: 1/32 one-sided, 2/32 two-sided).
Effect sizes for H4: for block L, the range of marginal removal rates across the levels of each design factor and the
share of the variance of input-level removal explained by each factor (eta squared of its main effect).
Usage: python cluster_sensitivity.py <log1.jsonl> ... --out <dir>
"""
import argparse, json, itertools, numpy as np, pandas as pd
from pathlib import Path
import analyse_prereg as AP

SIDE = {"H1": "less", "H2": "two-sided", "H3": "greater", "H5a": "two-sided", "H5b": "two-sided", "H7a": "two-sided", "H7b": "two-sided"}

def groups(g):
    L = g[g.c_block == "L"]; D = g[g.c_block == "D"]; R = g[g.c_block == "R"]
    cb = L[(L.c_prompt == "conservative") & (L.c_view == "blind")]
    mh = L.c_name.isin(["medium", "hard"])
    return {
        "H1": (cb[cb.c_name.isin(["medium", "hard"])], cb[cb.c_name == "easy"]),
        "H2": (L[mh & (L.c_view == "profiled")], L[mh & (L.c_view == "blind")]),
        "H3": (L[L.c_prompt == "leakage_aware"], L[L.c_prompt == "conservative"]),
        "H5a": (D[D.c_prompt == "performance_seeking"], D[D.c_prompt == "fairness_aware"]),
        "H5b": (D[D.c_named == True], D[D.c_named == False]),
        "H7a": (R[(R.c_view == "blind") & (R.c_naming == "original")], R[(R.c_view == "blind") & (R.c_naming == "paraphrased")]),
        "H7b": (R[(R.c_view == "prediction_time") & (R.c_naming == "original")], R[(R.c_view == "prediction_time") & (R.c_naming == "paraphrased")]),
    }

def units(x):
    """Average the identical calls: one value per cell and split."""
    return x.groupby(["cell_id", "split_seed"]).y.mean().reset_index()

def pval(stat_obs, null, side):
    if side == "greater": return (1 + np.sum(null >= stat_obs - 1e-12)) / (len(null) + 1)
    if side == "less": return (1 + np.sum(null <= stat_obs + 1e-12)) / (len(null) + 1)
    return (1 + np.sum(np.abs(null) >= abs(stat_obs) - 1e-12)) / (len(null) + 1)

def stratified_perm(a, b, side, rng, n=20000):
    u = pd.concat([a.assign(g=1), b.assign(g=0)], ignore_index=True)
    obs = u[u.g == 1].y.mean() - u[u.g == 0].y.mean()
    strata = [s.index.to_numpy() for _, s in u.groupby("split_seed")]
    lab = u.g.to_numpy(); y = u.y.to_numpy(); null = np.empty(n)
    for i in range(n):
        perm = lab.copy()
        for idx in strata: perm[idx] = rng.permutation(lab[idx])
        null[i] = y[perm == 1].mean() - y[perm == 0].mean()
    return obs, pval(obs, null, side)

def sign_flip(d, side):
    d = np.asarray(d, float); obs = d.mean()
    null = np.array([np.mean(d * np.array(s)) for s in itertools.product([1, -1], repeat=len(d))])
    if side == "greater": return float(np.mean(null >= obs - 1e-12))          # exact: the observed pattern is one of 2^5
    if side == "less": return float(np.mean(null <= obs + 1e-12))
    return float(np.mean(np.abs(null) >= abs(obs) - 1e-12))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("logs", nargs="+"); ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "results" / "cluster_sensitivity"))
    ap.add_argument("--prereg", default=str(AP.PREREG)); a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); pr = Path(a.prereg)
    import csv, hashlib
    manifest = {r["call_id"]: r for r in csv.DictReader(open(pr / "call_manifest.csv"))}
    sha = hashlib.sha256((pr / "PREREGISTRATION.md").read_bytes()).hexdigest()
    df, issues = AP.load(a.logs, manifest, sha); assert not issues
    df = df[df.parse_ok].copy(); df["cell_id"] = df.call_id.str.rsplit("|split", n=1).str[0]
    conf = AP.confirmatory(df.assign(parse_ok=True)).set_index(["model", "hypothesis"])
    rng = np.random.default_rng(2026); rows = []
    for mdl, g in df.groupby("model_requested"):
        for h, (ga, gb) in groups(g).items():
            ua, ub = units(ga), units(gb)
            diff, p_in = stratified_perm(ua, ub, SIDE[h], rng)
            ds = []
            for s in sorted(g.split_seed.unique()):
                xa, xb = ua[ua.split_seed == s].y, ub[ub.split_seed == s].y
                ds.append(xa.mean() - xb.mean())
            want = {"greater": 1, "less": -1}.get(SIDE[h], np.sign(diff) if diff != 0 else 1)
            same = int(sum(np.sign(d) == want for d in ds))
            pc = conf.loc[(mdl, next(k for k in conf.loc[mdl].index if k.startswith(h + " ")))]
            rows.append(dict(model=mdl, hypothesis=h, rate1=ga.y.mean(), rate2=gb.y.mean(), diff=diff,
                             p_call=pc.p, p_call_holm=pc.p_holm, units1=len(ua), units2=len(ub), p_input=p_in,
                             split_diffs=json.dumps([round(x, 3) for x in ds]), splits_in_direction=same,
                             p_split=sign_flip(ds, SIDE[h])))
    r = pd.DataFrame(rows)
    r["p_input_holm"] = r.groupby("model").p_input.transform(lambda s: AP.holm(s.to_numpy()))
    r.to_csv(out / "confirmatory_cluster.csv", index=False)
    print(r.round(4).to_string(index=False))
    # effect sizes for H4: block L, all models
    L = df[df.c_block == "L"].copy(); L["model"] = L.model_requested
    U = L.groupby(["model", "cell_id", "split_seed"] + [f"c_{f}" for f in ["dataset", "prompt", "name", "r", "view"]]).y.mean().reset_index()
    tot = U.y.var(ddof=0); eff = []
    for f in ["model", "c_prompt", "c_name", "c_view", "c_r", "c_dataset", "split_seed"]:
        m = U.groupby(f).y.mean(); n = U.groupby(f).size()
        eta = float(((m - U.y.mean()) ** 2 * n).sum() / len(U) / tot)
        eff.append(dict(factor=f.replace("c_", ""), levels=json.dumps({str(k): round(v, 3) for k, v in m.items()}),
                        range=float(m.max() - m.min()), eta2=eta))
    # model differences within the prompt families
    for p, h in U.groupby("c_prompt"):
        m = h.groupby("model").y.mean()
        eff.append(dict(factor=f"model | prompt={p}", levels=json.dumps({k: round(v, 3) for k, v in m.items()}),
                        range=float(m.max() - m.min()), eta2=np.nan))
    e = pd.DataFrame(eff); e.to_csv(out / "h4_effect_sizes.csv", index=False); print(e.round(3).to_string(index=False))

if __name__ == "__main__":
    main()
