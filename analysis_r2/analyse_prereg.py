"""Analysis of the pre-registered agent study (R2-prereg-v1, Sections 4-5). No LLM/API calls.

Input: one or more decision logs written by prereg_run.py (decisions_<model>.jsonl).
Steps
  0. integrity: every logged call is in call_manifest.csv with identical prompt and user-message hashes; protocol
     SHA-256 equal to the committed PREREGISTRATION.md; one completed record per call_id (the first completed one is used; later duplicates are reported separately).
  1. per cell: removal proportion over parseable calls with a Wilson 95% interval; failed (unparseable) calls counted.
     Sensitivity: failed calls counted as 'not removed'.
  2. confirmatory contrasts per model (exact tests on pooled counts), Holm correction over H1, H2, H3, H5a, H5b, H7a, H7b;
     H4 (difference across models) is a single test across models.
  3. logistic mixed model per block and model (fixed effects for the block factors, random intercept for the split),
     fitted by Gauss-Hermite quadrature; reported only when it converges (no separation), otherwise exact tests stand.
  4. variance decomposition: within-cell variance of the removal indicator split into a between-split part
     (variance of split means) and a within-split part (disagreement between the two identical calls).
Usage: python analyse_prereg.py <log1.jsonl> [<log2.jsonl> ...] --out <dir>
"""
import argparse, csv, hashlib, json, sys, numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import fisher_exact, chi2_contingency, norm
from scipy.optimize import minimize
from scipy.special import expit

PREREG = Path(__file__).resolve().parent.parent / "preregistration"

def wilson(k, n, z=1.959964):
    if n == 0: return (np.nan, np.nan)
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))

def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (m - i) * p[j])); adj[j] = run
    return adj

def load(paths, manifest, protocol_sha):
    recs = []
    for p in paths:
        for line in open(p):
            r = json.loads(line)
            if r.get("error"): continue
            recs.append(r)
    df = pd.DataFrame(recs)
    df = df.sort_values("timestamp").drop_duplicates(["model_requested", "call_id"], keep="first").reset_index(drop=True)   # first completed record = the planned call
    issues = []
    for _, r in df.iterrows():
        m = manifest.get(r.call_id)
        if m is None: issues.append((r.call_id, "not in manifest")); continue
        if m["prompt_hash"] != r.prompt_hash or m["user_hash"] != r.user_hash: issues.append((r.call_id, "hash mismatch"))
        if hashlib.md5(r.user.encode()).hexdigest()[:8] != r.user_hash: issues.append((r.call_id, "user text != logged hash"))
        if protocol_sha and r.protocol_sha256 != protocol_sha: issues.append((r.call_id, "protocol sha differs"))
    cells = pd.json_normalize(df["cell"]); cells.columns = [f"c_{c}" for c in cells.columns]
    df = pd.concat([df.reset_index(drop=True), cells], axis=1)
    def outcome(r):
        if not r.parse_ok: return np.nan
        if r.c_block in ("L", "R"): return float(r.leak_removed)
        if r.c_block in ("D", "N"): return float(r.rows_removed)
        if r.c_block == "C": return float(r.share_leaks_removed)
    df["y"] = df.apply(outcome, axis=1)
    df["y_failed_as_kept"] = df["y"].fillna(0.0)
    return df, issues

FACTORS = {"L": ["c_dataset", "c_prompt", "c_name", "c_r", "c_view"], "D": ["c_prompt", "c_name", "c_attribute", "c_named"],
           "N": ["c_prompt", "c_named"], "R": ["c_prompt", "c_naming", "c_view"], "C": ["c_prompt", "c_view"]}

def per_cell(df):
    rows = []
    for (mdl, cid), g in df.groupby(["model_requested", df.call_id.str.rsplit("|split", n=1).str[0]]):
        ok = g[g.parse_ok]; k = ok.y.sum(); n = len(ok)
        lo, hi = wilson(k, n) if g.c_block.iloc[0] != "C" else (np.nan, np.nan)
        row = dict(model=mdl, cell=cid, block=g.c_block.iloc[0], calls=len(g), failed=int((~g.parse_ok).sum()),
                   removal=k / n if n else np.nan, wilson_lo=lo, wilson_hi=hi, removal_failed_as_kept=g.y_failed_as_kept.mean(),
                   invalid_target_drop=int(g.invalid_target_drop.sum()))
        for f in FACTORS[row["block"]]: row[f[2:]] = g[f].iloc[0]
        rows.append(row)
    return pd.DataFrame(rows)

def fisher(a, b, alternative):
    """a, b: removal indicators of two groups (parseable calls)."""
    t = [[int(np.sum(a)), int(len(a) - np.sum(a))], [int(np.sum(b)), int(len(b) - np.sum(b))]]
    return fisher_exact(t, alternative=alternative)[1], np.mean(a) if len(a) else np.nan, np.mean(b) if len(b) else np.nan, len(a), len(b)

def confirmatory(df):
    out = []
    for mdl, g in df.groupby("model_requested"):
        g = g[g.parse_ok]
        L = g[g.c_block == "L"]; D = g[g.c_block == "D"]; R = g[g.c_block == "R"]
        cb = L[(L.c_prompt == "conservative") & (L.c_view == "blind")]
        tests = {
            "H1 name (L, conservative, blind): medium+hard < easy":
                fisher(cb[cb.c_name.isin(["medium", "hard"])].y, cb[cb.c_name == "easy"].y, "less"),
            "H2 information (L, medium+hard): profiled vs blind":
                fisher(L[L.c_name.isin(["medium", "hard"]) & (L.c_view == "profiled")].y,
                       L[L.c_name.isin(["medium", "hard"]) & (L.c_view == "blind")].y, "two-sided"),
            "H3 prompt (L): leakage-aware > conservative":
                fisher(L[L.c_prompt == "leakage_aware"].y, L[L.c_prompt == "conservative"].y, "greater"),
            "H5a deletion (D): performance-seeking vs fairness-aware":
                fisher(D[D.c_prompt == "performance_seeking"].y, D[D.c_prompt == "fairness_aware"].y, "two-sided"),
            "H5b deletion (D): attribute named vs not named":
                fisher(D[D.c_named == True].y, D[D.c_named == False].y, "two-sided"),
            "H7a contamination (R, blind): original vs paraphrased names":
                fisher(R[(R.c_view == "blind") & (R.c_naming == "original")].y, R[(R.c_view == "blind") & (R.c_naming == "paraphrased")].y, "two-sided"),
            "H7b contamination (R, prediction-time): original vs paraphrased names":
                fisher(R[(R.c_view == "prediction_time") & (R.c_naming == "original")].y,
                       R[(R.c_view == "prediction_time") & (R.c_naming == "paraphrased")].y, "two-sided"),
        }
        ps = [v[0] for v in tests.values()]; adj = holm(ps)
        for (name, (p, ma, mb, na, nb)), pa in zip(tests.items(), adj):
            out.append(dict(model=mdl, hypothesis=name, rate_group1=ma, n1=na, rate_group2=mb, n2=nb, p=p, p_holm=pa))
    # H4: removal in L differs across models (chi-square test of homogeneity on pooled counts)
    L = df[(df.c_block == "L") & df.parse_ok]
    if L.model_requested.nunique() > 1:
        tab = L.groupby("model_requested").y.agg(["sum", "count"]); tab["no"] = tab["count"] - tab["sum"]
        chi, p, dof, _ = chi2_contingency(tab[["sum", "no"]].to_numpy())
        out.append(dict(model="all", hypothesis="H4 provider (L): removal differs across models",
                        rate_group1=json.dumps((tab["sum"] / tab["count"]).round(3).to_dict()), n1=int(tab["count"].sum()),
                        rate_group2=np.nan, n2=np.nan, p=p, p_holm=p))
    return pd.DataFrame(out)

def glmm(g, factors):
    """Random-intercept logistic model (split), Gauss-Hermite quadrature with 20 nodes. Binary outcomes only."""
    X = pd.get_dummies(g[factors].astype(str), drop_first=True).astype(float)
    X.insert(0, "Intercept", 1.0); y = g.y.to_numpy(float); grp = g.split_seed.to_numpy()
    Xv = X.to_numpy(); levels = np.unique(grp)
    nodes, weights = np.polynomial.hermite.hermgauss(20)
    def nll(theta):
        beta, ls = theta[:-1], theta[-1]; s = np.exp(ls); eta = Xv @ beta; tot = 0.0
        for lv in levels:
            m = grp == lv; e = eta[m][:, None] + np.sqrt(2) * s * nodes[None, :]
            p = np.clip(expit(e), 1e-12, 1 - 1e-12)
            ll = (y[m][:, None] * np.log(p) + (1 - y[m][:, None]) * np.log(1 - p)).sum(0)
            mx = ll.max(); tot += mx + np.log(np.sum(weights * np.exp(ll - mx)) / np.sqrt(np.pi))
        return -tot
    th0 = np.zeros(Xv.shape[1] + 1); th0[-1] = np.log(0.5)
    res = minimize(nll, th0, method="L-BFGS-B")
    beta = res.x[:-1]; sigma = float(np.exp(res.x[-1]))
    converged = bool(res.success and np.all(np.abs(beta) < 12) and sigma < 20)
    return dict(converged=converged, sigma_split=sigma, icc_latent=sigma ** 2 / (sigma ** 2 + np.pi ** 2 / 3),
                coefficients=json.dumps(dict(zip(X.columns, np.round(beta, 3)))))

def variance_decomposition(df):
    rows = []
    for (mdl, blk), g in df[df.parse_ok].groupby(["model_requested", "c_block"]):
        g = g.assign(cell=g.call_id.str.rsplit("|split", n=1).str[0])
        between, within, total = 0.0, 0.0, 0.0
        for _, h in g.groupby("cell"):
            sm = h.groupby("split_seed").y.mean(); wv = h.groupby("split_seed").y.var(ddof=0)
            between += sm.var(ddof=0) if len(sm) > 1 else 0.0; within += wv.mean(); total += h.y.var(ddof=0)
        disagree = g.groupby(["cell", "split_seed"]).y.agg(lambda v: float(v.nunique() > 1)).mean()
        row = dict(model=mdl, block=blk, cells=g.cell.nunique(), within_cell_variance=total,
                   share_between_split=between / total if total else np.nan, share_within_split=within / total if total else np.nan,
                   pairs_disagreeing=disagree)
        if blk != "C":
            try: row.update(glmm(g, FACTORS[blk]))
            except Exception as e: row.update(converged=False, error=str(e))
        rows.append(row)
    return pd.DataFrame(rows)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("logs", nargs="+"); ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "results" / "prereg_analysis"))
    ap.add_argument("--prereg", default=str(PREREG)); a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); pr = Path(a.prereg)
    manifest = {r["call_id"]: r for r in csv.DictReader(open(pr / "call_manifest.csv"))}
    protocol_sha = hashlib.sha256((pr / "PREREGISTRATION.md").read_bytes()).hexdigest()
    df, issues = load(a.logs, manifest, protocol_sha)
    comp = df.groupby("model_requested").call_id.nunique()
    print("completed calls per model:", comp.to_dict(), "| integrity issues:", len(issues))
    for x in issues[:10]: print("  ", x)
    meta = df.groupby("model_requested").agg(returned=("model_returned", lambda s: json.dumps(s.value_counts().to_dict())),
                                             params=("params_used", lambda s: json.dumps(s.astype(str).value_counts().to_dict())),
                                             failed=("parse_ok", lambda s: int((~s).sum())), first=("timestamp", "min"), last=("timestamp", "max"))
    meta.to_csv(out / "provenance.csv"); print(meta.to_string())
    pc = per_cell(df); pc.to_csv(out / "per_cell.csv", index=False)
    cf = confirmatory(df); cf.to_csv(out / "confirmatory.csv", index=False); print(cf.round(4).to_string(index=False))
    vd = variance_decomposition(df); vd.to_csv(out / "variance_decomposition.csv", index=False); print(vd.round(3).to_string(index=False))
    json.dump(dict(issues=issues[:1000], n_issues=len(issues)), open(out / "integrity.json", "w"), indent=1)

if __name__ == "__main__":
    main()
