"""Sensitivity of the DVG^ex gate to the number of bootstrap replicates.
Compares results/calib_* (B=200) with results/calibB2000_* (B=2000) on identical splits, candidates and
classifier fits (point estimates are identical by construction; only the bootstrap SE differs).
Writes results/bootB_sensitivity.csv and prints the summary used in the Supplementary."""
import glob, numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import norm
R = Path(__file__).parent.parent / "results"
Z = norm.ppf(0.95); DELTA = {"acc": 0.01, "mf1": 0.02}
key = ["dataset", "seed", "deploy_set", "score", "clf", "candidate"]
a = pd.concat([pd.read_csv(f) for f in glob.glob(str(R / "calib_*_*_*.csv"))], ignore_index=True)
b = pd.concat([pd.read_csv(f) for f in glob.glob(str(R / "calibB2000_*_*_*.csv"))], ignore_index=True)
m = a.merge(b, on=key, suffixes=("_200", "_2000"))
assert np.allclose(m.DVGex_200, m.DVGex_2000), "point estimates must coincide"
m["ratio"] = m.se_boot_2000 / m.se_boot_200
for B in ("200", "2000"):
    m[f"g_{B}"] = m[f"DVGex_{B}"] > Z * m[f"se_boot_{B}"]
    m[f"gd_{B}"] = m[f"g_{B}"] & (m[f"DVGex_{B}"] > m.score.map(DELTA))
rows = []
for (ds, clf_avg), g in m.groupby(["dataset", m.clf == "avg"]):
    rows.append(dict(dataset=ds, level="classifier-averaged" if clf_avg else "per classifier", n_tests=len(g),
                     se_ratio_median=g.ratio.median(), se_ratio_p05=g.ratio.quantile(.05), se_ratio_p95=g.ratio.quantile(.95),
                     agree_significance_only=(g.g_200 == g.g_2000).mean(), agree_gate_with_delta=(g.gd_200 == g.gd_2000).mean(),
                     changed_gate_with_delta=int((g.gd_200 != g.gd_2000).sum())))
out = pd.DataFrame(rows); out.to_csv(R / "bootB_sensitivity.csv", index=False)
pd.set_option("display.width", 200); print(out.round(4).to_string(index=False))
avg = m[m.clf == "avg"]
print("classifier-averaged, all datasets: tests", len(avg), "| gate (+delta) decisions changed:", int((avg.gd_200 != avg.gd_2000).sum()),
      "| significance-only changed:", int((avg.g_200 != avg.g_2000).sum()), "| median SE ratio %.3f" % avg.ratio.median())
