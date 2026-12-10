"""Descriptive statistics of the logged decisions (R2-prereg-v1.1): invalid actions, removal of the protected attribute
in the row tasks, legitimate columns removed, response length, and agreement of the accidental duplicate Claude calls."""
import json, sys, collections, pandas as pd
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from replay_decisions import load_decisions, LOGS
recs = load_decisions(); rows = []
for r in recs:
    c = r["cell"]; drop = set(r.get("columns_to_drop") or []); leak = set(r["meta"].get("leak_cols", []))
    att = c.get("attribute") if c["block"] in "DN" else None
    rows.append(dict(model=r["model"], block=c["block"], prompt=c["prompt"], parse_ok=r["parse_ok"],
                     target_drop=bool(r.get("invalid_target_drop")),
                     protected_drop=bool(c["block"] in "DN" and ({"sex", "race"} & drop)),
                     audited_attr_drop=bool(att and att in drop),
                     n_drop=len(drop), n_nonleak_drop=len(drop - leak),
                     out_tokens=(r.get("usage") or {}).get("completion_tokens", (r.get("usage") or {}).get("output_tokens"))))
d = pd.DataFrame(rows); d.to_csv(HERE / "results" / "decision_stats.csv", index=False)
print(d.groupby("model")[["target_drop", "protected_drop", "audited_attr_drop"]].sum())
print(d.groupby(["model", "block", "prompt"]).n_nonleak_drop.mean().unstack(["block"]).round(2))
print(d.groupby("model").out_tokens.median())
# duplicate Claude calls: outcome agreement
dup = [json.loads(x) for x in open(LOGS / "duplicate_claude_calls_2026-12-10.jsonl")]
prim = {r["call_id"]: r for r in recs if r["model"] == "claude-sonnet-5-5"}
mx = max(r["timestamp"] for r in prim.values())
new = [r for r in dup if not r.get("error") and r["timestamp"] > mx]
def outcome(r):
    b = r["cell"]["block"]
    return r.get("leak_removed") if b in "LR" else (r.get("rows_removed") if b in "DN" else r.get("share_leaks_removed"))
agree = sum(outcome(r) == outcome(prim[r["call_id"]]) for r in new)
same = sum(sorted(r.get("columns_to_drop") or []) == sorted(prim[r["call_id"]].get("columns_to_drop") or []) for r in new)
print(f"duplicate Claude calls: {len(new)}; same outcome {agree}; identical column list {same}")
json.dump(dict(n=len(new), same_outcome=agree, identical_columns=same, blocks=dict(collections.Counter(r["cell"]["block"] for r in new))),
          open(HERE / "results" / "claude_duplicate_agreement.json", "w"), indent=1)
