# Pre-registered multi-model agent study (protocol R2-prereg-v1.1)

This folder fixes the design of the revision-stage agent study before any model call is made.

| File | Content |
|---|---|
| `PREREGISTRATION.md` | Models, design, outcomes, hypotheses, analysis plan and deviations policy |
| `prereg_core.py` | Deterministic construction of every agent input (no model calls) and the scoring rules |
| `prereg_run.py` | Runner: one command per model, resumable, logs every call as JSON lines |
| `call_manifest.csv` | The 1,680 calls per model, with the MD5 prefixes of the system prompt and of the user message |

The SHA-256 of `PREREGISTRATION.md` is written into every call record, and each logged user message can be checked against `call_manifest.csv`.

Run (one model per command):

```
python preregistration/prereg_run.py --model openai:gpt-4o-2024-08-06 --data_dir data
python preregistration/prereg_run.py --model anthropic:claude-sonnet-5-5 --data_dir data
python preregistration/prereg_run.py --model openai:gpt-6-luna --data_dir data --mock --limit 20   # dry run, no API
```

`data/compas-scores-two-years.csv` is the ProPublica COMPAS two-year recidivism file (https://github.com/propublica/compas-analysis); personal identifiers are removed by `prereg_core.load_compas()` before any input is built.
