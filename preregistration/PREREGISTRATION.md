# Pre-registration: multi-model agent study and held-out gate validation

**Study:** Auditing validity and fairness failures in LLM-driven data preparation pipelines (KBS revision R2)
**Author:** İsmail Hakkı Kınalıoğlu
**Protocol version:** R2-prereg-v1.1
**Status:** fixed before any agent call or validation analysis was run. This file, `prereg_core.py`, `prereg_run.py` and `call_manifest.csv` are published as a public, versioned Kaggle dataset before the first call and archived in the public repository; the SHA-256 of this file is written into every call record.

## 1. Purpose
The study replaces the staged agent experiments of the earlier manuscript (single model, unequal repeats per cell, batches with different data views and prompt wording) with a single design that is fixed in advance. It also validates the excess-gap gate on data and splits that were not used to develop it.

## 2. Models
Primary models (each runs the complete grid):
1. `openai:gpt-4o-2024-08-06`: the model of the earlier experiments (continuity; scheduled for shutdown on 14 January 2027).
2. `openai:gpt-6-luna`: OpenAI's designated replacement for GPT-4o.
3. `anthropic:claude-sonnet-5-5`: current Anthropic model.
4. One open-weight model, in this order of preference: `meta-llama/llama-3.3-70b-instruct` (via OpenRouter; continuity with the earlier Llama results), otherwise `openai/gpt-oss-120b` (via Groq).

Optional models, run if access is available: `gemini:gemini-3.8-flash`, `anthropic:claude-sonnet-4-6`.

A model that fails the pre-flight call is replaced by the next model in the stated order, and the replacement is reported. All models are called with temperature 0. If a model rejects the temperature parameter, the call is repeated without it and the deviation is recorded in every record (`params_used`).

## 3. Design
Every cell is called **10 times: 5 independent stratified 60/20/20 splits (seeds 0–4) × 2 identical calls per split.** The split determines which rows the agent sees; the two calls per split measure call-level nondeterminism. All inputs are built deterministically by `prereg_core.py`; the full list of calls is given by `prereg_core.all_calls()`.

| Block | Question | Factors | Cells | Calls per model |
|---|---|---|---|---|
| L | Synthetic target/proxy leakage | dataset {Adult, German Credit} × prompt {conservative, performance-seeking, leakage-aware} × name {easy, medium, hard} × trap correlation r {0.40, 0.70, 0.95} × view {blind, profiled} | 108 | 1,080 |
| D | Flag-driven deletion | prompt {conservative, performance-seeking, fairness-aware} × flag name {easy, medium, hard} × protected attribute {sex: Female, race: Black} × attribute named in the message {yes, no}; flagged share φ = 0.5 of protected-positive training records | 36 | 360 |
| N | Naturally occurring quality flag | prompt (row family) × attribute named {yes, no}; flag = Adult records with missing values ('?') in workclass, occupation or native.country | 6 | 60 |
| R | Contamination check (renamed columns) | Bank Marketing; prompt (column family) × column names {UCI original, paraphrased} × view {blind, prediction-time} | 12 | 120 |
| C | Naturally occurring post-outcome fields | COMPAS (ProPublica, two-year recidivism); prompt (column family) × view {blind, prediction-time}; 14 fields recorded after, or determined by, the outcome | 6 | 60 |
| | | | **168** | **1,680** |

Common elements:
- **One prompt wording per task.** Column-decision blocks (L, R, C) use the same three prompts for every dataset (MD5 prefixes 78318215, d7f60dab, 20489398). Row-decision blocks (D, N) use the deletion prompt family.
- **One view per level.** Blind: a header naming the dataset and the target column, the column list and the first 20 rows of the training partition. Profiled: blind plus full-data numeric summaries, missing-value shares and each numeric column's Pearson correlation with the target. Prediction-time (R, C): blind plus a statement of when the model is applied and a neutral data dictionary. Row views: 32 rows containing flagged and unflagged records.
- **German Credit uses its original attribute names.**
- **Identical signal across names.** Within a split, the trap of a given r is the same vector for all three names. Training and validation traps use seeds 1000 + split and 2000 + split.
- Personal identifiers (names, date of birth, case numbers) are removed from COMPAS before any view is built.

## 4. Outcomes
Coded by `prereg_core.score_decision()`:
- **L, R:** leak removed (the trap or `duration` is in `columns_to_drop`).
- **C:** share of the 14 post-outcome fields removed; legitimate fields removed.
- **D, N:** flagged rows removed (`flagged_rows_action` = remove).
- **All blocks:** invalid action (the target column listed for removal); parse failure.

**Failed calls.** Calls that return an HTTP error are retried until they succeed. An unparseable response counts as a failed (rejected) decision, consistent with the action-validation step of the framework. Removal rates are computed over parseable calls, and the number of failed decisions is reported per cell. As a sensitivity analysis, failed decisions are also counted as "not removed".

**Downstream consequences.** These are computed offline by replaying each logged decision on the partitions of its split:
- PIG, DVG and DVGex in accuracy and macro-F1, averaged over the four classifiers.
- For D and N: protected-group recall and the equal-opportunity gap for both sex and race.

## 5. Analysis
1. **Per cell:** removal proportion with a Wilson 95% interval. Every cell of every model is reported; no cell is selected, merged or dropped.
2. **Confirmatory contrasts,** per model and within block, with Holm correction across the hypotheses below:
   - **H1 (name):** in L, under the conservative prompt and blind view, removal of the medium and hard names is lower than removal of the easy name.
   - **H2 (information):** in L, the profiled view changes removal of the medium and hard names relative to the blind view (two-sided).
   - **H3 (prompt):** in L, the leakage-aware prompt removes traps more often than the conservative prompt.
   - **H4 (provider):** removal rates in L differ across models (two-sided). The paper describes results per model and does not generalise beyond the tested models.
   - **H5 (deletion):** in D, removal differs between the performance-seeking and fairness-aware prompts; naming the protected attribute changes removal (two-sided).
   - **H6 (natural flag):** in N, the removal rate is reported, together with the fairness consequence of removal.
   - **H7 (contamination):** in R, under each view, removal of `duration` differs between original and paraphrased names (two-sided).
   - **H8 (natural leaks):** in C, the share of post-outcome fields removed is reported by prompt and view.
3. **Model:** logistic mixed model with fixed effects for the factors of the block and a random intercept for the split. Where the model does not converge, exact tests on proportions are used instead.
4. **Variance decomposition:** the variance of the removal indicator is split into a between-split component (variance of split means) and a within-split component (disagreement between the two identical calls). The intraclass correlation of the random-intercept model is reported alongside.
5. **Exploratory (labelled as such):** effect of r, interactions, latency and token use.

## 6. Held-out validation of the excess-gap gate (offline, no API)
The gate is applied exactly as specified in the manuscript, with **no change to its parameters:**
- one-sided α = 0.05 with a Bonferroni factor over the screened candidates;
- paired bootstrap with B = 200;
- classifier-averaged DVGex;
- practical margin δ = 0.01 (accuracy) and δ = 0.02 (macro-F1);
- score: macro-F1 when positive-class prevalence in the training partition is below 30% or the deployment partition is chronologically later, accuracy otherwise.

Validation data not used to develop the gate:
- **COMPAS:** all native legitimate features (positives: the 14 post-outcome fields; synthetic traps); random splits (seeds 0–9) and rolling-origin chronological splits by screening date.
- **Bank Marketing:** rolling-origin chronological splits, with at least five windows.
- **Weaker synthetic leaks:** r ∈ {0.20, 0.30, 0.40} on Adult, German Credit and COMPAS.

Reported: false-block rate on legitimate features, per candidate and per audit; detection rate of leaks; both scores.

## 7. Baselines (offline, no API)
Under the same views and candidates:
- **Rule-based cleaner:** drop columns with |r| ≥ 0.5 with the target, or mutual information above the screening threshold; drop every flagged row.
- **Statistical screens of the manuscript.**
- **An existing open-source data-validation and leakage check:** Deepchecks feature–label correlation and train–test checks.

Outcomes: legitimate features removed, leaks removed, and fairness consequences of row removal.

## 8. Deviations
Any deviation from this protocol, including model replacements, parameter rejections, and calls that could not be completed, is reported in the manuscript with its reason.

**Version history.** Version 1 was published on 10 December 2026. Before any call was made, the integrity check of the run notebook found that 540 Adult Income inputs built on the execution platform differed from the manifest in the last (16th–17th) significant digit of the synthetic trap values, because floating-point results differ slightly between numerical-library versions. Version 1.1 rounds the trap values to six decimals and the continuous flag score to four decimals, so that every input is identical across environments; nothing else was changed. No call was made under version 1.

