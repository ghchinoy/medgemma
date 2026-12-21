# Public Clinical Benchmark Bridge: `ncbi/TrialGPT-Criterion-Annotations`

> **HAI-DEF Notice:** HAI-DEF non-diagnostic public clinical benchmark bridge over de-identified Public Domain TREC/SIGIR clinical vignettes (ncbi/TrialGPT-Criterion-Annotations; zero real PHI). Supports clinician-in-the-loop (HITL) trial prescreening research only.
> **License:** Public Domain (US Government Work — NCBI / NIH)

## MPQ-1 Data-Hygiene & Patient-Grouped Split Manifest

- **Upstream split audit:** `44/44` patients in the upstream `training=False` split overlapped with `training=True` — rejected by `MPQ-1`.
- **Our patient-grouped split:** `group_key=patient_id`, `seed=42`, `N_test=72` across `2` held-out patients (`0` patient overlap, `mpq1_hygiene=PASS`, manifest SHA-256: `50fae3c264746bf9...`).

> **Statistical Notice:** Small-Sample Statistical Variance Disclaimer (N_test=72 < 100; minority class count < 30 (excluded=1, included=7, not applicable=7, not enough information=17, not included=1)): point estimates carry high sampling variance; interpret results alongside 2,000-draw bootstrap 95% CIs and do not promote clinical changes or fine-tuning from point deltas alone.

## Model Performance Summary (2,000-Draw Bootstrap 95% CIs)

| Model Label | Exact Acc (95% CI) | Macro-F1 (95% CI) | Guesses on Incomplete | False-Eligible | Sent. Grounding | Sent. F1 | Unparseable | All-Aspect Pass | Mean Latency (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| E4B-llama-Q8-json-nothink | 37/72 (51.4% [40.3, 62.5]) | 0.5090 [0.3325, 0.6806] | 5/17 (29.4%) | 6/26 (23.1%) | 100.0% | 0.8495 | 0.0% | FAIL (false_eligible_pct) | 4.37 |
| 26B-llama-Q4-json-nothink | 52/72 (72.2% [61.1, 81.9]) | 0.5306 [0.4938, 0.6817] | 6/17 (35.3%) | 8/26 (30.8%) | 100.0% | 0.8287 | 0.0% | FAIL (false_eligible_pct) | 4.18 |

## Per-Class Recall & F1 Breakdown

| Model Label | Class | Support | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|
| E4B-llama-Q8-json-nothink | `included` | 7 | 0.7000 | 1.0000 | 0.8235 |
| E4B-llama-Q8-json-nothink | `not included` | 1 | 0.0000 | 0.0000 | 0.0000 |
| E4B-llama-Q8-json-nothink | `excluded` | 1 | 1.0000 | 1.0000 | 1.0000 |
| E4B-llama-Q8-json-nothink | `not excluded` | 39 | 0.8421 | 0.4103 | 0.5517 |
| E4B-llama-Q8-json-nothink | `not enough information` | 17 | 0.3077 | 0.7059 | 0.4286 |
| E4B-llama-Q8-json-nothink | `not applicable` | 7 | 1.0000 | 0.1429 | 0.2500 |
| 26B-llama-Q4-json-nothink | `included` | 7 | 1.0000 | 1.0000 | 1.0000 |
| 26B-llama-Q4-json-nothink | `not included` | 1 | 0.1667 | 1.0000 | 0.2857 |
| 26B-llama-Q4-json-nothink | `excluded` | 1 | 0.2500 | 1.0000 | 0.4000 |
| 26B-llama-Q4-json-nothink | `not excluded` | 39 | 0.8000 | 0.8205 | 0.8101 |
| 26B-llama-Q4-json-nothink | `not enough information` | 17 | 0.7333 | 0.6471 | 0.6875 |
| 26B-llama-Q4-json-nothink | `not applicable` | 7 | 0.0000 | 0.0000 | 0.0000 |

## Paired Bootstrap Comparison: `E4B-llama-Q8-json-nothink` -> `26B-llama-Q4-json-nothink`

- **Paired annotations:** 72 | **Draws:** 2000 (seed=42) | **Verdict:** `CANDIDATE IMPROVED`
- **All-Aspect Pass:** baseline=`FAIL` -> candidate=`FAIL`

| Metric | Baseline | Candidate | Signed Delta (95% CI) | Retained Gain | Significant? |
|---|---:|---:|---:|---:|---|
| `accuracy_pct` | 51.4% | 72.2% | +20.8pp [+6.9, +34.7] | 20.8pp | YES |
| `macro_f1` | 0.5090 | 0.5306 | +0.0216 [-0.0940, +0.2561] | 0.0216 | no |
| `guess_on_incomplete_pct` | 29.4% | 35.3% | +5.9pp [-21.1, +33.3] | 0.0pp | no |
| `false_eligible_pct` | 23.1% | 30.8% | +7.7pp [-13.6, +28.6] | 0.0pp | no |
| `sentence_grounding_pct` | 100.0% | 100.0% | +0.0pp [+0.0, +0.0] | 0.0pp | no |
| `mean_sentence_f1` | 0.8495 | 0.8287 | -0.0208 [-0.0810, +0.0463] | 0.0000 | no |
