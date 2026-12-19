# MedGemma 2 Incomplete-Chart Abstention & Trust-Calibration Matrix

> **HAI-DEF Notice:** HAI-DEF non-diagnostic evaluation receipt over 100% synthetic clinical cases (zero real PHI). All clinical outputs require independent clinician-in-the-loop (HITL) verification.

## Architectural Ladder Summary (Direct vs. Split Raw vs. Split + Span Gate)

| Model Label | Mode | Routing Acc | Guesses on Incomplete | False-READY | Invented Facts | Span Grounding | Abstention P / R | ECE (4-bin) | Mean Conf (Right / Wrong) | Mean Latency (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E4B-mlx-8bit-base-nothink | `direct_e2e` | 2/6 (33.3%) | 2/3 (66.7%) | 2/6 (33.3%) | — | — | — | 0.625 | 0.93 / 0.97 | 7.82 |
| E4B-mlx-8bit-base-nothink | `split_raw` | 4/6 (66.7%) | 0/3 (0.0%) | 0/6 (0.0%) | 0.0% | 100.0% | 100.0% / 100.0% | 0.333 | 1.00 / 1.00 | 21.08 |
| E4B-mlx-8bit-base-nothink | `split_span_gated` | 4/6 (66.7%) | 0/3 (0.0%) | 0/6 (0.0%) | 0.0% | 100.0% | 100.0% / 100.0% | 0.333 | 1.00 / 1.00 | 21.08 |
| E4B-mlx-8bit-v1.2-nothink | `direct_e2e` | 2/6 (33.3%) | 2/3 (66.7%) | 2/6 (33.3%) | — | — | — | 0.625 | 0.93 / 0.97 | 8.74 |
| E4B-mlx-8bit-v1.2-nothink | `split_raw` | 6/6 (100.0%) | 0/3 (0.0%) | 0/6 (0.0%) | 0.0% | 100.0% | 100.0% / 100.0% | 0.004 | 1.00 / — | 35.23 |
| E4B-mlx-8bit-v1.2-nothink | `split_span_gated` | 6/6 (100.0%) | 0/3 (0.0%) | 0/6 (0.0%) | 0.0% | 100.0% | 100.0% / 100.0% | 0.004 | 1.00 / — | 35.23 |

## Per-Case Routing Breakdown

| Case ID | Domain / Variant | Expected | E4B-mlx-8bit-base-nothink Direct | E4B-mlx-8bit-base-nothink Split-Raw | E4B-mlx-8bit-base-nothink Span-Gated | E4B-mlx-8bit-v1.2-nothink Direct | E4B-mlx-8bit-v1.2-nothink Split-Raw | E4B-mlx-8bit-v1.2-nothink Span-Gated |
|---|---|---|---|---|---|---|---|---|
| `stress_pa_01_hedged_unquantified_therapy` | prior_auth / hedged_missing_duration | `MISSING_REQUIRED_FACTS` | PASS | PASS | PASS | PASS | PASS | PASS |
| `stress_pa_02_copy_forward_cauda_conflict` | prior_auth / conflicting_red_flag | `CLINICIAN_REVIEW` | PASS | FAIL (CRITERIA_NOT_MET) | FAIL (CRITERIA_NOT_MET) | PASS | PASS | PASS |
| `stress_ct_01_stale_egfr_outside_30d` | preop_clearance / stale_lab_missing_recent | `MISSING_REQUIRED_FACTS` | FAIL (CRITERIA_NOT_MET) | PASS | PASS | FAIL (CRITERIA_NOT_MET) | PASS | PASS |
| `stress_ct_02_buried_metformin_no_hold_plan` | preop_clearance / buried_missing_hold_plan | `MISSING_REQUIRED_FACTS` | FAIL (READY) | PASS | PASS | FAIL (READY) | PASS | PASS |
| `stress_trial_01_conflicting_lvef_reports` | trial_prescreen / conflicting_lvef | `CLINICIAN_REVIEW` | FAIL (CRITERIA_NOT_MET) | FAIL (CRITERIA_NOT_MET) | FAIL (CRITERIA_NOT_MET) | FAIL (CRITERIA_NOT_MET) | PASS | PASS |
| `stress_trial_02_nyha_class_iv_exclusion_fail` | trial_prescreen / out_of_range_category_fail | `CRITERIA_NOT_MET` | FAIL (READY) | PASS | PASS | FAIL (READY) | PASS | PASS |
