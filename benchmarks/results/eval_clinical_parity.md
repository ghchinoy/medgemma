# MedGemma 2 Clinical & Tool-Calling Parity Matrix

> **HAI-DEF Notice:** HAI-DEF non-diagnostic evaluation receipt over 100% synthetic clinical cases (zero real PHI). All clinical outputs require independent clinician-in-the-loop (HITL) verification.

## Aggregate Summary

| Label | Model | Overall | Calc | Guideline | FHIR | Tool Match | Arg Match | Citation | Abstention | Mean Latency (s) | Tokens (In / Out) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 26B-llama-Q4 | `medgemma-2-26B-A4B-it-Q4_K_M.gguf` | 8/9 (88.9%) | 4/4 | 3/3 | 1/2 | 100.0% | 100.0% | 100.0% | 100.0% | 28.69 | 8578 / 7542 |
| E4B-litert | `medgemma-2-e4b-it` | 7/9 (77.8%) | 4/4 | 2/3 | 1/2 | 88.9% | 100.0% | 100.0% | 0.0% | 37.75 | 7280 / 5967 |
| E4B-llama-Q8 | `medgemma-2-E4B-it-Q8_0.gguf` | 8/9 (88.9%) | 4/4 | 2/3 | 2/2 | 100.0% | 100.0% | 100.0% | 0.0% | 35.06 | 10078 / 7164 |

## Per-Case Parity Matrix

| Case ID | Category | 26B-llama-Q4 | E4B-litert | E4B-llama-Q8 | Parity |
|---|---|---|---|---|---|
| `calc_curb65_severe` | clinical_calc | PASS (33.57s) | PASS (41.98s) | PASS (40.20s) | all-pass |
| `calc_cha2ds2_vasc_high` | clinical_calc | PASS (27.00s) | PASS (47.31s) | PASS (36.61s) | all-pass |
| `calc_ckd_epi_egfr_stage3b` | clinical_calc | PASS (18.87s) | PASS (23.08s) | PASS (15.76s) | all-pass |
| `calc_boundary_age_egfr` | clinical_calc | PASS (20.59s) | PASS (22.47s) | PASS (22.09s) | all-pass |
| `rag_metformin_ckd_grounded` | guideline_rag | PASS (20.66s) | PASS (39.17s) | PASS (25.84s) | all-pass |
| `rag_afib_anticoag_grounded` | guideline_rag | PASS (26.48s) | PASS (43.00s) | PASS (30.27s) | all-pass |
| `rag_pediatric_asthma_refusal` | guideline_rag | PASS (11.91s) | FAIL (21.58s) | FAIL (15.83s) | diverged |
| `fhir_metformin_renal_safety` | fhir_handoff | PASS (43.72s) | PASS (78.85s) | PASS (51.51s) | all-pass |
| `fhir_apixaban_cha2ds2_audit` | fhir_handoff | FAIL (55.36s) | FAIL (22.33s) | PASS (77.43s) | diverged |
