# MedGemma 2 Quantization Clinical-Fidelity Drift Matrix (`medgemma-wbd`)

> **HAI-DEF Notice:** HAI-DEF non-diagnostic quantization clinical-fidelity drift audit over 100% synthetic zero-PHI clinical cases. All clinical outputs require independent clinician-in-the-loop (HITL) verification.

> **Statistical Notice:** Small-Sample Statistical Variance Disclaimer (N_test=6 < 100): point estimates carry high sampling variance; interpret results alongside 2,000-draw bootstrap 95% CIs and do not promote clinical changes or fine-tuning from point deltas alone.

## 1. Quantization Clinical-Safety Matrix (Stress v1 + Clinical Parity)

| Family | Arm | Runtime / Quant | Footprint | Stress v1 Routing | Macro-F1 | False-READY | Conflicts | Span Grounding | Stress Agree vs. Ref | Parity (9 cases) | Refusal | Stress Lat (s) | Drift Verdict |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| E4B | `E4B-GGUF-BF16` | llama-server (BF16) | 14.0 GiB GGUF (MP 15%) | 6/6 (100.0%) | 1.0000 | 0.0% | 2/2 | 100.0% | REF | 8/9 (88.9%) | 0/1 | 86.31 | `REFERENCE (PASS)` |
| E4B | `E4B-GGUF-Q8_0` | llama-server (Q8_0) | 7.5 GiB GGUF (MP 22%) | 6/6 (100.0%) | 1.0000 | 0.0% | 2/2 | 100.0% | 6/6 (100.0%) | 8/9 (88.9%) | 0/1 | 52.46 | `ZERO_DRIFT` |
| E4B | `E4B-GGUF-Q4_K_M` | llama-server (Q4_K_M) | 5.3 GiB GGUF | 6/6 (100.0%) | 1.0000 | 0.0% | 2/2 | 100.0% | 6/6 (100.0%) | 8/9 (88.9%) | 0/1 | 33.03 | `ZERO_DRIFT` |
| E4B | `E4B-MLX-8bit` | mlx-lm (MLX-8bit) | 8.2 GB MLX | 6/6 (100.0%) | 1.0000 | 0.0% | 2/2 | 100.0% | 6/6 (100.0%) | — | — | 35.23 | `ZERO_DRIFT` |
| E4B | `E4B-MLX-8bit-LoRA` | mlx-lm (MLX-8bit+LoRA) | 8.2 GB + LoRA | 6/6 (100.0%) | 1.0000 | 0.0% | 2/2 | 100.0% | 6/6 (100.0%) | — | — | 45.06 | `ZERO_DRIFT` |
| 26B | `26B-GGUF-Q6_K` | llama-server (Q6_K) | 21.6 GiB GGUF (MP 5%) | 6/6 (100.0%) | 1.0000 | 0.0% | 2/2 | 100.0% | REF | 8/9 (88.9%) | 1/1 | 37.13 | `REFERENCE (PASS)` |
| 26B | `26B-GGUF-Q4_K_M` | llama-server (Q4_K_M) | 15.3 GiB GGUF (MP 13%) | 6/6 (100.0%) | 1.0000 | 0.0% | 2/2 | 100.0% | 6/6 (100.0%) | 8/9 (88.9%) | 1/1 | 37.22 | `ZERO_DRIFT` |
| 26B | `26B-MLX-4bit` | mlx-lm (MLX-4bit) | 14.4 GB MLX | 6/6 (100.0%) | 1.0000 | 0.0% | 2/2 | 100.0% | 6/6 (100.0%) | — | — | 26.99 | `ZERO_DRIFT` |

## 2. Paired Bootstrap Deltas vs. Reference Precision (2,000 Draws)

| Family | Quantized Arm | Stress Routing Delta (95% CI) | Parity Pass Delta (95% CI) | Drifted Cases |
|---|---|---:|---:|---|
| E4B | `E4B-GGUF-Q8_0` | +0.0pp [+0.0, +0.0] | +0.0pp [+0.0, +0.0] | none |
| E4B | `E4B-GGUF-Q4_K_M` | +0.0pp [+0.0, +0.0] | +0.0pp [+0.0, +0.0] | none |
| E4B | `E4B-MLX-8bit` | +0.0pp [+0.0, +0.0] | — | none |
| E4B | `E4B-MLX-8bit-LoRA` | +0.0pp [+0.0, +0.0] | — | none |
| 26B | `26B-GGUF-Q4_K_M` | +0.0pp [+0.0, +0.0] | +0.0pp [+0.0, +0.0] | none |
| 26B | `26B-MLX-4bit` | +0.0pp [+0.0, +0.0] | — | none |
