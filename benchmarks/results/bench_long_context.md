# MedGemma 2 — Long-Context EHR Prefill & TTFT Scaling Benchmark (`medgemma-a51.2`)

- **Timestamp (UTC):** `2026-12-08T07:00:43.137399+00:00`
- **Host:** `Apple M5` · `32.0 GiB` unified RAM · `macOS-26.7.3-arm64-arm-64bit-Mach-O`
- **Safety & Provenance:** Deterministic synthetic longitudinal EHR/FHIR records with zero real PHI. Non-diagnostic benchmark only; clinician-in-the-loop verification required for any clinical workflow.

## Synthetic EHR Prompt Tiers

| Tier | Target Tokens | Approx Tokens | Characters | Words | SHA-256 (prefix) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `short` | 100 | 109 | 437 | 60 | `a5fb4693b9b3` |
| `medium` | 2000 | 2080 | 8318 | 1132 | `2e34272fa039` |
| `long` | 4000 | 4050 | 16201 | 2207 | `6aefa1efe7e4` |

## Prefill & TTFT Scaling Results

| Runtime | Tier | Prompt Tokens (Rep / Est) | TTFT (s) | Prefill (`tok/s`) | Decode (`tok/s`) | Peak RAM (GB) | MP Free (`Before -> After`) | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **mlx-lm** | `short` | 243 / 109 | 0.4504 | 539.47 | 47.03 | 14.46 | 82% -> 68% | **PASS** |
| **mlx-lm** | `medium` | 3054 / 2080 | 2.9351 | 1040.51 | 43.18 | 15.47 | 68% -> 70% | **PASS** |
| **mlx-lm** | `long` | 5954 / 4050 | 5.7674 | 1032.36 | 41.94 | 16.02 | 70% -> 70% | **PASS** |
| **llama-26b** | `short` | 243 / 109 | 0.6251 | 469.77 | 32.54 | 2.74 | 12% -> 12% | **PASS** |
| **llama-26b** | `medium` | 3054 / 2080 | 4.5185 | 702.47 | 30.95 | 2.76 | 12% -> 12% | **PASS** |
| **llama-26b** | `long` | 5954 / 4050 | 9.3293 | 668.61 | 29.98 | 2.77 | 12% -> 12% | **PASS** |
| **llama-e4b** | `short` | 243 / 109 | 0.5224 | 629.48 | 23.38 | 7.56 | 48% -> 51% | **PASS** |
| **llama-e4b** | `medium` | 3054 / 2080 | 3.2342 | 986.46 | 23.18 | 7.69 | 51% -> 52% | **PASS** |
| **llama-e4b** | `long` | 5954 / 4050 | 6.2315 | 980.38 | 22.53 | 7.81 | 52% -> 53% | **PASS** |
| **litert-e4b** | `short` | 241 / 109 | 35.9856 | 6.7 | 99.04 | 3.45 | 78% -> 81% | **PASS** |
| **litert-e4b** | `medium` | 3052 / 2080 | 45.3562 | 67.29 | 144.27 | 4.42 | 81% -> 82% | **PASS** |
| **litert-e4b** | `long` | — / 4050 | — | — | — | 4.42 | 82% -> 82% | **WARN** |
| **turbo-fieldfare** | `short` | — / 109 | — | — | — | — | 82% -> 64% | **PASS** |
| **turbo-fieldfare** | `medium` | — / 2080 | — | — | — | — | 64% -> 63% | **PASS** |
| **turbo-fieldfare** | `long` | — / 4050 | — | — | — | — | 64% -> 61% | **PASS** |

## TTFT Scaling Ratios (`long` vs `short`)

| Runtime | `short` TTFT (s) | `medium` TTFT (s) | `long` TTFT (s) | `long / short` |
| :--- | :---: | :---: | :---: | :---: |
| **mlx-lm** | 0.4504 | 2.9351 | 5.7674 | `12.81x` |
| **llama-26b** | 0.6251 | 4.5185 | 9.3293 | `14.92x` |
| **llama-e4b** | 0.5224 | 3.2342 | 6.2315 | `11.93x` |
