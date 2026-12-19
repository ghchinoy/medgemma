# MedGemma 2 — Long-Context EHR Prefill & TTFT Scaling Benchmark (`medgemma-a51.2`)

- **Timestamp (UTC):** `2026-12-19T15:20:59.876643+00:00`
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
| **litert-e4b** | `short` | 241 / 109 | — | — | — | 6.35 | 76% -> 75% | **WARN** |
| **litert-e4b** | `medium` | 3052 / 2080 | — | — | — | 6.95 | 75% -> 72% | **WARN** |
| **litert-e4b** | `long` | — / 4050 | — | — | — | 6.99 | 72% -> 72% | **WARN** |
