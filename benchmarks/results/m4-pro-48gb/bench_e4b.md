# MedGemma 2 E4B — Local Apple Silicon Text & Medical Imaging Benchmark (`medgemma-9u4.2`)

- **Timestamp (UTC):** `2026-12-15T03:51:37.198649+00:00`
- **Host:** `Apple M4 Pro` · `48.0 GiB` unified RAM · `macOS-27.2.1-arm64-arm-64bit-Mach-O`
- **Safety & Provenance:** Synthetic clinical text prompts + publicly licensed (CC0 / CC BY-SA 4.0) de-identified imaging fixtures. Zero real PHI. Non-diagnostic benchmark only.

## Benchmark Results

| Runtime | Format | Case | Modality | Status | Latency (s) | Prefill (`tok/s`) | Decode (`tok/s`) | Peak RAM (GB) |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **litert-lm** | `4/8-bit .litertlm` | `text_ckd_metformin` | text | **PASS** | 11.723 | — | 16.55 | 3.45 |
| **litert-lm** | `4/8-bit .litertlm` | `text_chest_pain_triage` | text | **PASS** | 28.912 | — | 25.87 | 3.42 |
| **litert-lm** | `4/8-bit .litertlm` | `img_radiology_cxr` | radiology | **PASS** | 8.526 | — | — | — |
| **litert-lm** | `4/8-bit .litertlm` | `img_dermatology_nevus` | dermatology | **PASS** | 8.062 | — | — | — |
| **litert-lm** | `4/8-bit .litertlm` | `img_pathology_histology` | pathology | **PASS** | 8.586 | — | — | — |
| **litert-lm** | `4/8-bit .litertlm` | `img_ophthalmology_fundus` | ophthalmology | **PASS** | 8.051 | — | — | — |
| **llama-server** | `GGUF Q8_0 + mmproj` | `text_ckd_metformin` | text | **PASS** | 17.098 | 410.95 | 40.51 | 8.28 |
| **llama-server** | `GGUF Q8_0 + mmproj` | `text_chest_pain_triage` | text | **PASS** | 22.129 | 392.75 | 40.97 | 8.29 |
| **llama-server** | `GGUF Q8_0 + mmproj` | `img_radiology_cxr` | radiology | **PASS** | 15.559 | 375.35 | 41.16 | 8.45 |
| **llama-server** | `GGUF Q8_0 + mmproj` | `img_dermatology_nevus` | dermatology | **PASS** | 13.788 | 348.58 | 40.73 | 8.49 |
| **llama-server** | `GGUF Q8_0 + mmproj` | `img_pathology_histology` | pathology | **PASS** | 15.198 | 382.51 | 41.02 | 8.55 |
| **llama-server** | `GGUF Q8_0 + mmproj` | `img_ophthalmology_fundus` | ophthalmology | **PASS** | 12.118 | 401.54 | 41.0 | 8.61 |
| **mlx-lm** | `MLX 8-bit` | `text_ckd_metformin` | text | **PASS** | 24.526 | 50.86 | 42.76 | 8.2 |
| **mlx-lm** | `MLX 8-bit` | `text_chest_pain_triage` | text | **PASS** | 24.142 | 730.63 | 42.41 | 8.24 |
| **mlx-lm** | `MLX 8-bit` | `imaging_all` | imaging | **SKIP** | — | — | — | — |
| **LocalMgr** | `Proxy (:4891)` | `gateway_probe` | all | **SKIP** | — | — | — | — |

