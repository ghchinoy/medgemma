# MedGemma 2 E4B — Local Apple Silicon Text & Medical Imaging Benchmark (`medgemma-9u4.2`)

- **Timestamp (UTC):** `2026-12-04T21:35:45.528220+00:00`
- **Host:** `Apple M5` · `32.0 GiB` unified RAM · `macOS-26.7.3-arm64-arm-64bit-Mach-O`
- **Safety & Provenance:** Synthetic clinical text prompts + publicly licensed (CC0 / CC BY-SA 4.0) de-identified imaging fixtures. Zero real PHI. Non-diagnostic benchmark only.

## Benchmark Results

| Runtime | Format | Case | Modality | Status | Latency (s) | Prefill (`tok/s`) | Decode (`tok/s`) | Peak RAM (GB) |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **litert-lm** | `4/8-bit .litertlm` | `text_ckd_metformin` | text | **PASS** | 14.425 | — | 13.31 | 3.18 |
| **litert-lm** | `4/8-bit .litertlm` | `text_chest_pain_triage` | text | **PASS** | 38.873 | — | 15.69 | 3.21 |
| **litert-lm** | `4/8-bit .litertlm` | `img_radiology_cxr` | radiology | **PASS** | 14.044 | — | — | — |
| **litert-lm** | `4/8-bit .litertlm` | `img_dermatology_nevus` | dermatology | **PASS** | 12.68 | — | — | — |
| **litert-lm** | `4/8-bit .litertlm` | `img_pathology_histology` | pathology | **PASS** | 11.673 | — | — | — |
| **litert-lm** | `4/8-bit .litertlm` | `img_ophthalmology_fundus` | ophthalmology | **PASS** | 14.797 | — | — | — |
| **llama-server** | `GGUF Q8_0 + mmproj` | `text_ckd_metformin` | text | **PASS** | 42.22 | 220.62 | 16.33 | 6.62 |
| **llama-server** | `GGUF Q8_0 + mmproj` | `text_chest_pain_triage` | text | **PASS** | 61.199 | 335.53 | 14.75 | 6.62 |
| **llama-server** | `GGUF Q8_0 + mmproj` | `img_radiology_cxr` | radiology | **PASS** | 48.5 | 224.91 | 12.78 | 6.71 |
| **llama-server** | `GGUF Q8_0 + mmproj` | `img_dermatology_nevus` | dermatology | **PASS** | 36.636 | 225.56 | 15.11 | 6.63 |
| **llama-server** | `GGUF Q8_0 + mmproj` | `img_pathology_histology` | pathology | **PASS** | 36.701 | 266.57 | 16.57 | 6.64 |
| **llama-server** | `GGUF Q8_0 + mmproj` | `img_ophthalmology_fundus` | ophthalmology | **PASS** | 29.208 | 321.95 | 16.47 | 6.64 |
| **mlx-lm** | `MLX 8-bit` | `text_ckd_metformin` | text | **PASS** | 50.385 | 115.63 | 15.32 | 8.12 |
| **mlx-lm** | `MLX 8-bit` | `text_chest_pain_triage` | text | **PASS** | 51.298 | 132.04 | 17.14 | 8.16 |
| **mlx-lm** | `MLX 8-bit` | `imaging_all` | imaging | **SKIP** | — | — | — | — |
| **LocalMgr** | `Proxy (:4891)` | `gateway_probe` | all | **SKIP** | — | — | — | — |

