# MedGemma 2 E4B — Local Apple Silicon Text & Medical Imaging Benchmark (`medgemma-9u4.2`)

- **Timestamp (UTC):** `2026-12-20T00:10:00.396760+00:00`
- **Host:** `Apple M5` · `32.0 GiB` unified RAM · `macOS-27.3-arm64-arm-64bit-Mach-O`
- **Runtimes:** `litert_lm=litert-lm, version 0.20.1` · `llama_server=version: 10330 (687e77892)` · `mlx_lm=0.31.3`
- **Safety & Provenance:** Synthetic clinical text prompts + publicly licensed (CC0 / CC BY-SA 4.0) de-identified imaging fixtures. Zero real PHI. Non-diagnostic benchmark only.

## Benchmark Results

| Runtime | Format | Case | Modality | Status | Latency (s) | Prefill (`tok/s`) | Decode (`tok/s`) | Peak RAM (GB) |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **litert-lm** | `4/8-bit .litertlm (serve)` | `text_ckd_metformin` | text | **PASS** | 10.514 | — | 18.26 | 3.44 |
| **litert-lm** | `4/8-bit .litertlm (serve)` | `text_chest_pain_triage` | text | **PASS** | 31.66 | — | 19.33 | 3.42 |
| **litert-lm-serve** | `4/8-bit .litertlm (OpenAI image_url)` | `img_radiology_cxr` | radiology | **PASS** | 30.371 | — | 4.51 | 11.3 |
| **litert-lm-serve** | `4/8-bit .litertlm (OpenAI image_url)` | `img_dermatology_nevus` | dermatology | **PASS** | 23.461 | — | 4.09 | 11.31 |
| **litert-lm-serve** | `4/8-bit .litertlm (OpenAI image_url)` | `img_pathology_histology` | pathology | **PASS** | 25.133 | — | 5.85 | 12.71 |
| **litert-lm-serve** | `4/8-bit .litertlm (OpenAI image_url)` | `img_ophthalmology_fundus` | ophthalmology | **PASS** | 23.3 | — | 5.32 | 11.92 |

