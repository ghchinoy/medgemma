# MedGemma 2 26B-A4B MoE — Apple M4 Pro (48 GiB) Feasibility, Vision & LocalMgr Report

- **Timestamp (UTC):** `2026-12-15T05:19:03Z` – `2026-12-15T16:17:14Z`
- **Host:** `Apple M4 Pro` (14-core CPU / 20-core GPU, Metal 4) · `48.0 GiB` unified RAM (`37.4 GiB` Metal max working set) · `macOS-27.2.1-arm64-arm-64bit-Mach-O`
- **Runtimes:** `mlx-lm v0.32.2` · `llama-server b9860 (fdb1db877)` · `litert-lm v0.20.1` · `LocalMgr` (Dec 14 build, `:4891`)
- **Non-Diagnostic Framing:** Synthetic clinical text prompts + publicly licensed (CC0 / CC BY-SA 4.0) de-identified medical imaging fixtures only. Zero real PHI. Clinician-in-the-loop verification required.

## 1. 26B-A4B MoE Feasibility Matrix (`mlx-lm` 4-bit, `llama-server` `Q4_K_M` & `Q6_K`)

| Runtime | Format / Quant | Peak RAM | `mp` Free | Prefill (`tok/s`) | Decode (`tok/s`) | Tool Calling (`CHA2DS2-VASc`) | Verdict | Receipt |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **mlx-lm** `v0.32.2` | MLX 4-bit affine (`g64`, 8-bit router) | `14.44 GB` Metal | `70% → 53%` | `459.30` *(warm; `164.13` cold)* | **`79.60`** *(`79.42` cold)* | CLI / `mlx_lm.server` | **GO** | [`feasibility_26b_20261215T051951Z.json`](feasibility_26b_20261215T051951Z.json) |
| **llama-server** `b9860` | GGUF `Q4_K_M` (`15.27 GiB`) | `15.20 GB` RSS | `69% → 26%` | `181.21` | **`51.37`** | **PASS** (`6.13s`, 7/7 args) | **GO** | [`feasibility_26b_20261215T154310Z.json`](feasibility_26b_20261215T154310Z.json) |
| **llama-server** `b9860` | GGUF `Q6_K` (`21.58 GiB`) | `~22.6 GB` unified* | `67% → 20%` | `203.38` | **`46.87`** | **PASS** (`9.21s`, 7/7 args) | **GO** | [`feasibility_26b_q6k_20261215T161714Z.json`](feasibility_26b_q6k_20261215T161714Z.json) |
| **turbo-fieldfare-dgem** | `.gturbo` SSD-streaming (`g64`, 8-bit router) | `~2.1 GiB` | — | N/A (pending repo pin) | N/A (pending repo pin) | `TurboFieldfareServer` | **CONDITIONAL GO** | [`feasibility_26b_20261215T154310Z.json`](feasibility_26b_20261215T154310Z.json) |

*\*Note on `Q6_K` RAM reporting:* `ps -o rss=` reported `5.20 GB` because macOS Metal residency/mmap GPU allocations are excluded from CPU RSS; unified RAM consumption is `~22.6 GB` (`21.58 GiB` weights + KV cache, consistent with the `67% → 20%` `memory_pressure` delta on `48 GiB`).

## 2. 26B-A4B MoE Multimodal Imaging (`Q4_K_M` + `mmproj Q8_0`)

Measured with `llama-server b9860` (`-ngl 99 -c 8192 --jinja`, Gemma 4 modality order `image_url` before `text`, `max_tokens=1024`, `temp=0.0`; receipt: [`vision_26b_q4km_20261215T154444Z.json`](vision_26b_q4km_20261215T154444Z.json)):

| Case | Modality | Status | Latency (s) | Prefill (`tok/s`) | Decode (`tok/s`) | Peak RSS (GB) | `mp` Free | Output Chars |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `img_radiology_cxr` | radiology | **PASS** | `15.18` | `207.20` | **`51.70`** | `17.21` | `22% → 22%` | `646` |
| `img_dermatology_nevus` | dermatology | **PASS** | `12.40` | `199.92` | **`52.23`** | `17.43` | `22% → 22%` | `514` |
| `img_pathology_histology` | pathology | **PASS** | `10.88` | `209.27` | **`49.12`** | `17.59` | `22% → 21%` | `659` |
| `img_ophthalmology_fundus` | ophthalmology | **PASS** | `13.17` | `208.27` | **`50.47`** | `17.30` | `21% → 21%` | `660` |

## 3. `LocalMgr` Gateway (`:4891`) Reverse-Proxy Telemetry

All runs used zero-copy BYOF auto-discovery and cold auto-wake from Stopped via `http://127.0.0.1:4891/v1`:

| Model & Backend | Phase / Probe | Status | Latency (s) | Prefill (`tok/s`) | Decode (`tok/s`) | `mp` Free | Notes / Receipt |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **E4B · GGUF `Q8_0`** (`llama.cpp`) | Cold auto-wake / Warm (2 cases) | **3/3 PASS** | `23.12s` cold · `17.87–23.60s` warm | `273.7–411.4` | **`38.71–39.51`** | `73% → 52%` | ~3–4% proxy delta vs. direct `llama-server`; [`localmgr_e4b_20261215T040408Z.json`](localmgr_e4b_20261215T040408Z.json) |
| **26B MoE · MLX 4-bit** (`MLX Engine`) | Cold auto-wake / Warm | **2/2 PASS** | `19.24s` cold · `11.03s` warm | — | **`66.03`** *(last_tps `66.79`)* | `79% → 35%` | `728` toks; [`localmgr_26b_mlx_20261215T152922Z.json`](localmgr_26b_mlx_20261215T152922Z.json) |
| **26B MoE · GGUF `Q4_K_M`** (`llama.cpp`) | Cold auto-wake + `CHA2DS2-VASc` tools | **PASS*** | `21.51s` cold · `5.83s` tool call | `265.34` | **`51.48`** | `65% → 28%` | Tools **7/7 PASS** (`5.83s`); *warm call hit `1024`-token CoT cap (`WARN`), supporting `max_tokens=2048`; [`localmgr_26b_gguf_20261215T154617Z.json`](localmgr_26b_gguf_20261215T154617Z.json) |

## 4. `turbo-fieldfare-dgem` Architectural Audit

- **Source Repo:** `nativ-community/medgemma-2-26B-A4B-it-4bit`
- **Index SHA-256:** `2e483aeaacb5f0062a6da90aec0cdfff5eb3cb7631dc78c0d2f2d35b1b422c53`
- **Tensor Key Parity vs. Gemma 4 26B-A4B:** `1695` / `1697` keys (`0` extra keys; only `2` vision-projection quant keys kept in `bfloat16`).
