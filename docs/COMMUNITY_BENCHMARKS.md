# Community Hardware Benchmarks & Contribution Guide

Help calibrate [`scripts/preflight.py --recommend`](../scripts/preflight.py) across real Apple Silicon (M1–M5, 8–128 GB unified RAM) and local GPU configurations!

> **Fastest Path (Agent-Assisted):** Load [`skills/medgemma-benchmark/SKILL.md`](../skills/medgemma-benchmark/SKILL.md) in your coding agent — or [**Launch the Benchmark Skill in Antigravity →**](https://ghchinoy.github.io/open-in-antigravity/?prompt=Follow+skills%2Fmedgemma-benchmark%2FSKILL.md+to+run+the+appropriate+MedGemma+2+benchmark+suite+for+this+machine+and+prepare+a+clean+benchmark+submission.&context=https%3A%2F%2Fgithub.com%2Fghchinoy%2Fmedgemma&heading=Run+MedGemma+2+Community+Benchmark) — to run the clean-host protocol, verify receipts, and draft a ready-to-submit GitHub Issue automatically.

---

## Hardware Inventory & Coverage Matrix

| Hardware Tier | E4B (`litert-lm` / `llama-server` / `mlx-lm`) | 26B MoE (`mlx-lm` / `llama-server` / `turbo-fieldfare`) | Status |
| :--- | :---: | :---: | :--- |
| **Apple M5 · 32 GiB** *(macOS 26.7.3)* | Measured (`bench_e4b.md`) | Measured (`feasibility_26b.md`) | **Verified Baseline** |
| **Apple M1 / M2 · 8–16 GiB** | Wanted (`litert-lm`, `Q4_K_M`) | Wanted (`turbo-fieldfare` `.gturbo`) | **Needed** |
| **Apple M3 / M4 · 16–24 GiB** | Wanted (`litert-lm`, `Q8_0`, `mlx-lm`) | Wanted (`mlx-lm` 4-bit tight RAM) | **Needed** |
| **Apple M3 / M4 / M5 Pro · 36–48 GiB** | Measured (`M4 Pro 48 GiB`, [`bench_e4b.md`](../benchmarks/results/m4-pro-48gb/bench_e4b.md)) | Measured (`M4 Pro 48 GiB`: `mlx` 4-bit, `Q4_K_M`, `Q6_K`, [`feasibility_26b.md`](../benchmarks/results/m4-pro-48gb/feasibility_26b.md)); M3/M5 Pro & `mlx` 6-bit welcome | **Measured (M4 Pro)** |
| **Apple M2 / M3 / M4 Max / Ultra · 64–128+ GiB** | Wanted (`bfloat16` E4B) | Wanted (`8-bit` / `Q8_0` / `bfloat16` 26B) | **Needed** |
| **Orchestrators & Vision Backends** | Measured (`LocalMgr :4891` E4B, `Antigravity SDK` E4B text+CXR); Wanted (`mlx-vlm`) | Measured (`LocalMgr :4891` 26B MLX/GGUF + 26B `mmproj` 4/4 imaging) | **Partial** |
| **Apple Core AI (ANE · macOS 27.0+)** | **Verified on M5 (`macOS 27.3`)**: Core AI stack live (`6,565 prefill / 54.2 tok/s` on `gemma-4-E2B_coreai`); MedGemma 2 E4B GPU `33.8 tok/s`, awaiting `medgemma-2-e4b-it_coreai_*.litertlm` | Watchlist *(no 26B `.litertlm` yet)* | **Stack Verified · Model Watchlist** |
| **NVIDIA RTX (Windows / Linux)** | Wanted (`litert-lm >= 0.21` TensorRT-RTX 1.7 + MTP when drafter ships) | Watchlist *(no 26B `.litertlm` yet)* | **Needed** |
| **Intel Core Ultra NPU (OpenVINO)** | Wanted (`litert-lm >= 0.21` OpenVINO NPU) | Watchlist *(no 26B `.litertlm` yet)* | **Needed** |

---

## Priority Call-to-Action: What to Benchmark Next

With both **Apple M5 (32 GiB)** and **Apple M4 Pro (48 GiB)** now measured, the four highest-leverage blind spots for calibrating [`scripts/preflight.py --recommend`](../scripts/preflight.py) are:

1. **Priority 1 — Low-RAM Floor (`M1 / M2 · 8–16 GiB`) + `turbo-fieldfare` `.gturbo`:** Zero measured data yet below 32 GiB — especially real `tok/s` and `memory_pressure` for `litert-lm` E4B on 8–16 GiB laptops and live `.gturbo` SSD-streaming of 26B MoE.
2. **Priority 2 — The `24 GiB` Squeeze Boundary (`M3 / M4 · 16–24 GiB`):** Verify whether 26B `mlx-lm` 4-bit (`14.44 GB`) stays swap-free under realistic desktop headroom or whether `--recommend` should default 24 GiB Macs to E4B.
3. **Priority 3 — High-Memory Precision Ceiling (`64–128+ GiB` Max/Ultra) & `mlx-vlm`:** Measure `26B Q8_0` (`~25.0 GiB`) / `bfloat16` E4B (`~18 GB`) to evaluate local near-lossless clinical fidelity vs. Vertex AI, and fill the remaining unmeasured vision backend (`mlx-vlm`).
4. **Priority 4 — LiteRT-LM v0.21 Desktop Accelerators (`macOS 27.0+` Core AI ANE, TensorRT-RTX, OpenVINO NPU):** See [`docs/litert_v021_agy_report.md`](litert_v021_agy_report.md) — on **Apple M5 (`macOS 27.3`)**, `litert-lm-nightly 0.21.0` hit **`3,278 tok/s` prefill / `33.8 tok/s` decode** on MedGemma 2 E4B Metal GPU, and `ai-edge-litert-sdk-apple-coreai 2.5.0` hit **`6,565 tok/s` prefill / `54.2 tok/s` decode** (`38–58 ms` TTFT) on `gemma-4-E2B-it_coreai_4k.litertlm`. Published `medgemma-2-e4b-it.litertlm` currently ships `CPU GPU` graphs only (silently falling back to `18.4 tok/s` CPU on `--backend npu`) — awaiting `medgemma-2-e4b-it_coreai_*.litertlm` & MTP drafter ([Issue #5](https://github.com/ghchinoy/medgemma/issues/5), [Issue #6](https://github.com/ghchinoy/medgemma/issues/6)). Windows/Linux **TensorRT-RTX 1.7** and **Intel OpenVINO NPU** receipts remain wanted ([Issue #8](https://github.com/ghchinoy/medgemma/issues/8)).

### Disk Space Budgets & Staging for Tight SSDs

| Artifact / Suite | Approximate Disk Footprint | Staging Flag |
| :--- | :---: | :--- |
| **E4B · `litert-lm`** (download + import) | `~4.7 GB` *(~9.4 GB until HF blob pruned)* | `--skip-litert` |
| **E4B · `llama-server` (`Q8_0` + `mmproj`)** | `~8.6 GB` | `--skip-llama` |
| **E4B · `mlx-lm` (8-bit)** | `~8.9 GB` | `--skip-mlx` |
| **26B · `mlx-lm` (4-bit)** | `~14.4 GB` | `--skip-mlx` |
| **26B · `llama-server` (`Q4_K_M` / `Q6_K` / `Q8_0`)** | `15.3` / `21.6` / `25.0 GiB` (+`0.75 GiB` `mmproj`) | `--skip-llama` · `--gguf-file` · `--mmproj-file` |

---

## Reproducible 3-Step Manual Protocol

### Step 1 — Prepare the Machine
Connect to power, disable Low Power Mode, close heavy browser/IDE workloads, and verify no other local model servers are resident:

```bash
pgrep -fl "TurboFieldfare|llama-server|mlx_lm|serve_local_mlx|litert-lm|diffgemma|LocalMgr"
memory_pressure -Q
df -h .
uv run python scripts/preflight.py --offline
```

Proceed only when `pgrep` prints nothing and `memory_pressure` shows healthy free headroom (`>= 40%` recommended).

### Step 2 — Run the Frozen Suite(s) for Your RAM Tier
Always prefix >5 GB downloads on macOS with `HF_HUB_DISABLE_XET=1`, pass `--output-dir benchmarks/results/<chip>-<ram>gb` so you do not overwrite the baseline Markdown/CSV receipts, and run **one suite at a time** (default `--max-tokens 2048` ensures 26B `<|channel>thought` completes cleanly):

- **All Macs (8–128 GB) — MedGemma 2 E4B Text + 4 Medical Imaging Modalities:**
  ```bash
  HF_HUB_DISABLE_XET=1 NO_PROXY=127.0.0.1,localhost \
    uv run python benchmarks/bench_e4b.py --output-dir benchmarks/results/<chip>-<ram>gb
  # Tight SSD? Stage one runtime at a time with --skip-litert / --skip-llama / --skip-mlx
  ```
- **24 GB+ Macs — MedGemma 2 26B-A4B MoE Feasibility (`mlx-lm` 4-bit + `llama-server` `Q4_K_M`):**
  ```bash
  HF_HUB_DISABLE_XET=1 NO_PROXY=127.0.0.1,localhost \
    uv run python benchmarks/feasibility_26b.py --output-dir benchmarks/results/<chip>-<ram>gb
  ```
- **36–128+ GB Macs — Optional Higher-Precision (`Q6_K` / `Q8_0`) & 26B Multimodal Vision (`mmproj`):**
  ```bash
  HF_HUB_DISABLE_XET=1 NO_PROXY=127.0.0.1,localhost \
    uv run python benchmarks/feasibility_26b.py --skip-mlx \
    --gguf-file medgemma-2-26B-A4B-it-Q6_K.gguf \
    --mmproj-file mmproj-medgemma-2-26B-A4B-it-Q8_0.gguf \
    --output-dir benchmarks/results/<chip>-<ram>gb
  ```

### Step 3 — Audit & Submit Your Receipt
1. Inspect the generated JSON receipt under `benchmarks/results/` to confirm:
   - Every measured case shows `PASS` with non-empty clinical text (not truncated inside `<|channel>thought`).
   - Zero personal paths (`/Users/...`), zero tokens (`hf_...`), and zero real PHI.
2. Submit via the [**Benchmark Report Issue Template**](https://github.com/ghchinoy/medgemma/issues/new?template=benchmark.yml) (or open a PR adding your row to the table below).

---

## Community Benchmark Results

Submitted results reflect real-world workstations and are not controlled lab comparisons.

| Contributor | Hardware | RAM | OS | Model & Runtime | Peak RAM | Prefill (`tok/s`) | Decode (`tok/s`) | Notes / Receipt |
| :--- | :--- | :---: | :--- | :--- | :---: | :---: | :---: | :--- |
| Maintainer | Apple M5 | 32 GiB | macOS 26.7.3 | 26B MoE · `mlx-lm` 4-bit (`g64`) | `14.44 GB` | `322.5` | `45.3` | [`feasibility_26b.md`](../benchmarks/results/feasibility_26b.md) |
| Maintainer | Apple M5 | 32 GiB | macOS 26.7.3 | 26B MoE · `llama-server` `Q4_K_M` (`--jinja`) | `17.17 GB` | `287.2` | `31.5` | Tools PASS (`10.7s`) · [`feasibility_26b.md`](../benchmarks/results/feasibility_26b.md) |
| Maintainer | Apple M5 | 32 GiB | macOS 26.7.3 | 26B MoE · `turbo-fieldfare` (`.gturbo`, `--model medgemma2`, prefetch off) | **`2.15 GiB`** (`1.62 GiB` RSS) | — | **`20.0–21.9`** | Clean `endOfTurn` (`41f14e7`) · [`feasibility_26b.md`](../benchmarks/results/feasibility_26b.md) |
| Maintainer | Apple M5 | 32 GiB | macOS 26.7.3 | E4B · `litert-lm` v0.20.1 (`.litertlm`) | `3.21 GB` | — | `13.3–15.7` | 4/4 Imaging (`11.7–14.8s`) · [`bench_e4b.md`](../benchmarks/results/bench_e4b.md) |
| Maintainer | Apple M5 | 32 GiB | macOS 26.7.3 | E4B · `llama-server` `Q8_0` + `mmproj` | `6.71 GB` | `220.6–335.5` | `12.8–16.6` | 4/4 Imaging · [`bench_e4b.md`](../benchmarks/results/bench_e4b.md) |
| Maintainer | Apple M5 | 32 GiB | macOS 26.7.3 | E4B · `mlx-lm` 8-bit | `8.16 GB` | `115.6–132.0` | `15.3–17.1` | Text only · [`bench_e4b.md`](../benchmarks/results/bench_e4b.md) |
| Maintainer | Apple M4 Pro (20-core GPU) | 48 GiB | macOS 27.2.1 | 26B MoE · `mlx-lm` v0.32.2 4-bit (`g64`) | `14.44 GB` | `459.3` *(warm)* | `79.6` | `1.76×` M5 decode · [`feasibility_26b.md`](../benchmarks/results/m4-pro-48gb/feasibility_26b.md) |
| Maintainer | Apple M4 Pro (20-core GPU) | 48 GiB | macOS 27.2.1 | 26B MoE · `llama-server` b9860 `Q4_K_M` (`--jinja`) | `15.20 GB` | `181.2` | `51.4` | Tools PASS (`6.13s`) · 4/4 Imaging w/ `mmproj` (`49.1–52.2 tok/s`) · [`feasibility_26b.md`](../benchmarks/results/m4-pro-48gb/feasibility_26b.md) |
| Maintainer | Apple M4 Pro (20-core GPU) | 48 GiB | macOS 27.2.1 | 26B MoE · `llama-server` b9860 `Q6_K` (`--jinja`) | `~22.6 GB` | `203.4` | `46.9` | Tools PASS (`9.21s`), `mp 67%→20%` · [`feasibility_26b.md`](../benchmarks/results/m4-pro-48gb/feasibility_26b.md) |
| Maintainer | Apple M4 Pro (20-core GPU) | 48 GiB | macOS 27.2.1 | 26B MoE · `LocalMgr :4891` (`llama.cpp` `Q4_K_M` / `MLX` 4-bit) | — | `265.3` | `51.5` / `66.0` | Cold auto-wake + Tools PASS (`5.83s`) · [`feasibility_26b.md`](../benchmarks/results/m4-pro-48gb/feasibility_26b.md) |
| Maintainer | Apple M4 Pro (20-core GPU) | 48 GiB | macOS 27.2.1 | E4B · `litert-lm` v0.20.1 (`.litertlm`) | `3.45 GB` | — | `16.6–25.9` | 4/4 Imaging (`8.05–8.59s`) · [`bench_e4b.md`](../benchmarks/results/m4-pro-48gb/bench_e4b.md) |
| Maintainer | Apple M4 Pro (20-core GPU) | 48 GiB | macOS 27.2.1 | E4B · `llama-server` b9860 `Q8_0` + `mmproj` | `8.61 GB` | `348.6–411.0` | `40.5–41.2` | 4/4 Imaging (`12.1–15.6s`) · `LocalMgr :4891` `38.7–39.5 tok/s` · [`bench_e4b.md`](../benchmarks/results/m4-pro-48gb/bench_e4b.md) |
| Maintainer | Apple M4 Pro (20-core GPU) | 48 GiB | macOS 27.2.1 | E4B · `mlx-lm` v0.32.2 8-bit | `8.24 GB` | `730.6` *(warm)* | `42.4–42.8` | Text only · [`bench_e4b.md`](../benchmarks/results/m4-pro-48gb/bench_e4b.md) |
