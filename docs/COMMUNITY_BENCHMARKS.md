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
| **Apple M3 / M4 / M5 Pro · 36–48 GiB** | Wanted | Wanted (`Q4_K_M`, `Q6_K`, `mlx` 4/6-bit) | **Needed** |
| **Apple M2 / M3 / M4 Max / Ultra · 64–128+ GiB** | Wanted (`bfloat16` E4B) | Wanted (`8-bit` / `Q8_0` / `bfloat16` 26B) | **Needed** |
| **Orchestrators & Vision Backends** | Wanted (`LocalMgr :4891`, `mlx-vlm`) | Wanted (`LocalMgr :4891`, 26B `mmproj`) | **Needed** |

---

## Reproducible 3-Step Manual Protocol

### Step 1 — Prepare the Machine
Connect to power, disable Low Power Mode, close heavy browser/IDE workloads, and verify no other local model servers are resident:

```bash
pgrep -fl "TurboFieldfare|llama-server|mlx_lm|litert-lm|diffgemma"
memory_pressure -Q
uv run python scripts/preflight.py --offline
```

Proceed only when `pgrep` prints nothing and `memory_pressure` shows healthy free headroom (`>= 40%` recommended).

### Step 2 — Run the Frozen Suite(s) for Your RAM Tier
Always prefix >5 GB downloads on macOS with `HF_HUB_DISABLE_XET=1`, and run **one suite at a time**:

- **All Macs (8–128 GB) — MedGemma 2 E4B Text + 4 Medical Imaging Modalities:**
  ```bash
  HF_HUB_DISABLE_XET=1 NO_PROXY=127.0.0.1,localhost uv run python benchmarks/bench_e4b.py
  ```
- **24 GB+ Macs — MedGemma 2 26B-A4B MoE Feasibility (`mlx-lm` 4-bit + `llama-server` `Q4_K_M`):**
  ```bash
  HF_HUB_DISABLE_XET=1 NO_PROXY=127.0.0.1,localhost uv run python benchmarks/feasibility_26b.py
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
