---
name: medgemma-benchmark
description: Runs reproducible local MedGemma 2 (E4B multimodal and/or 26B-A4B MoE) hardware benchmarks on Apple Silicon, audits the generated JSON/CSV/Markdown receipts for clinical-safety and privacy hygiene, and drafts a clean submission for docs/COMMUNITY_BENCHMARKS.md or a GitHub benchmark issue. Use when the user asks to benchmark MedGemma 2 on their Mac, measure tok/s or memory footprint, or contribute hardware telemetry.
license: Apache-2.0
compatibility: Requires macOS Apple Silicon, uv, huggingface-hub (with accepted HAI-DEF terms), and at least one local runtime (litert-lm >= 0.20.1, llama-server, or mlx-lm).
---

# MedGemma 2 Community Benchmarking Skill

Use this skill to collect **reproducible, apples-to-apples MedGemma 2 hardware telemetry** on the user's machine and package a clean community benchmark report.

---

## 1. Safety & Validity Guardrails

1. **Single-Model-Owner Rule:** Never run two benchmarks or model servers concurrently. Unified RAM and Metal contention invalidate `tok/s` and `memory_pressure` telemetry.
2. **Zero Real PHI & Zero Leaks:** Use only the repo's frozen synthetic text prompts and public CC0 / CC BY-SA 4.0 imaging fixtures (`benchmarks/cases/e4b_cases.json`). Audit every receipt before sharing to ensure zero `/Users/...` home paths, zero `hf_` tokens, and zero real patient data.
3. **Output Validity Gate:** A fast `tok/s` number is invalid if the model truncated inside `<|channel>thought` and emitted empty `content` or failed tool calling. Always verify `PASS` status and non-empty clinical text.

---

## 2. Step-by-Step Benchmarking Procedure

### Step 1 — Clean-Host Preflight
Verify hardware specs, unified RAM, free disk space (`df -h .`), live `memory_pressure`, installed runtimes, and zero competing model servers:

```bash
pgrep -fl "TurboFieldfare|llama-server|mlx_lm|serve_local_mlx|litert-lm|diffgemma|LocalMgr"
memory_pressure -Q
df -h .
uv sync
uv run python scripts/preflight.py --recommend --modality multimodal --need-tools
```

- If `pgrep` lists any active model server, ask the user before stopping it (do not proceed with dirty memory).
- If `litert-lm` is `< 0.20.1`, upgrade it first (`uv tool upgrade litert-lm`).
- Check disk headroom before downloading: E4B uses `~19–24 GB` combined (`~8–9 GB` per runtime when staged via `--skip-litert` / `--skip-llama` / `--skip-mlx`), and 26B uses `14.4 GB` (`mlx` 4-bit) + `15.3 GiB` (`Q4_K_M`) / `21.6 GiB` (`Q6_K`) / `25.0 GiB` (`Q8_0`).

### Step 2 — Choose Suites Based on Unified RAM
- **8–16 GiB Macs:** Run **E4B only** (`benchmarks/bench_e4b.py`). Skip in-RAM 26B (`feasibility_26b.py`) unless evaluating `turbo-fieldfare` `.gturbo` SSD-streaming on macOS 26+.
- **24 GiB Macs:** Run `benchmarks/bench_e4b.py` first; optionally run `benchmarks/feasibility_26b.py --skip-llama` (`mlx-lm` 4-bit uses `~14.4 GB`) with heavy apps closed.
- **32 GiB+ Macs:** Run **both** `benchmarks/bench_e4b.py` and `benchmarks/feasibility_26b.py` sequentially. On **36–48 GiB+ Macs**, also consider `--gguf-file medgemma-2-26B-A4B-it-Q6_K.gguf` (or `Q8_0` on `64 GiB+`) and `--mmproj-file mmproj-medgemma-2-26B-A4B-it-Q8_0.gguf` for 26B 4-modality vision.

### Step 3 — Execute Frozen Benchmark Harness(es)
Always set `HF_HUB_DISABLE_XET=1` (prevents macOS `hf-xet` URL expiry on >5 GB downloads), `NO_PROXY=127.0.0.1,localhost`, and `--output-dir benchmarks/results/<chip>-<ram>gb` so baseline receipts are not overwritten (both harnesses default to `--max-tokens 2048` and record kernel `peak_footprint_gb` alongside `peak_rss_gb` + `runtime_versions`):

```bash
# E4B text + 4 medical imaging modalities (radiology, dermatology, pathology, ophthalmology)
HF_HUB_DISABLE_XET=1 NO_PROXY=127.0.0.1,localhost \
  uv run python benchmarks/bench_e4b.py --output-dir benchmarks/results/<chip>-<ram>gb

# 26B-A4B MoE feasibility (24 GB+ Macs; add --gguf-file / --mmproj-file on 36 GB+ Macs)
HF_HUB_DISABLE_XET=1 NO_PROXY=127.0.0.1,localhost \
  uv run python benchmarks/feasibility_26b.py --output-dir benchmarks/results/<chip>-<ram>gb

# Optional (32 GB+ Macs): Quantization Clinical-Fidelity Drift Audit (medgemma-wbd)
# Compares Q4_K_M / Q8_0 / MLX against lossless E4B BF16 & 26B Q6_K on Stress v1 + 9-case parity
# (Note: 26B Q6_K is 21.6 GiB -> leaves ~5% free RAM on 32 GiB Macs; best on 36-48 GB+ Macs)
HF_HUB_DISABLE_XET=1 NO_PROXY=127.0.0.1,localhost \
  uv run python benchmarks/eval_quant_drift.py --output-dir benchmarks/results/<chip>-<ram>gb/quant_drift
```

### Step 4 — Audit Receipts Before Sharing
Inspect the generated files under `benchmarks/results/` (`bench_e4b_*.json`, `bench_e4b.csv`, `bench_e4b.md`, `feasibility_26b_*.json`, `feasibility_26b.md`):

1. Confirm all tested cases report `PASS` with coherent non-empty outputs (check `output_preview`).
2. Confirm no personal home paths or tokens leaked:
   ```bash
   grep -rn "/Users/\|hf_" benchmarks/results/ || true
   ```
3. Verify no temporary `llama-server` or `litert-lm serve` process remains running (`pgrep`).

### Step 5 — Format the Submission
Present the user with:
1. A clean **Markdown row** ready to append to [`docs/COMMUNITY_BENCHMARKS.md`](../../docs/COMMUNITY_BENCHMARKS.md).
2. A pre-filled summary matching [`.github/ISSUE_TEMPLATE/benchmark.yml`](../../.github/ISSUE_TEMPLATE/benchmark.yml) (Hardware, Runtime versions, Observed Metrics table, and sanitized JSON receipt) so they can submit an issue or PR in one step.
