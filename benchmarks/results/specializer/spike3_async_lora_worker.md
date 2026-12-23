# Spike 3 Report: Async Local MLX LoRA Worker & Apple Silicon Single-Model-Owner Mutex (`medgemma-ran.3`)

> **Experimental Spike — HAI-DEF Non-Diagnostic (`SOC-2018 29-1000`):** Records live Apple M5 hardware telemetry and offline Go/Python verification for **Spike 3** of experimental epic `medgemma-ran`: running `mlx_lm.lora` + `mlx_lm.fuse` asynchronously from Genkit Go without Dev UI / HTTP timeouts, unified-RAM collisions, or orphaned processes.

## 1. Go / No-Go Exit Gate Verdict: **GO** (Unblocks Spike 4)

| Exit Gate Requirement | Verified Outcome | Evidence |
| :--- | :---: | :--- |
| Single-Model-Owner PID file mutex + stale dead-PID lock recovery + `memory_pressure -Q` parser | **PASS** | `TestAppleSiliconMutexExclusivityAndStaleLockRecovery` · [`mutex.go`](../../../examples/genkit-go-specializer/mutex.go) |
| Async `startTrainJob` / `pollTrainJob` / `fuseAdapter` Genkit Dev UI tools (no sync HTTP timeout) | **PASS** | `TestAsyncLoRAWorkerLifecycleAndFuse` · [`worker.go`](../../../examples/genkit-go-specializer/worker.go) |
| Interrupted-worker crash detection (`INTERRUPTED_RESUMABLE`) & automatic checkpoint resume | **PASS** | `TestAsyncLoRAWorkerCrashRecoveryResume` |
| Deterministic `class_weighted` minority oversampling strictly on `train.jsonl` (mitigating `>=80%` skew per `arXiv:2612.25603v2`) | **PASS** | `test_class_weighted_oversampling_reduces_severe_skew_deterministically` · [`mlx_lora_worker.py`](../../../scripts/mlx_lora_worker.py) |
| Live Apple M5 2-step `mlx_lm.lora` + `mlx_lm.fuse` probe on `E4B 8-bit` (`max_seq_length=1536`) | **PASS (`18.1s` train + `5.91s` fuse)** | [`spike3_async_lora_worker.json`](spike3_async_lora_worker.json) |
| Zero orphaned `mlx_lm` processes & full scratch weight cleanup | **PASS (`ZERO_ORPHAN_MLX_PIDS`, `58%` free RAM)** | Verified post-run via `pgrep` & `memory_pressure -Q` |

---

## 2. Live Apple M5 Telemetry (`nativ-community/medgemma-2-E4B-it-8bit`, 32 GiB RAM)

Captured live on an idle Apple M5 (`32 GiB` unified RAM, zero competing servers) via `scripts/mlx_lora_worker.py` (`iters=2`, `num_layers=4`, `lr=3e-5`, `max_seq_length=1536`, `save_every=1`, `loss_weighting=class_weighted`; raw receipt in [`spike3_async_lora_worker.json`](spike3_async_lora_worker.json)):

| Stage | Status | Wall Time | Peak Metal RAM | `memory_pressure -Q` Free % | Loss / Artifact Proof |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`mlx_lm.lora` (2 steps, `class_weighted`)** | **`COMPLETED`** | **`18.1s`** | **`12.086 GB`** | `61%` start → **`19%` min** → `55%` end | Train `0.660` (`557` trained tokens) · Val **`0.740 → 0.624`** · `0000001` & `0000002` checkpoints saved |
| **`mlx_lm.fuse` (standalone fused export)** | **`FUSED`** | **`5.91s`** | — | `58%` post-cleanup | Emitted standalone sharded safetensors (`model-00001/00002`) + `config.json` + `chat_template.jinja` |

---

## 3. Critical Production Trap Caught by Live M5 Probe

- **`--mask-prompt` + short `--max-seq-length` silently produces `Trained Tokens 0` → `Train loss nan`:**
  - Our initial probe at `--max-seq-length 1024` truncated `1,357–1,456`-token clinical extraction prompts *before* the assistant JSON completion began. Because `--mask-prompt` masks prompt tokens, `mlx_lm.lora` logged `Trained Tokens 0` and **`Train loss nan`**, yet still exited with `returncode == 0`!
  - **Hardening Added to [`scripts/mlx_lora_worker.py`](../../../scripts/mlx_lora_worker.py):** `parse_mlx_lora_log()` now deterministically detects `Train/Val loss nan` or `Trained Tokens 0` (`nan_or_zero_tokens_detected: true`) and forces `status = "FAILED"` (`returncode = 2`) with an actionable message instructing the orchestrator to raise `--max-seq-length` above the longest prompt + completion (`>= 1536` for extraction prompts).
  - Re-running at `--max-seq-length 1536` immediately restored finite gradients (`557` trained tokens, Val loss `0.740 → 0.624`, `nan_or_zero_tokens_detected: false`).

---

## 4. Verification Summary
- `uv run pytest -q`: **88/88 Python tests PASS** (including `tests/test_mlx_lora_worker.py`).
- `cd examples/genkit-go-specializer && go test -v -race ./...`: **10/10 Go tests PASS**.
- `uv run ruff check`: **All checks passed**; zero `/Users/` paths or weight blobs committed.
