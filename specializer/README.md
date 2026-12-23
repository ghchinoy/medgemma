# MedGemma 2 Genkit Go Specializer

A typed **Genkit Go (`v1.15`)** control plane that optimizes and audits local **MedGemma 2** (`E4B` / `26B-A4B`) clinical workflows across the 6-Rung Adaptation Ladder — from closed-loop Rung 1–3 boundary-rule search (`vertexai/gemini-4-neon` + `gemini-helium`, or 100% local `26B`) to early-stopped, `class_weighted` Apple Silicon MLX LoRA + `mlx_lm.fuse`. Every stage is gated by zero-LLM deterministic auditors (`MPQ-1` split hygiene, `sft-gate`, 2,000-draw paired bootstrap CIs, and Baseline Retention) with mandatory Clinician-in-the-Loop (`HITLGate`) sign-off.

[![CI](https://github.com/ghchinoy/medgemma/actions/workflows/ci.yml/badge.svg)](https://github.com/ghchinoy/medgemma/actions/workflows/ci.yml)
![Go 1.24+](https://img.shields.io/badge/Go-1.24%2B-00ADD8?logo=go&logoColor=white)
![Genkit Go v1.15](https://img.shields.io/badge/Genkit%20Go-v1.15-4285F4)
[![License](https://img.shields.io/badge/License-Apache%202.0-2ea44f)](../LICENSE)

## Table of Contents

- [Installation](#installation)
- [Usage](#usage)
- [Architecture & Configuration](#architecture--configuration)
- [Local Development Setup](#local-development-setup)
- [Publishing & Deployment](#publishing--deployment)
- [Troubleshooting](#troubleshooting)
- [Contributing](#contributing)
- [License & Clinical Disclaimer](#license--clinical-disclaimer)

---

## Installation

### Prerequisites
- **Go 1.24+** (module `github.com/ghchinoy/medgemma/specializer`)
- **Python 3.11+** and [`uv`](https://docs.astral.sh/uv/) (runs the repo's zero-LLM deterministic auditors and MLX worker)
- **Optional for live runs:** Local `llama-server` (`brew install llama.cpp`) or `mlx-lm` on Apple Silicon; optional Google Cloud ADC (`GOOGLE_CLOUD_PROJECT`) for Vertex AI Gemini orchestration

### Sync & Build

```bash
git clone https://github.com/ghchinoy/medgemma.git
cd medgemma
uv sync --frozen
cd specializer && go build .
```

---

## Usage

### 1. Run a 5-Stage Deterministic Dry-Run Audit (Zero GPU / Zero Network)

```bash
cd specializer
go run . -run -dry-run \
  -dataset-name trial_stress_v1_2 \
  -target-rung rung_1_3_prompt \
  -baseline-receipt benchmarks/results/lora_spike/stress/eval_abstention_E4B-mlx-8bit-base-nothink_20261219T202341Z.json \
  -candidate-receipt benchmarks/results/stress_v1_2/eval_abstention_E4B-mlx-8bit-v1.2-nothink_20261219T232814Z.json \
  -candidate-report benchmarks/results/stress_v1_2/eval_abstention.md
```

Runs `MPQ-1` split hygiene, `sft-gate`, baseline/candidate verification, and Receipt-Grounding / Anti-Rationalization auditing, writing an append-only JSONL ledger and printing the structured verdict:

```json
{
  "run_id": "run_trial_stress_v1_2_...",
  "final_verdict": "CANDIDATE_APPROVED",
  "hitl_gate": {
    "requires_human_signoff": true
  }
}
```

### 2. Run a Closed-Loop Rung 1–3 Optimization Shootout

Start a single local MedGemma 2 target server (`llama-server` on `:8092` with `--jinja --reasoning off --reasoning-budget 0`), then run 3 validation iterations plus 1 blind held-out test pass (`-dataset-bench trialgpt` or `pubmedqa`):

```bash
cd specializer
GOOGLE_CLOUD_PROJECT=<your-gcp-project> GOOGLE_CLOUD_LOCATION=global \
SPECIALIZER_ORCHESTRATOR=vertexai/gemini-4-neon \
SPECIALIZER_WORKER=vertexai/gemini-helium \
NO_PROXY=127.0.0.1,localhost \
go run . -shootout -dataset-bench pubmedqa \
  -arm-name vertexai_neon_helium_pubmedqa \
  -iterations 3 -max-val-rows 60 \
  -target-base-url http://127.0.0.1:8092/v1 \
  -target-model medgemma-2-E4B-it-Q8_0.gguf \
  -run-blind-test \
  -shootout-out-dir ../.run/specializer_run
```

*(For 100% offline local operation, set `SPECIALIZER_ORCHESTRATOR=medgemma/medgemma-2-26B-A4B-it-Q4_K_M.gguf` and `SPECIALIZER_WORKER=medgemma/medgemma-2-e4b-it`.)*

### 3. Inspect Flows & Tool Traces in the Genkit Developer UI

```bash
cd specializer
npx genkit-cli start -- go run .
```

Opens the Genkit Developer UI (`http://localhost:4000`) to inspect `specializerFlow`, `rung13ShootoutFlow`, and all deterministic Auditor and Async MLX LoRA tools interactively.

---

## Architecture & Configuration

Adapts *Model Specializer* (Gao et al., 2026, [`arXiv:2612.25603v2`](https://arxiv.org/abs/2612.25603)) into a Go control plane cleanly decoupled from Python tensor engines and zero-LLM auditors:

```text
specializerFlow / rung13ShootoutFlow  (Genkit Go v1.15 · Dev UI Traceable · Append-Only JSONL Ledger)
  ├─ Stage 1: auditMPQ1DataHygiene      ──▶ scripts/audit_receipts.py data-hygiene  [HARD_VETO on leakage]
  ├─ Stage 2: evaluateSFTEligibility    ──▶ scripts/audit_receipts.py sft-gate      [HARD_VETO math / NO_GO N<200]
  ├─ Stage 3: Baseline Receipt Check    ──▶ locked blind baseline receipt (zero test-set peeking)
  ├─ Stage 4: Closed-Loop Adaptation    ──▶ Rung 1-3: vertexai/gemini-4-neon + gemini-helium OR local 26B
  │                                                   + Zero-Leakage Guard + Non-Compensatory ShouldRetainCandidate()
  │                                         Rung 4:   AppleSiliconMutex -> startTrainJob / pollTrainJob / fuseAdapter
  │                                                   (scripts/mlx_lora_worker.py class_weighted + nan/0-token guard)
  └─ Stage 5: auditBenchmarkReceipts    ──▶ scripts/audit_receipts.py receipts      [HARD_VETO ungrounded / rationalized]
```

### Pluggable Model Roles (Environment Variables)

| Env Var | Vertex AI / Google AI | 100% Local Offline (`compat_oai`) |
| :--- | :--- | :--- |
| `SPECIALIZER_ORCHESTRATOR` | `vertexai/gemini-4-neon` *(or `googleai/gemini-4-neon`)* | `medgemma/medgemma-2-26B-A4B-it-Q4_K_M.gguf` |
| `SPECIALIZER_WORKER` | `vertexai/gemini-helium` *(or `googleai/gemini-helium`)* | `medgemma/medgemma-2-e4b-it` |
| `SPECIALIZER_TARGET` | `medgemma/medgemma-2-e4b-it` | `medgemma/medgemma-2-e4b-it` |
| `MEDGEMMA_BASE_URL` | `http://127.0.0.1:8092/v1` | `http://127.0.0.1:8091/v1` |

### Deeper Guides & Empirical Evidence
- **Full Architecture, Spikes 1–4 & Graduation Gates 1–2:** [`docs/genkit_go_specializer.md`](../docs/genkit_go_specializer.md)
- **Portable Agent Skill:** [`skills/medgemma-specializer/SKILL.md`](../skills/medgemma-specializer/SKILL.md)
- **Audited Receipts:** [Gate 1 (`ncbi/TrialGPT` `All-Aspect PASS`)](../benchmarks/results/specializer/gate1_trialgpt_all_aspect.md) · [Gate 2 (`qiaojin/PubMedQA` `N_test=300`)](../benchmarks/results/specializer/gate2_pubmedqa_replication.md)

---

## Local Development Setup

```bash
git clone https://github.com/ghchinoy/medgemma.git
cd medgemma
uv sync --frozen                 # Python environment required by deterministic auditor tests

cd specializer
gofmt -l .                       # Must produce empty output
go vet ./...
go test -v -race ./...           # Runs all 13 deterministic veto, mutex, worker & shootout tests
```

### Ports, Locks & Runtime Invariants
- **Ports:** `:8092` (default local target `llama-server` during `-shootout`), `:8091` (default `MEDGEMMA_BASE_URL`), `:4000` (Genkit Developer UI).
- **Single-Model-Owner Lock (`AppleSiliconMutex`):** Never run local eval servers and `mlx_lm.lora` concurrently on the same Mac. Lock files live in `.run/` and automatically recover stale dead-PID locks.
- **Lazy Plugin Init:** `vertexai` and `googleai` plugins initialize *only* when an explicit role uses that provider, so offline tests and local runs never require cloud credentials.

---

## Publishing & Deployment

This Go module is maintained and executed directly from source inside [`ghchinoy/medgemma`](https://github.com/ghchinoy/medgemma) — it is **not published as a standalone pre-built binary release**. Build a local CLI binary with `cd specializer && go build -o specializer .` or invoke via `go run .` and [`skills/medgemma-specializer/SKILL.md`](../skills/medgemma-specializer/SKILL.md).

---

## Troubleshooting

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| `HTTP 400 Direct IP access is not allowed` | Shell `HTTP_PROXY` intercepting local `:8092` | Export `NO_PROXY=127.0.0.1,localhost` (set automatically inside `shootout.go` subprocesses). |
| Vertex AI `404` on `gemini-4-neon` / `gemini-helium` | Regional endpoint used instead of `global` | Set `GOOGLE_CLOUD_LOCATION=global` alongside `GOOGLE_CLOUD_PROJECT`. |
| `ErrModelLockHeld` when launching MLX LoRA | Another repo-managed model job holds `AppleSiliconMutex` | Stop the active eval/training job first; dead-PID locks auto-recover on the next `Acquire()`. |
| `nan_or_zero_tokens_detected` in `mlx_lora_worker.py` | `--mask-prompt` truncated prompts shorter than `max_seq_length` | Keep `--max-seq-length >= 1536` (enforced by default in `worker.go` and `scripts/mlx_lora_worker.py`). |

---

## Contributing

Pull requests and new zero-PHI clinical benchmark adapters are welcome! For new providers (e.g., Vertex AI Managed Tuning worker) or datasets, please open an issue first to align on scope, or submit a [**Clinician Scenario Viability Request**](https://github.com/ghchinoy/medgemma/issues/new?template=clinical-scenario.yml) (see [`docs/CLINICIAN_SCENARIOS.md`](../docs/CLINICIAN_SCENARIOS.md)).

Before opening a PR:
1. Run `gofmt -l .`, `go vet ./...`, and `go test -v -race ./...` inside `specializer/`.
2. Keep all fixtures **100% synthetic or publicly de-identified** — never commit raw third-party datasets, model weights, GCP project IDs, or personal `/Users/...` paths.
3. Preserve zero-LLM deterministic auditing (never add reference-free LLM-as-a-judge loops) and `HITLGate` framing.

---

## License & Clinical Disclaimer

- **License:** [Apache License 2.0](../LICENSE).
- **HAI-DEF Non-Diagnostic Framing (`SOC-2018 29-1000`):** MedGemma 2 weights are governed separately by Google's [HAI-DEF Terms of Use](https://developers.google.com/health-ai-developer-foundations/terms). Outputs and specialized prompts/adapters support clinician-in-the-loop research and documentation readiness only — never autonomous diagnosis or clinical orders. Zero real PHI.
