# Genkit Go MedGemma 2 Specializer (`specializer/`)

> **Graduated Control Plane (`medgemma-czo.4`) — HAI-DEF Non-Diagnostic (`SOC-2018 29-1000`):** Graduated from `examples/genkit-go-specializer/` after passing **Gate 1** (`medgemma-czo.2`, two full Non-Compensatory All-Aspect Pass winners on blind `ncbi/TrialGPT` `N_test=92`) and **Gate 2** (`medgemma-czo.3`, clean multi-dataset replication on MIT `qiaojin/PubMedQA` `pqa_labeled` `N_test=300`, `maybe=33 >= 30`, Small-Sample Variance Disclaimer off).

Adapts *Model Specializer* (Gao et al., 2026, [`arXiv:2612.25603v2`](https://arxiv.org/abs/2612.25603)) to a typed **Genkit Go (`v1.15.0`)** control plane backed by zero-LLM deterministic auditors, an Apple Silicon Single-Model-Owner mutex, and async `mlx_lm.lora` + `mlx_lm.fuse` execution.

- **Full Architecture, Empirical Evidence & Practitioner Guide:** [`docs/genkit_go_specializer.md`](../docs/genkit_go_specializer.md)
- **Portable Agent Skill:** [`skills/medgemma-specializer/SKILL.md`](../skills/medgemma-specializer/SKILL.md)
- **Clinician Scenario Intake & Viability Ledger:** [`docs/CLINICIAN_SCENARIOS.md`](../docs/CLINICIAN_SCENARIOS.md)

## Architecture (Control Plane vs. Tensor Engine)

```text
specializerFlow / rung13ShootoutFlow (Genkit Go v1.15 · Dev UI Traceable · Append-Only JSONL Ledger)
  ├─ Stage 1: auditMPQ1DataHygiene      ──▶ scripts/audit_receipts.py data-hygiene  [HARD_VETO on leakage]
  ├─ Stage 2: evaluateSFTEligibility    ──▶ scripts/audit_receipts.py sft-gate      [HARD_VETO math / NO_GO N<200]
  ├─ Stage 3: Baseline Receipt Check    ──▶ locked blind baseline receipt (zero test-set peeking)
  ├─ Stage 4: Closed-Loop Adaptation    ──▶ Rung 1-3: vertexai/gemini-4-neon + gemini-helium OR local 26B
  │                                                   + Zero-Leakage Guard + Non-Compensatory ShouldRetainCandidate()
  │                                         Rung 4:   AppleSiliconMutex -> startTrainJob / pollTrainJob / fuseAdapter
  │                                                   (scripts/mlx_lora_worker.py class_weighted + nan/0-token guard)
  └─ Stage 5: auditBenchmarkReceipts    ──▶ scripts/audit_receipts.py receipts      [HARD_VETO ungrounded / rationalized]
```

## Pluggable Orchestrator & Worker Configuration

| Env Var | Vertex AI / Google AI | 100% Local Offline |
| :--- | :--- | :--- |
| `SPECIALIZER_ORCHESTRATOR` | `vertexai/gemini-4-neon` *(or `googleai/gemini-4-neon`)* | `medgemma/medgemma-2-26B-A4B-it-Q4_K_M.gguf` |
| `SPECIALIZER_WORKER` | `vertexai/gemini-helium` *(or `googleai/gemini-helium`)* | `medgemma/medgemma-2-e4b-it` |
| `SPECIALIZER_TARGET` | `medgemma/medgemma-2-e4b-it` | `medgemma/medgemma-2-e4b-it` |
| `MEDGEMMA_BASE_URL` | `http://127.0.0.1:8092/v1` | `http://127.0.0.1:8091/v1` |

## Quickstart & CI-Verified Commands

```bash
cd specializer

# 1. Run full offline deterministic veto, mutex, worker & shootout race tests (CI-gated)
go test -v -race ./...

# 2. Run a deterministic dry-run 5-stage control-plane audit from CLI
go run . -run -dry-run \
  -dataset-name trial_stress_v1_2 \
  -target-rung rung_1_3_prompt \
  -baseline-receipt benchmarks/results/lora_spike/stress/eval_abstention_E4B-mlx-8bit-base-nothink_20261219T202341Z.json \
  -candidate-receipt benchmarks/results/stress_v1_2/eval_abstention_E4B-mlx-8bit-v1.2-nothink_20261219T232814Z.json \
  -candidate-report benchmarks/results/stress_v1_2/eval_abstention.md

# 3. Run closed-loop Rung 1-3 optimization (-dataset-bench trialgpt|pubmedqa)
GOOGLE_CLOUD_PROJECT=<your-gcp-project> GOOGLE_CLOUD_LOCATION=global \
SPECIALIZER_ORCHESTRATOR=vertexai/gemini-4-neon \
SPECIALIZER_WORKER=vertexai/gemini-helium \
NO_PROXY=127.0.0.1,localhost \
go run . -shootout -dataset-bench pubmedqa \
  -arm-name vertexai_neon_helium_pubmedqa \
  -iterations 3 -max-val-rows 60 \
  -target-base-url http://127.0.0.1:8092/v1 \
  -target-model medgemma-2-E4B-it-Q8_0.gguf \
  -run-blind-test

# 4. Launch Genkit Developer UI to visually inspect flows, tools, and traces
npx genkit-cli start -- go run .
```
