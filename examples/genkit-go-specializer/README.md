# Experimental Genkit Go MedGemma 2 Specializer (`medgemma-ran.1`)

> **Experimental Spike — HAI-DEF Non-Diagnostic (`SOC-2018 29-1000`):** This isolated Go module implements **Spike 1** of experimental epic `medgemma-ran`, adapting *Model Specializer* (Gao et al., 2026, [`arXiv:2612.25603v2`](https://arxiv.org/abs/2612.25603)) from ADK + older Gemini to a **Genkit Go (`v1.15+`) control plane** backed by zero-LLM deterministic auditors and durable JSONL run ledgers.

## Architecture (Control Plane vs. Tensor Engine)

```text
specializerFlow (Genkit Go v1.15+ · Dev UI Traceable · Append-Only JSONL Ledger)
  ├─ Stage 1: auditMPQ1DataHygiene      ──▶ scripts/audit_receipts.py data-hygiene  [HARD_VETO on leakage]
  ├─ Stage 2: evaluateSFTEligibility    ──▶ scripts/audit_receipts.py sft-gate      [HARD_VETO math / NO_GO N<200]
  ├─ Stage 3: Baseline Receipt Check    ──▶ validates authoritative baseline JSON receipt
  ├─ Stage 4: Candidate Proposal / Job  ──▶ pluggable orchestrator (gemini-4-neon / gemini-helium / local 26B)
  │           + startTrainJob / pollTrainJob / fuseAdapter (AppleSiliconMutex + scripts/mlx_lora_worker.py)
  └─ Stage 5: auditBenchmarkReceipts    ──▶ scripts/audit_receipts.py receipts      [HARD_VETO ungrounded / rationalized]
```

## Pluggable Orchestrator & Worker Configuration

| Env Var | Default (Gemini API / Vertex AI) | Default (100% Local Offline) |
| :--- | :--- | :--- |
| `SPECIALIZER_ORCHESTRATOR` | `googleai/gemini-4-neon` *(or `vertexai/gemini-4-neon`)* | `medgemma/medgemma-2-26B-A4B-it-Q4_K_M.gguf` |
| `SPECIALIZER_WORKER` | `googleai/gemini-helium` *(or `vertexai/gemini-helium`)* | `medgemma/medgemma-2-e4b-it` |
| `SPECIALIZER_TARGET` | `medgemma/medgemma-2-e4b-it` | `medgemma/medgemma-2-e4b-it` |
| `MEDGEMMA_BASE_URL` | `http://127.0.0.1:8091/v1` | `http://127.0.0.1:8091/v1` |

## Quickstart & Offline Verification

```bash
cd examples/genkit-go-specializer

# 1. Run full offline deterministic veto & ledger unit test suite (zero network / zero GPU)
go test -v -race ./...

# 2. Run a deterministic dry-run control-plane pass from CLI
go run . -run -dry-run \
  -dataset-name trial_stress_v1_2 \
  -target-rung rung_1_3_prompt \
  -baseline-receipt benchmarks/results/lora_spike/stress/eval_abstention_E4B-mlx-8bit-base-nothink_20261219T202341Z.json \
  -candidate-receipt benchmarks/results/stress_v1_2/eval_abstention_E4B-mlx-8bit-v1.2-nothink_20261219T232814Z.json \
  -candidate-report benchmarks/results/stress_v1_2/eval_abstention.md

# 3. Launch Genkit Developer UI to visually inspect flows, tools, and traces
npx genkit-cli start -- go run .
```
