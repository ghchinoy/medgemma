# Spike 1 Report: Genkit Go MedGemma 2 Specializer Control Plane (`medgemma-ran.1`)

> **Experimental Spike — HAI-DEF Non-Diagnostic (`SOC-2018 29-1000`):** This report records verified control-plane engineering evidence for **Spike 1** of experimental epic `medgemma-ran`, evaluating whether **Genkit Go (`v1.15.0`)** can serve as a typed, traceable, hard-veto control plane inspired by *Model Specializer* (Gao et al., 2026, [`arXiv:2612.25603v2`](https://arxiv.org/abs/2612.25603)).

## 1. Go / No-Go Exit Gate Verdict: **GO** (Advance to Spikes 2 & 3)

| Exit Gate Requirement | Verified Outcome | Evidence |
| :--- | :---: | :--- |
| Isolated Go module under `examples/genkit-go-specializer/` (`Genkit Go v1.15.0`) | **PASS** | [`examples/genkit-go-specializer/go.mod`](../../../examples/genkit-go-specializer/go.mod) |
| Pluggable orchestrator & worker config (`gemini-4-neon` / `gemini-helium` via `googleai`/`vertexai`, local `26B`/`E4B` via `compat_oai`) | **PASS** | `TestRoleConfigParsingAndDefaults` · [`models.go`](../../../examples/genkit-go-specializer/models.go) |
| Append-only JSONL run ledger + atomic summary snapshot + resume inspection | **PASS** | `TestLedgerPersistenceAndResume` · [`ledger.go`](../../../examples/genkit-go-specializer/ledger.go) |
| Stage 1 `MPQ-1` data-hygiene `HARD_VETO` on overlapping `patient_id` | **PASS (100% veto)** | `TestSpecializerHardVetoOnMPQ1Leakage` |
| Stage 2 `sft-gate` `HARD_VETO` on `clinical_calculation` math SFT | **PASS (100% veto)** | `TestSpecializerHardVetoOnClinicalMathSFT` |
| Stage 2 `sft-gate` `NO_GO_PREFER_PROMPTING` on `N_train=28 < 200` for `rung_4_lora` | **PASS (100% gate)** | `TestSpecializerSoftGateSmallNPreferPrompting` |
| Stage 5 Decoupled Receipt Auditor `HARD_VETO` on tampered metrics + post-hoc rationalization | **PASS (100% veto)** | `TestSpecializerHardVetoOnTamperedAndRationalizedReport` |
| End-to-end 5-stage CLI & Go test pass on real committed Stress v1.2 receipts (`6` rows / `42` cells) | **PASS (`895 ms`)** | [`spike1_control_plane_receipt.json`](spike1_control_plane_receipt.json) · `TestSpecializerEndToEndDryRunPassesRealReceipts` |

---

## 2. Key Architectural Findings Discovered in Spike 1

1. **Genkit Go `v1.15.0` DynamicPlugin unlocks zero-code support for new Gemini models:**
   - Both `googlegenai.GoogleAI{}` (`googleai/<model>`) and `googlegenai.VertexAI{}` (`vertexai/<model>`) implement `api.DynamicPlugin`, resolving `googleai/gemini-4-neon`, `googleai/gemini-helium`, `vertexai/gemini-4-neon`, and `vertexai/gemini-helium` on demand without patching internal model registries.
2. **Lazy plugin registration is mandatory for 100% offline local operation:**
   - Initial test execution revealed that eagerly registering `&googlegenai.VertexAI{}` whenever ambient `GOOGLE_CLOUD_PROJECT` is present causes `VertexAI.Init()` to attempt ADC credential file access (`~/.config/gcloud/application_default_credentials.json`) even when every configured role uses local `medgemma/...`.
   - **Fix verified in [`models.go`](../../../examples/genkit-go-specializer/models.go):** Register `googleai` or `vertexai` plugins *only* when at least one configured role (`Orchestrator`, `Worker`, or `Target`) explicitly uses that provider. Pure local runs now initialize in **`1–11 ms`** with zero network or ADC access.
3. **Zero-LLM deterministic veto bridge over `scripts/audit_receipts.py --json` is fast and crisp:**
   - Total end-to-end 5-stage dry-run latency across all 3 subprocess auditors (`data-hygiene` `268 ms`, `sft-gate` `243 ms`, `receipts` `384 ms` across `6` rows / `42` cells) was **`895 ms`**, while preserving exact non-zero exit-code handling so every `VETO` / `HARD_VETO` halts the Go state machine cleanly and writes a durable JSONL ledger trail.
   - Real receipt auditing immediately caught a test omission when only 1 of 2 receipts cited in `stress_v1_2/eval_abstention.md` was passed — confirming the decoupled Stage 5 auditor catches ungrounded citations before any candidate can be approved.

---

## 3. Verification Commands & Telemetry

```bash
# Offline Go race-detector suite (7/7 PASS in 4.70s)
cd examples/genkit-go-specializer && go test -v -race ./...

# End-to-end CLI control-plane pass (saved to spike1_control_plane_receipt.json)
SPECIALIZER_ORCHESTRATOR=medgemma/medgemma-2-26B-A4B-it-Q4_K_M.gguf \
SPECIALIZER_WORKER=medgemma/medgemma-2-e4b-it \
SPECIALIZER_LEDGER_DIR=.run/specializer \
go run . -run -dry-run -run-id spike1_cli_verify \
  -dataset-name stress_v1_2_audited \
  -dataset benchmarks/cases/lora_train_disjoint_v1.json \
  -target-rung rung_1_3_prompt \
  -baseline-receipt benchmarks/results/lora_spike/stress/eval_abstention_E4B-mlx-8bit-base-nothink_20261219T202341Z.json \
  -candidate-receipt benchmarks/results/stress_v1_2/eval_abstention_E4B-mlx-8bit-v1.2-nothink_20261219T232814Z.json \
  -candidate-report benchmarks/results/stress_v1_2/eval_abstention.md
```

**Next Unblocked Spikes:**
- **`medgemma-ran.2` (Spike 2):** Live 3-iteration Rung 1–3 orchestrator/worker shootout (`gemini-4-neon` + `gemini-helium` vs. local 26B) targeting MedGemma 2 E4B on `MPQ-1` patient-grouped `ncbi/TrialGPT-Criterion-Annotations`.
- **`medgemma-ran.3` (Spike 3):** Async local `mlx_lm.lora` + `mlx_lm.fuse` subprocess worker & Apple Silicon Single-Model-Owner RAM mutex.
