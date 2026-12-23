---
name: medgemma-specializer
description: Orchestrates the graduated Genkit Go MedGemma 2 Specializer (specializer/) to run zero-PHI clinician scenario viability triage, strict 3-way MPQ-1 entity/PMID-grouped splitting, closed-loop Rung 1-3 prompt/boundary optimization (via vertexai/gemini-4-neon + vertexai/gemini-helium or 100% local MedGemma 2 26B), Apple Silicon single-model-owner class_weighted MLX LoRA training + mlx_lm.fuse (when sft-gate returns ELIGIBLE), and zero-LLM deterministic receipt auditing. Use when optimizing MedGemma 2 E4B/26B on a clinical workflow or public benchmark, deciding between Rung 2-3 prompting vs. Rung 4 LoRA vs. 26B escalation, or triaging a Clinician Scenario Viability Request.
license: Apache-2.0
compatibility: Requires Go >= 1.24 (module specializer/), Python >= 3.11, uv, and a local OpenAI-compatible MedGemma 2 server (llama-server or mlx_lm.server) on Apple Silicon. Optional Vertex AI ADC (GOOGLE_CLOUD_PROJECT, GOOGLE_CLOUD_LOCATION=global) for vertexai/gemini-4-neon + vertexai/gemini-helium orchestration. Offline unit tests and deterministic auditors run without GPU or network.
---

# MedGemma 2 Genkit Go Specializer Skill

Use this skill to **systematically specialize and audit MedGemma 2 (`E4B` / `26B-A4B`)** for HAI-DEF non-diagnostic clinical workflows (`SOC-2018 29-1000`, zero real PHI, mandatory Clinician-in-the-Loop `HITLGate`), grounded in *Model Specializer* (Gao et al., 2026, [`arXiv:2612.25603v2`](https://arxiv.org/abs/2612.25603)) and our graduated Go control plane under [`specializer/`](../../specializer/).

---

## 1. Non-Negotiable Specializer Guardrails

1. **Zero Real PHI & Raw Dataset Hygiene:** Operate strictly on 100% synthetic clinical vignettes or publicly licensed de-identified benchmarks. Keep raw third-party dataset caches and scratch model/adapter weights inside gitignored `.run/` — commit only SHA-256 split manifests and sanitized JSON/CSV/Markdown receipts under `benchmarks/results/`.
2. **Strict 3-Way `MPQ-1` Entity/PMID-Grouped Splitting:** Never trust upstream train/test flags (e.g., `ncbi/TrialGPT` had `44/44` overlapping test patients). Partition strictly by `patient_id` / `pubid` / `pack_id` into disjoint `train`, `val` (only split visible to the optimizer), and hermetically sealed `test`, verified by `scripts/audit_receipts.py data-hygiene`.
3. **Adaptation Ladder Discipline (`sft-gate` Before LoRA):** Exhaust Rungs 1–3 (`response_format=json_schema`, `--reasoning off --reasoning-budget 0` or `--thinking-budget 512`, deterministic rule predicates, closed-loop boundary-rule optimization on `val`) **before** attempting Rung 4 LoRA. Never fine-tune on multi-step clinical math (`HARD_VETO`) or `N_train < 200` (`NO_GO_PREFER_PROMPTING`).
4. **Non-Compensatory All-Aspect Pass & Baseline Retention:** Always evaluate **Macro-F1**, explicit **`UNPARSEABLE`** sentinels (never drop malformed outputs), clinical safety rates (`False-READY`, `False-Eligible`, `False-Yes`), and **2,000-draw paired bootstrap 95% CIs (`seed=42`)**. Never trade away `All-Aspect Pass` or `UNPARSEABLE == 0%` for raw accuracy (`ShouldRetainCandidate()`), and never rationalize $\Delta \le 0$ (`NO-GO / BASELINE RETAINED`).
5. **Single-Model-Owner Apple Silicon Rule:** Never run local eval servers and `mlx_lm.lora` concurrently on the same Mac. Enforce `AppleSiliconMutex` (`specializer/mutex.go`), check `memory_pressure -Q`, guard against `--mask-prompt` truncation (`max_seq_length >= 1536`, `nan_or_zero_tokens_detected`), fuse winning adapters (`mlx_lm.fuse`), and delete temporary fused weights post-eval.
6. **Zero Reference-Free LLM-as-a-Judge:** Every hard veto and receipt verification is executed deterministically by [`scripts/audit_receipts.py`](../../scripts/audit_receipts.py).

---

## 2. Step-by-Step Specialization Procedure

### Step 1 — Intake & Offline Control-Plane Verification
When triaging a new clinician workflow (from [`.github/ISSUE_TEMPLATE/clinical-scenario.yml`](../../.github/ISSUE_TEMPLATE/clinical-scenario.yml) or [`docs/CLINICIAN_SCENARIOS.md`](../../docs/CLINICIAN_SCENARIOS.md)), verify the Go control plane and deterministic auditors first:

```bash
cd specializer
go test -v -race ./...
```

Run a 5-stage deterministic dry-run (`MPQ-1` → `sft-gate` → Baseline → Candidate → Receipt Audit) before spending inference tokens:

```bash
go run . -run -dry-run \
  -dataset-name my_clinical_scenario \
  -target-rung rung_1_3_prompt \
  -baseline-receipt <BASELINE_JSON> \
  -candidate-receipt <CANDIDATE_JSON> \
  -candidate-report <REPORT_MD>
```

### Step 2 — Run Rung 1–3 Closed-Loop Optimization (`rung13ShootoutFlow`)
Launch **one** local target `llama-server` (`--jinja --reasoning off --reasoning-budget 0` for deterministic JSON) on `:8092`, verify clean host RAM (`memory_pressure -Q`), and run the Genkit Go shootout over disjoint `val` followed by a single blind held-out `test` pass:

- **Vertex AI Orchestration (`vertexai/gemini-4-neon` + `vertexai/gemini-helium`, strongest clinical-safety reasoning):**
  ```bash
  cd specializer
  GOOGLE_CLOUD_PROJECT=<your-gcp-project> GOOGLE_CLOUD_LOCATION=global \
  SPECIALIZER_ORCHESTRATOR=vertexai/gemini-4-neon \
  SPECIALIZER_WORKER=vertexai/gemini-helium \
  NO_PROXY=127.0.0.1,localhost \
  go run . -shootout -dataset-bench trialgpt \
    -arm-name vertexai_neon_helium \
    -iterations 3 -max-val-rows 48 \
    -target-base-url http://127.0.0.1:8092/v1 \
    -target-model medgemma-2-E4B-it-Q8_0.gguf \
    -baseline-test-receipt <LOCKED_BASELINE_TEST_JSON> \
    -run-blind-test \
    -shootout-out-dir ../.run/specializer_run
  ```
  *(Pass `-dataset-bench pubmedqa` for MIT `qiaojin/PubMedQA` `N_test=300`, or point `SPECIALIZER_ORCHESTRATOR` / `SPECIALIZER_WORKER` to local `medgemma/...` for 100% offline operation.)*
- **Visual Trace Debugging:** Run `npx genkit-cli start -- go run .` inside `specializer/` to inspect every tool call, worker diagnosis, zero-leakage veto, and JSONL ledger stage in the Genkit Developer UI.

### Step 3 — Conditional Rung 4 Escalation (`class_weighted` Early-Stopped MLX LoRA + `mlx_lm.fuse`)
Escalate to Rung 4 **only** when Rungs 1–3 plateau AND `scripts/audit_receipts.py sft-gate` returns `ELIGIBLE` (`N_train >= 200`, `MPQ-1 PASS`, non-math task):

1. **Stop the target eval server first** (`Single-Model-Owner` rule; verify `memory_pressure -Q`).
2. **Train early-stopped `50–80` iterations** (Gate 1 & Spike 4 proved `50` iters preserved `All-Aspect PASS` while `100–200` iters overfit rare safety classes) via [`scripts/mlx_lora_worker.py`](../../scripts/mlx_lora_worker.py):
   ```bash
   HF_HUB_DISABLE_XET=1 uv run python scripts/mlx_lora_worker.py train \
     --job-id my_r4_lora50 --job-dir .run/my_r4_lora50 \
     --model nativ-community/medgemma-2-E4B-it-8bit \
     --data-dir .run/my_r4_data --iters 50 --num-layers 8 --lr 2e-5 \
     --max-seq-length 1536 --save-every 25 --loss-weighting class_weighted --label-key label
   ```
3. **Fuse real adapters** (`mlx_lm.fuse`) and evaluate blind `test` (testing both standalone Rung 4 and **Hybrid Rung 3 boundary rules + Rung 4 fused LoRA**):
   ```bash
   uv run python scripts/mlx_lora_worker.py fuse \
     --job-id my_r4_lora50 --job-dir .run/my_r4_lora50 \
     --model nativ-community/medgemma-2-E4B-it-8bit \
     --adapter-dir .run/my_r4_lora50/adapters --save-path .run/my_r4_fused
   ```
4. **Always delete `.run/my_r4_fused` post-eval** and confirm zero orphan processes.

### Step 4 — Publish Audited Viability Verdict (`HITLGate`)
Run 2,000-draw paired bootstrap (`seed=42`) and `scripts/audit_receipts.py receipts` against the Markdown report, then issue one of three honest clinical verdicts in [`docs/CLINICIAN_SCENARIOS.md`](../../docs/CLINICIAN_SCENARIOS.md):

| Verdict | Criteria | Empirical Repo Precedent |
| :--- | :--- | :--- |
| **`VIABLE AT RUNG 2–3`** | Zero-training declarative rules / boundary prompts hit `All-Aspect PASS` with significant paired lift | Synthetic Checklists (`6/6`, `0%` False-READY) & TrialGPT `G1-A` (`0.5257` Macro-F1, `+0.1487` sig.) |
| **`VIABLE WITH HYBRID R3+R4` / `RUNG 4 LORA`** | `sft-gate=ELIGIBLE`, early-stopped fused LoRA (`50–80` iters) clears `All-Aspect PASS` with latency/safety/accuracy lift | TrialGPT `G1-B` Hybrid LoRA-50 (`62.0%` acc `+17.4pp` sig., `13.5%` False-Elig, `0%` UNP, `2×–5.3×` faster) |
| **`NO-GO / ESCALATE`** | E4B Rungs 1–4 plateau below `All-Aspect Pass` or fail refusal safety even in `BF16` | PubMedQA `N_test=300` (`59.7% → 60.7%` n.s., `0.21` `maybe` F1) & E4B Refusal (`0/1` in `BF16`) → escalate to thinking-on or **26B MoE** / **Vertex AI `bfloat16`** |

---

## 3. References
- Architecture & Empirical Spikes 1–4 + Gates 1–2: [`docs/genkit_go_specializer.md`](../../docs/genkit_go_specializer.md)
- Clinician Scenario Intake & Viability Ledger: [`docs/CLINICIAN_SCENARIOS.md`](../../docs/CLINICIAN_SCENARIOS.md)
- Gate 1 Receipt (`ncbi/TrialGPT`, `All-Aspect PASS`): [`gate1_trialgpt_all_aspect.md`](../../benchmarks/results/specializer/gate1_trialgpt_all_aspect.md)
- Gate 2 Receipt (`qiaojin/PubMedQA`, `N_test=300`): [`gate2_pubmedqa_replication.md`](../../benchmarks/results/specializer/gate2_pubmedqa_replication.md)
