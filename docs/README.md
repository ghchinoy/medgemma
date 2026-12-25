# MedGemma 2 Documentation Hub

Welcome to the **MedGemma 2** documentation hub, organized with the [Diátaxis](https://diataxis.fr/) framework into four distinct modes: **Tutorials** (learning by doing), **How-To Guides** (task-oriented recipes), **Explanation** (architecture and conceptual clarity), and **Reference** (schemas, CLIs, flags, skills, and audited receipts).

> **Clinical Scope & Safety Framing:** Every guide, workflow, and benchmark in this repository is strictly scoped to **clinical AI workflows** (`SOC-2018 29-1000` Healthcare Diagnosing or Treating Practitioners; preclinical modeling lives in the sibling `cellgemma` repo, `SOC-2018 19-1000`). Outputs follow **HAI-DEF non-diagnostic framing** with explicit clinician-in-the-loop (`HITLGate`) verification and **zero real PHI** (synthetic or publicly licensed de-identified data only).

## Table of Contents

- [Audience Entry Paths](#audience-entry-paths)
- [Tutorials](#tutorials)
- [How-To Guides](#how-to-guides)
- [Explanation](#explanation)
- [Reference Index](#reference-index)
  - [Schemas, Conformance Vectors & Built-In Checklists](#schemas-conformance-vectors--built-in-checklists)
  - [CLI Scripts & Benchmark Harnesses](#cli-scripts--benchmark-harnesses)
  - [Makefile Targets & Default Ports](#makefile-targets--default-ports)
  - [Specializer Flags & Environment Variables](#specializer-flags--environment-variables)
  - [Portable Agent Skills](#portable-agent-skills)
  - [Audited Benchmark Receipts](#audited-benchmark-receipts)

---

## Audience Entry Paths

| Role | Recommended Reading Order |
| :--- | :--- |
| **Clinician-Technologist / CMIO** | 1. [Your First Local MedGemma 2 Clinical Checklist in 15 Minutes](tutorials/first_local_workflow.md) → 2. [Clinician-Technologist Playbook](clinician_technologist_skills_guide.md) → 3. [How to Turn a Clinical Policy or LCD into a Checklist Pack](how-to/author_custom_checklist_pack.md) → 4. [Clinician Scenario Viability Triage Guide](CLINICIAN_SCENARIOS.md) |
| **Local Apple Silicon Developer** | 1. [Onboarding Guide](onboarding.md) ([PDF](onboarding.pdf)) → 2. [How to Choose an Apple Silicon Runtime, Quantization Tier & Thinking Budget](how-to/choose_runtime_and_quantization.md) → 3. [How to Embed and Distribute Local `llama-server` in a Native Desktop App](how-to/embed_local_llama_server_desktop.md) → 4. [Your First Local MedGemma 2 Clinical Checklist in 15 Minutes](tutorials/first_local_workflow.md) → 5. [Community Hardware Benchmarks](COMMUNITY_BENCHMARKS.md) |
| **ML / Specializer Engineer** | 1. [Why Split Neuro-Symbolic Extract-Verify Beats End-to-End Prompting](explanations/why_split_extract_verify.md) → 2. [The 6-Rung Adaptation Ladder, `MPQ-1` Leakage & Zero-LLM Auditing](explanations/adaptation_ladder_and_honest_auditing.md) → 3. [Your First Genkit Go Specializer Run](tutorials/first_specializer_run.md) → 4. [How to Run Early-Stopped, Class-Weighted MLX LoRA Tuning Safely](how-to/run_safe_mlx_lora_tuning.md) → 5. [Genkit Go Specializer Deep Dive](genkit_go_specializer.md) |
| **Governance / IRB Reviewer** | 1. [HAI-DEF Non-Diagnostic Boundaries, `SOC-2018 29-1000` Scope & Local-to-Institutional Trust](explanations/hai_def_and_clinical_safety_boundaries.md) → 2. [Local-to-Institutional Clinical AI Governance Checklist](governance_checklist.md) → 3. [Clinical AI Verification Patterns](clinical_patterns.md) → 4. [Audited Benchmark Receipts](#audited-benchmark-receipts) |

---

## Tutorials

*Learning-oriented, end-to-end walkthroughs designed to take you from zero to a working local result.*

| Guide | What You Will Build or Run | Audience |
| :--- | :--- | :--- |
| [**Your First Local MedGemma 2 Clinical Checklist in 15 Minutes**](tutorials/first_local_workflow.md) | Probe Apple Silicon RAM, start `E4B` locally, run a Split Extract-Verify checklist, and open the offline clinician sign-off HTML report. | Clinicians, Developers |
| [**Your First Genkit Go Specializer Run: Dry-Run to Blind Paired Audit**](tutorials/first_specializer_run.md) | Run the 5-stage deterministic `-dry-run` control plane, launch a closed-loop Rung 1–3 `-shootout`, and inspect ledger traces and paired bootstrap verdicts. | ML & Go Engineers |
| [**MedGemma 2 Clinician & Developer Onboarding Guide**](onboarding.md) *(printable [PDF](onboarding.pdf) / [Typst](onboarding.typ))* | End-to-end overview of local Apple Silicon setup, sample workflows, Vertex AI vs. local tradeoffs, and quickstart commands. | All New Users |

---

## How-To Guides

*Task-oriented recipes that solve a specific clinical, engineering, or operational goal.*

| Guide | Goal |
| :--- | :--- |
| [**How to Turn a Clinical Policy or LCD into a Versioned Extract-Verify JSON Checklist Pack**](how-to/author_custom_checklist_pack.md) | Author, validate against JSON Schema, and test a versioned declarative clinical checklist pack with verbatim source spans and `absent_means` / `max_age_days` rules. |
| [**How to Choose an Apple Silicon Runtime, Quantization Tier & Thinking Budget**](how-to/choose_runtime_and_quantization.md) | Pick between `litert-lm`, `llama-server`, `mlx-lm`, and `turbo-fieldfare`, select `Q4_K_M`/`Q6_K`/`Q8_0`/`BF16`, and bound `<\|channel>thought` reasoning tokens cleanly. |
| [**How to Embed and Distribute Local `llama-server` in a Native Desktop App**](how-to/embed_local_llama_server_desktop.md) | Bundle `llama-server` safely inside a native macOS app with loopback `LLAMA_API_KEY`, proxy bypass, async Keychain, Range + SHA-256 weight resume, PID teardown, and Developer ID notarization. |
| [**How to Embed and Distribute Local `mlx-guided-server` in a Native macOS Desktop App**](how-to/embed_local_mlx_guided_server_desktop.md) | Build (`xcodebuild` + `MetalToolchain`), bundle (`mlx-swift_Cmlx.bundle`), and inside-out Developer ID sign our XGrammar-constrained MLX loopback helper (`1.77×` faster 26B structured JSON, `0%` parse errors). |
| [**How to Run Early-Stopped, Class-Weighted MLX LoRA Tuning Safely on Apple Silicon**](how-to/run_safe_mlx_lora_tuning.md) | Clear `sft-gate`, acquire `AppleSiliconMutex`, run early-stopped `class_weighted` MLX LoRA with `mlx_lm.fuse`, and verify gains against a locked blind baseline. |
| [**Clinician-Technologist Playbook: Operating the MedGemma 2 Agent Skills**](clinician_technologist_skills_guide.md) | Run the 5 portable Agent Skills end-to-end, from `medgemma-setup` and `medgemma-clinical-builder` interviews to `medgemma-eval-calibrator` and `medgemma-specializer`. |
| [**Clinician Scenario Viability Triage Guide**](CLINICIAN_SCENARIOS.md) | Submit a zero-PHI clinical workflow idea for Adaptation Ladder triage and feasibility scoping. |
| [**Community Hardware Benchmarks & Contribution Guide**](COMMUNITY_BENCHMARKS.md) | Run frozen M1–M5 benchmark suites under single-model-owner isolation and contribute reproducible telemetry receipts. |
| [**Local-to-Institutional Clinical AI Governance Checklist**](governance_checklist.md) | Work through privacy, IRB, HAI-DEF terms, HITL sign-off, and Vertex AI BAA readiness gates before moving beyond local research prototypes. |

---

## Explanation

*Understanding-oriented guides covering architecture, safety boundaries, statistical rigor, and empirical design choices.*

| Guide | Core Concept |
| :--- | :--- |
| [**Why Split Neuro-Symbolic Extract-Verify Beats End-to-End Clinical Prompting**](explanations/why_split_extract_verify.md) | Why decoupling LLM span extraction from deterministic policy verification eliminates silent False-READY misses and enables offline clinician sign-off. |
| [**The 6-Rung Adaptation Ladder, `MPQ-1` Leakage & Zero-LLM Auditing**](explanations/adaptation_ladder_and_honest_auditing.md) | Why teams exhaust prompting, structured decoding, deterministic rules, and model step-ups before LoRA — and how `MPQ-1`, `sft-gate`, and paired CIs prevent reward hacking. |
| [**HAI-DEF Non-Diagnostic Boundaries, `SOC-2018 29-1000` Scope & Local-to-Institutional Trust**](explanations/hai_def_and_clinical_safety_boundaries.md) | Clinical scope boundaries, non-diagnostic terms, single-patient vs. enterprise trust tiers, and mandatory `HITLGate` controls. |
| [**Clinical AI Verification Patterns, Trust-Calibration Process & Adaptation Ladder**](clinical_patterns.md) | Full reference narrative on neuro-symbolic Extract-Verify, the 7-question Trust-Calibration Interview, and worked clinical patterns. |
| [**Genkit Go MedGemma 2 Specializer — Architecture, Techniques & Empirical Evidence**](genkit_go_specializer.md) | Deep technical design of `specializer/`, adapting *Model Specializer* (`arXiv:2612.25603v2`), Spikes 1–4, and Graduation Gates 1–2. |
| [**LiteRT-LM v0.21 Desktop Accelerators & Antigravity SDK Report**](litert_v021_agy_report.md) | Empirical comparison of LiteRT-LM v0.21 reasoning budgets, Apple Silicon Metal/CoreAI findings, and the zero-server Antigravity SDK agent. |

---

## Reference Index

*Exact file paths, schemas, scripts, `Makefile` targets, CLI flags, environment variables, Agent Skills, and audited benchmark receipts.*

### Schemas, Conformance Vectors & Built-In Checklists

| Artifact | Purpose |
| :--- | :--- |
| [`workflows/fixtures/checklist_pack.schema.json`](../workflows/fixtures/checklist_pack.schema.json) | Formal JSON Schema governing declarative Extract-Verify clinical checklist packs. |
| [`workflows/fixtures/extract_verify_v1_2_conformance.json`](../workflows/fixtures/extract_verify_v1_2_conformance.json) | Cross-language conformance vectors for Python and Go Extract-Verify v1.2 implementations. |
| [`workflows/fixtures/checklists/prior_auth_lumbar_mri.json`](../workflows/fixtures/checklists/prior_auth_lumbar_mri.json) | Sample pack: Lumbar MRI prior authorization readiness. |
| [`workflows/fixtures/checklists/preop_iv_contrast.json`](../workflows/fixtures/checklists/preop_iv_contrast.json) | Sample pack: Pre-operative IV contrast renal/allergy safety screen. |
| [`workflows/fixtures/checklists/referral_pulm_cxr_intake.json`](../workflows/fixtures/checklists/referral_pulm_cxr_intake.json) | Sample pack: Pulmonary CXR referral intake completeness. |
| [`workflows/fixtures/checklists/trial_prescreen_hfpef.json`](../workflows/fixtures/checklists/trial_prescreen_hfpef.json) | Sample pack: HFpEF clinical trial pre-screening criteria. |
| [`workflows/fixtures/guidelines.json`](../workflows/fixtures/guidelines.json) | Synthetic KDIGO / clinical guideline corpus for local RAG workflows. |
| [`workflows/fixtures/synthetic_fhir_bundle.json`](../workflows/fixtures/synthetic_fhir_bundle.json) | Synthetic FHIR R4 patient bundle (zero real PHI). |
| [`workflows/soc_mapping.md`](../workflows/soc_mapping.md) | `SOC-2018 29-1000` clinical workflow scope mapping. |

### CLI Scripts & Benchmark Harnesses

| Script / Module | Role |
| :--- | :--- |
| [`scripts/preflight.py`](../scripts/preflight.py) | Probe unified RAM, `memory_pressure -Q`, HF gated access, and installed runtimes (`--recommend --modality multimodal --need-tools`). |
| [`scripts/smoke_e4b.py`](../scripts/smoke_e4b.py) | First-light clinical text + tool-calling smoke test against the active local server. |
| [`scripts/run_workflows.py`](../scripts/run_workflows.py) | Run the 3 `SOC-2018 29-1000` HITL sample workflows (CURB-65, KDIGO RAG, FHIR). |
| [`scripts/audit_receipts.py`](../scripts/audit_receipts.py) | Zero-LLM deterministic auditor with 3 subcommands: `data-hygiene` (`MPQ-1` splits), `receipts` (report-vs-JSON grounding), and `sft-gate` (`N_train >= 200`, class skew, task family). |
| [`scripts/mlx_lora_worker.py`](../scripts/mlx_lora_worker.py) | Early-stopped, `class_weighted` Apple Silicon MLX LoRA worker with NaN / 0-token guards and `mlx_lm.fuse` support. |
| [`scripts/lora_calibration_spike.py`](../scripts/lora_calibration_spike.py) | SFT-gated LoRA calibration spike runner. |
| [`scripts/trialgpt_eval_runner.py`](../scripts/trialgpt_eval_runner.py) | Public Domain NIH `ncbi/TrialGPT-Criterion-Annotations` evaluation runner. |
| [`scripts/pubmedqa_eval_runner.py`](../scripts/pubmedqa_eval_runner.py) | MIT `qiaojin/PubMedQA` (`N_test=300`) replication runner. |
| [`scripts/spike4_trialgpt_lora.py`](../scripts/spike4_trialgpt_lora.py) | Hybrid Rung 3 + MLX LoRA TrialGPT experiment runner. |
| [`workflows/extract_verify.py`](../workflows/extract_verify.py) | Split Neuro-Symbolic Extract-Verify engine (`--checklist`, `--json-schema`, `--no-thinking`, `--html-report`). |
| [`workflows/hybrid_fhir_verify.py`](../workflows/hybrid_fhir_verify.py) | Hybrid deterministic FHIR R4 + LLM Extract-Verify runner. |
| [`workflows/report_html.py`](../workflows/report_html.py) | Offline self-contained HTML clinician sign-off report generator. |
| [`benchmarks/eval_stats.py`](../benchmarks/eval_stats.py) | Macro-F1, `UNPARSEABLE` sentinels, 2,000-draw paired bootstrap 95% CIs, Baseline Retention, and `MPQ-1` grouped split helpers. |
| [`benchmarks/eval_abstention.py`](../benchmarks/eval_abstention.py) | Incomplete-chart abstention and `--pair` bootstrap evaluation harness. |
| [`benchmarks/eval_quant_drift.py`](../benchmarks/eval_quant_drift.py) | Quantization clinical-fidelity drift auditor (`Q4_K_M` / `Q6_K` / `Q8_0` / `BF16` / MLX). |
| [`benchmarks/eval_public_bridge.py`](../benchmarks/eval_public_bridge.py) | Public benchmark bridge harness (TrialGPT / synthetic parity). |
| [`benchmarks/eval_clinical_parity.py`](../benchmarks/eval_clinical_parity.py) | Cross-runtime clinical parity evaluator (`E4B` vs. `26B`). |
| [`benchmarks/bench_e4b.py`](../benchmarks/bench_e4b.py) · [`feasibility_26b.py`](../benchmarks/feasibility_26b.py) · [`bench_long_context.py`](../benchmarks/bench_long_context.py) · [`bench_26b_vision.py`](../benchmarks/bench_26b_vision.py) · [`bench_reasoning_json.py`](../benchmarks/bench_reasoning_json.py) · [`bench_runtime_json_parity.py`](../benchmarks/bench_runtime_json_parity.py) | Frozen Apple Silicon hardware telemetry suites (throughput, vision, long-context TTFT, reasoning + JSON schema, and cross-runtime Extract-Verify v1.2 JSON parity). |
| [`examples/genkit-go/README.md`](../examples/genkit-go/README.md) · [`examples/agy-sdk-local/README.md`](../examples/agy-sdk-local/README.md) · [`tools/mlx-guided-server/README.md`](../tools/mlx-guided-server/README.md) | Example local clinical agent apps (Genkit Go, zero-server Antigravity SDK) and the standalone Apple Silicon XGrammar MLX helper (`mlx-guided-server`). |

### `Makefile` Targets & Default Ports

| Target | Action | Default Port / Notes |
| :--- | :--- | :--- |
| `make help` | List all available targets. | — |
| `make preflight` | Run `scripts/preflight.py --recommend --modality multimodal --need-tools`. | — |
| `make pull-e4b` / `make pull-26b` | Download E4B `.litertlm` or 26B-A4B `Q4_K_M` GGUF with `HF_HUB_DISABLE_XET=1`. | — |
| `make start-e4b` | Launch `litert-lm serve` with PID tracking in `.run/`. | `:9379` |
| `make start-26b` | Launch `llama-server` (`--jinja`, `Q4_K_M` GGUF) with PID tracking in `.run/`. | `:8091` |
| `make status` / `make stop` | Check health & `memory_pressure`, or stop only the repo-managed server PID. | — |
| `make smoke` / `make workflows` | Run smoke test or the 3 `SOC-2018 29-1000` HITL clinical workflows. | Active server |
| `make genkit-demo` / `make genkit-ui` | Run Genkit Go `clinicalTriageFlow` or launch Genkit Developer UI. | `:4000` (UI) |
| `make bench-e4b` / `make bench-26b` | Run frozen E4B or 26B MoE Apple Silicon benchmark suite. | Single-model-owner |
| `make test` / `make lint` | Run unit tests (`pytest`) and `ruff` linter. | — |

### Specializer Flags & Environment Variables

Full usage and examples live in [`specializer/README.md`](../specializer/README.md).

**Core `go run .` flags (`specializer/main.go`):**
- Mode: `-run`, `-dry-run`, `-shootout`, `-run-id`
- Dataset & Auditing: `-dataset-name`, `-dataset`, `-dataset-bench` (`trialgpt` \| `pubmedqa`), `-task-type`, `-loss-weighting` (`unweighted` \| `class_weighted` \| `span_weighted`), `-target-rung` (`rung_1_3_prompt` \| `rung_4_lora`)
- Receipts & Evaluation: `-baseline-receipt`, `-candidate-receipt`, `-paired-receipt`, `-candidate-report`, `-baseline-test-receipt`, `-run-blind-test`
- Shootout Target & Output: `-arm-name`, `-iterations`, `-max-val-rows`, `-target-base-url` (default `http://127.0.0.1:8092/v1`), `-target-model` (default `medgemma-2-E4B-it-Q8_0.gguf`), `-shootout-out-dir`

**Environment Variables:**

| Variable | Purpose |
| :--- | :--- |
| `SPECIALIZER_ORCHESTRATOR` | Control-plane orchestrator (e.g. `vertexai/gemini-4-neon` or local `medgemma/medgemma-2-26B-A4B-it-Q4_K_M.gguf`). |
| `SPECIALIZER_WORKER` | Worker model (e.g. `vertexai/gemini-helium` or local `medgemma/medgemma-2-e4b-it`). |
| `SPECIALIZER_TARGET` | Local target model under optimization (`medgemma/medgemma-2-e4b-it`). |
| `MEDGEMMA_BASE_URL` / `MEDGEMMA_MODEL` | Override local OpenAI-compatible server endpoint (`:9379`, `:8091`, `:8092`, `:4891`) and model ID. |
| `GOOGLE_CLOUD_PROJECT` / `GOOGLE_CLOUD_LOCATION` | Optional Vertex AI ADC credentials (`global` required for `gemini-4-neon` / `gemini-helium`). |
| `HF_HUB_DISABLE_XET` | Set to `1` on macOS for >5 GB Hugging Face weight downloads. |
| `NO_PROXY` | Set to `127.0.0.1,localhost` when `HTTP_PROXY` is active in shell. |

### Portable Agent Skills

| Skill | Purpose | References |
| :--- | :--- | :--- |
| [`medgemma-setup`](../skills/medgemma-setup/SKILL.md) | Hardware-aware local serving setup (`litert-lm`, `llama-server`, `mlx-lm`, `turbo-fieldfare`, `LocalMgr`). | [`runtime_recipes.md`](../skills/medgemma-setup/references/runtime_recipes.md) |
| [`medgemma-benchmark`](../skills/medgemma-benchmark/SKILL.md) | Single-model-owner M1–M5 telemetry capture and `memory_pressure` logging. | — |
| [`medgemma-clinical-builder`](../skills/medgemma-clinical-builder/SKILL.md) | 7-question Trust-Calibration Interview and declarative checklist authoring. | [`trust_interview_template.md`](../skills/medgemma-clinical-builder/references/trust_interview_template.md) |
| [`medgemma-eval-calibrator`](../skills/medgemma-eval-calibrator/SKILL.md) | Incomplete-chart abstention benchmarking, paired CIs, and Adaptation Ladder triage. | [`calibration_rubric.md`](../skills/medgemma-eval-calibrator/references/calibration_rubric.md) |
| [`medgemma-specializer`](../skills/medgemma-specializer/SKILL.md) | Orchestrating the graduated Genkit Go Specializer (`specializer/`). | — |

### Audited Benchmark Receipts

| Receipt Report | Key Evidence |
| :--- | :--- |
| [`benchmarks/results/feasibility_26b.md`](../benchmarks/results/feasibility_26b.md) | 26B-A4B MoE Apple M5 feasibility (`mlx-lm`, `llama-server`, `turbo-fieldfare`). |
| [`benchmarks/results/bench_e4b.md`](../benchmarks/results/bench_e4b.md) | E4B Apple M5 throughput and 4-modality imaging baselines. |
| [`benchmarks/results/bench_26b_vision.md`](../benchmarks/results/bench_26b_vision.md) | 26B + `mmproj` vs. E4B multimodal imaging telemetry. |
| [`benchmarks/results/bench_long_context.md`](../benchmarks/results/bench_long_context.md) | `100 → 2K → 4K` EHR long-context TTFT scaling. |
| [`benchmarks/results/bench_reasoning_json.md`](../benchmarks/results/bench_reasoning_json.md) | `json_schema` + thinking-off structured decoding ablation. |
| [`benchmarks/results/eval_clinical_parity.md`](../benchmarks/results/eval_clinical_parity.md) | Cross-runtime clinical parity (`E4B` vs. `26B`). |
| [`benchmarks/results/eval_abstention_v1_1_rescored.md`](../benchmarks/results/eval_abstention_v1_1_rescored.md) | Rescored incomplete-chart abstention stress matrix. |
| [`benchmarks/results/quant_drift/quant_drift_matrix.md`](../benchmarks/results/quant_drift/quant_drift_matrix.md) | 8-arm quantization clinical-fidelity drift matrix (`ZERO_DRIFT` under v1.2). |
| [`benchmarks/results/runtime_json_parity/runtime_json_parity.md`](../benchmarks/results/runtime_json_parity/runtime_json_parity.md) | 7-arm cross-runtime Extract-Verify v1.2 JSON parity (`mlx-guided-server` XGrammar vs. `llama-server` GBNF vs. `mlx-lm` vs. `litert-lm`) & `-np 1` KV savings. |
| [`benchmarks/results/specializer/spike_mlx_guided_trialgpt.md`](../benchmarks/results/specializer/spike_mlx_guided_trialgpt.md) | Blind `N_test=92` TrialGPT XGrammar MLX proof (`21.7% → 0.0%` `UNPARSEABLE`, zero-training E4B `All-Aspect PASS`, `0.6752` Macro-F1 on 26B). |
| [`benchmarks/results/public_bridge/eval_trialgpt_bridge.md`](../benchmarks/results/public_bridge/eval_trialgpt_bridge.md) | Public Domain NIH `ncbi/TrialGPT` bridge receipt. |
| [`benchmarks/results/specializer/gate1_trialgpt_all_aspect.md`](../benchmarks/results/specializer/gate1_trialgpt_all_aspect.md) | Specializer Gate 1 (`ncbi/TrialGPT` `N_test=92` All-Aspect PASS). |
| [`benchmarks/results/specializer/gate2_pubmedqa_replication.md`](../benchmarks/results/specializer/gate2_pubmedqa_replication.md) | Specializer Gate 2 (MIT `qiaojin/PubMedQA` `N_test=300` clean replication). |
| [`benchmarks/results/adaptation_ladder.md`](../benchmarks/results/adaptation_ladder.md) | Summary of Adaptation Ladder rung progression across receipts. |
