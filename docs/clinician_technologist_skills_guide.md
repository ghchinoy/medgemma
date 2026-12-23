# Clinician-Technologist Playbook: Operating the MedGemma 2 Agent Skills

> **Companion to [`docs/clinical_patterns.md`](clinical_patterns.md)** · **Scope:** HAI-DEF Non-Diagnostic Clinical Support (`SOC-2018 29-1000`, mandatory Clinician-in-the-Loop `HITLGate`, zero real PHI). Preclinical cellular modeling belongs in `cellgemma` (`SOC-2018 19-1000`).

This repository ships **five portable Agent Skills** under [`skills/`](../skills/). Rather than expecting a clinician, clinical informaticist, or health-tech builder to memorize server flags, statistical formulas, or HAI-DEF safety rules, each skill turns an AI coding assistant (Google Antigravity / `agy`, or any Agent-Skills-compatible assistant) into a **guardrailed clinical engineering co-pilot** backed by zero-LLM deterministic validators.

---

## 1. Who This Playbook Is For

| Audience | What They Care About Most | Where to Start |
| :--- | :--- | :--- |
| **Clinician-Technologists & CMIOs** *(physicians, NPs, PAs, pharmacists, RNs prototyping workflows)* | Patient safety, zero `False-READY` approvals, `<15s` auditability (`--html-report`), keeping PHI off third-party clouds during discovery | Start with [`medgemma-setup`](../skills/medgemma-setup/SKILL.md) → [`medgemma-clinical-builder`](../skills/medgemma-clinical-builder/SKILL.md) |
| **Clinical Informaticists & Quality/Trial Coordinators** | Turning Medicare LCDs, pre-op policies, SEP-1 bundles, or trial criteria into versioned JSON checklists with zero custom Python | Start with [`medgemma-clinical-builder`](../skills/medgemma-clinical-builder/SKILL.md) → [`medgemma-eval-calibrator`](../skills/medgemma-eval-calibrator/SKILL.md) |
| **Health-Tech & Applied ML Engineers** | Local Apple Silicon serving (`llama-server`, `litert-lm`, `mlx-lm`, `turbo-fieldfare`), paired bootstrap CIs, `MPQ-1` split hygiene, knowing *when not to fine-tune* | Start with [`medgemma-setup`](../skills/medgemma-setup/SKILL.md) → [`medgemma-benchmark`](../skills/medgemma-benchmark/SKILL.md) → [`medgemma-eval-calibrator`](../skills/medgemma-eval-calibrator/SKILL.md) |

---

## 2. The Five-Skill Lifecycle (End-to-End Flow)

Every clinical workflow moves through four core gates plus an optional fifth automated specialization gate. Each skill hands concrete, auditable artifacts to the next:

```text
┌────────────────────────────────────────────────────────────────────────────┐
│ 1. medgemma-setup   (skills/medgemma-setup/SKILL.md)                       │
│    Probes Mac RAM & HF HAI-DEF access -> picks runtime (litert-lm,         │
│    llama-server, mlx-lm, turbo-fieldfare) -> verifies smoke + HITL tools   │
└───────────────────────────────────┬────────────────────────────────────────┘
                                    │ Verified local OpenAI endpoint (:8091 / :9379 / :4891)
                                    ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ 2. medgemma-benchmark   (skills/medgemma-benchmark/SKILL.md)  [Optional]   │
│    Clean-host hardware telemetry (tok/s, kernel peak_footprint_gb, 4/4     │
│    imaging) -> sanitized receipts under benchmarks/results/<chip>-<ram>gb/ │
└───────────────────────────────────┬────────────────────────────────────────┘
                                    │ Known latency & RAM envelope for E4B vs. 26B MoE
                                    ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ 3. medgemma-clinical-builder   (skills/medgemma-clinical-builder/SKILL.md) │
│    Runs 7-Question Trust-Calibration Interview + MPQ-1 grouping key +      │
│    Adversarial Persona Checklist -> scaffolds JSON rule pack & synthetic   │
│    ablation suite -> renders <15s offline HTML clinician audit report      │
└───────────────────────────────────┬────────────────────────────────────────┘
                                    │ Declarative JSON pack + zero-PHI 5-variant eval suite
                                    ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ 4. medgemma-eval-calibrator   (skills/medgemma-eval-calibrator/SKILL.md)   │
│    Runs incomplete-chart ablation -> Macro-F1 + UNPARSEABLE + 2,000-draw   │
│    paired bootstrap 95% CIs + Non-Compensatory All-Aspect Pass -> runs     │
│    zero-LLM auditors (data-hygiene, receipts, sft-gate) -> Go / No-Go memo │
└───────────────────────────────────┬────────────────────────────────────────┘
                                    │ Audited baseline receipt & sft-gate eligibility
                                    ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ 5. medgemma-specializer   (skills/medgemma-specializer/SKILL.md) [Optional]│
│    Graduated Genkit Go control plane (specializer/) -> closed-loop Rung    │
│    1-3 boundary optimization (vertexai/gemini-4-neon + gemini-helium or    │
│    local 26B) & early-stopped class_weighted MLX LoRA -> audited verdict   │
└────────────────────────────────────────────────────────────────────────────┘
```

See [`docs/clinical_patterns.md`](clinical_patterns.md) for the underlying **Split Neuro-Symbolic (`Extract-Cite-Abstain → Span Gate → Declarative Rules`)** architecture, the **7 HAI-DEF safe SOC-2018 `29-1000` workflow families**, and the **6-Rung Adaptation Ladder**.

---

## 3. Quick Decision Matrix: Which Skill Do I Invoke?

| Your Goal or Symptom | Skill to Load | Deterministic Command Behind It | Key Artifact / Gate |
| :--- | :--- | :--- | :--- |
| *"I just cloned the repo on my Mac — which MedGemma 2 model fits my RAM?"* | [`medgemma-setup`](../skills/medgemma-setup/SKILL.md) | `uv run python scripts/preflight.py --recommend --modality multimodal --need-tools` | `GO`/`WARN`/`NO-GO` runtime pick + `make smoke` |
| *"How fast is E4B or 26B on my M3/M4/M5 Mac, and how do I submit telemetry?"* | [`medgemma-benchmark`](../skills/medgemma-benchmark/SKILL.md) | `HF_HUB_DISABLE_XET=1 uv run python benchmarks/bench_e4b.py --output-dir benchmarks/results/<chip>-<ram>gb` | Sanitized JSON/CSV/MD receipts + `COMMUNITY_BENCHMARKS.md` row |
| *"I want to build a Prior Auth / Pre-Op / Trial / Discharge / Referral / CDI checker."* | [`medgemma-clinical-builder`](../skills/medgemma-clinical-builder/SKILL.md) | `uv run python workflows/extract_verify.py --checklist <pack.json> --json-schema --no-thinking --html-report .run/audit.html` | Declarative JSON pack + 5-variant zero-PHI suite + `<15s` HTML clinician report |
| *"My model guessed on an incomplete chart or timed out in `<\|channel>thought`."* | [`medgemma-eval-calibrator`](../skills/medgemma-eval-calibrator/SKILL.md) | `uv run python benchmarks/eval_abstention.py --pair <BASE.json> <CAND.json> --paired-mode split_span_gated` | 2,000-draw paired bootstrap 95% CIs + Non-Compensatory All-Aspect Pass |
| *"Should we fine-tune LoRA on our clinic's charts, or refine rules/prompts first?"* | [`medgemma-eval-calibrator`](../skills/medgemma-eval-calibrator/SKILL.md) | `uv run python scripts/audit_receipts.py sft-gate --dataset <DATASET.json>` | Hard veto on `MPQ-1` leakage / math; soft gate on `N_train < 200` or `>= 80%` skew |
| *"Verify that every number in our Markdown report matches our JSON receipts."* | [`medgemma-eval-calibrator`](../skills/medgemma-eval-calibrator/SKILL.md) | `uv run python scripts/audit_receipts.py receipts --report <R.md> --receipts <A.json> <B.json>` | Hard veto on ungrounded figures or post-hoc rationalization when $\Delta \le 0$ |
| *"Does 4-bit quantization (`Q4_K_M` / `MLX-4bit`) introduce clinical drift vs. `BF16` / `Q6_K`?"* | [`medgemma-eval-calibrator`](../skills/medgemma-eval-calibrator/SKILL.md) | `NO_PROXY=127.0.0.1,localhost uv run python benchmarks/eval_quant_drift.py` | 8-arm drift matrix (`ZERO_DRIFT` verified under v1.2; separates quantization from capacity) |
| *"Automate Rung 1–3 boundary-rule search or `class_weighted` early-stopped MLX LoRA + `mlx_lm.fuse`."* | [`medgemma-specializer`](../skills/medgemma-specializer/SKILL.md) | `cd specializer && go run . -shootout -dataset-bench trialgpt\|pubmedqa ...` | Graduated Genkit Go control plane + zero-LLM hard-veto Auditor + audited viability verdict |

---

## 4. Step-by-Step Clinician-Technologist Walkthrough

You can operate every step either by **pasting the prompt into Antigravity / `agy`** or by **running the exact CLI commands directly**.

### Stage 1 — Hardware Preflight & Local Serving (`medgemma-setup`)
- **Agent Prompt:**
  > *"Follow `skills/medgemma-setup/SKILL.md`, run `uv run python scripts/preflight.py --recommend --modality multimodal --need-tools`, and help me launch and smoke-test the recommended local MedGemma 2 server."*
- **Direct CLI:**
  ```bash
  uv sync
  uv run python scripts/preflight.py --recommend --modality multimodal --need-tools
  make start-e4b   # or make start-26b on 32 GB+ Macs
  make smoke && make workflows
  ```

### Stage 2 — Trust-Calibration Interview & Checklist Authoring (`medgemma-clinical-builder`)
- **Agent Prompt:**
  > *"Follow `skills/medgemma-clinical-builder/SKILL.md` and interview me using `references/trust_interview_template.md` (1–2 questions at a time) for a [Prior Auth / Pre-Op / Trial / Referral / Discharge / Bundle / CDI] workflow. Lock down our `MPQ-1` grouping key, scaffold the declarative JSON rule pack + 5-variant zero-PHI synthetic suite, and run the Adversarial Persona checklist."*
- **What you walk away with (zero custom Python needed):**
  1. Completed Trust-Calibration Interview capturing `False-READY = 0%` tolerance, `must_be_absent` exclusions, `absent_means` (`missing` vs. `fail`), `max_age_days` lab freshness, and **`MPQ-1` entity/patient grouping key**.
  2. Versioned JSON rule pack under `workflows/fixtures/checklists/<pack_id>.json` quoting every policy clause verbatim.
  3. Zero-PHI synthetic suite with all 5 canonical variants (`complete`, `single_missing`, `pertinent_negative_fail`, `conflicting`, `noisy_edge`) plus pre-pilot verification across all three adversarial personas (*Novice*, *Skeptical Expert*, *Confused Expert / Out-of-Scope Diagnostic Bait*).
  4. Offline `<15s` clinician HTML audit report (`--html-report`) highlighting verbatim chart evidence spans alongside verbatim policy clauses.

### Stage 3 — Paired Calibration, Deterministic Auditing & SFT Go/No-Go (`medgemma-eval-calibrator`)
- **Agent Prompt:**
  > *"Follow `skills/medgemma-eval-calibrator/SKILL.md`. Verify `MPQ-1` split hygiene, run `benchmarks/eval_abstention.py` with `--json-schema --no-thinking` (26B) or `--thinking-budget 512` (E4B), run a 2,000-draw paired bootstrap comparison against baseline, audit the Markdown report with `scripts/audit_receipts.py receipts`, and deliver an Adaptation Ladder Go/No-Go verdict."*
- **Direct CLI:**
  ```bash
  # 1. Verify MPQ-1 split hygiene (zero entity/patient/pack/text leakage)
  uv run python scripts/audit_receipts.py data-hygiene

  # 2. Compare baseline vs. candidate with 2,000-draw paired bootstrap 95% CIs
  uv run python benchmarks/eval_abstention.py \
    --pair benchmarks/results/eval_abstention_BASE.json benchmarks/results/eval_abstention_CAND.json \
    --paired-mode split_span_gated \
    --out-json .run/paired.json --out-md .run/paired.md

  # 3. Independently audit the Markdown report against JSON receipts (zero-LLM hard veto)
  uv run python scripts/audit_receipts.py receipts \
    --report .run/paired.md \
    --receipts benchmarks/results/eval_abstention_BASE.json benchmarks/results/eval_abstention_CAND.json \
    --paired-json .run/paired.json

  # 4. Check SFT Eligibility Gate BEFORE considering Local MLX LoRA
  uv run python scripts/audit_receipts.py sft-gate --dataset benchmarks/cases/lora_train_disjoint_v1.json
  ```

---

## 5. Audited Before-vs-After Epic Scorecard (`medgemma-ale` Receipts)

Every metric below is computed deterministically from committed JSON receipts under [`benchmarks/results/`](../benchmarks/results/) using 2,000-draw paired non-parametric bootstrap (`seed=42`) and verified by our Receipt-Grounding Auditor (`arXiv:2612.25603v2` methodology):

### A. Capability Upgrade (Pre-Epic vs. Post-Epic `medgemma-ale`)

| Dimension | Before Epic (`af52777`) | After Epic (`medgemma-ale.1`–`.6`) | Concrete Module / Command |
| :--- | :--- | :--- | :--- |
| **Statistical Uncertainty** | Single-run point percentages only | **2,000-draw paired bootstrap 95% CIs (`[p2.5, p97.5]`)** + auto **Small-Sample Variance Disclaimer** ($N_{\text{test}} < 100$ or minority $< 30$) | [`benchmarks/eval_stats.py`](../benchmarks/eval_stats.py) · `eval_abstention.py --pair` |
| **Class Imbalance & Parse Errors** | Exact routing accuracy + raw `parse_errors` count | **Macro-F1**, per-class precision/recall, explicit **`UNPARSEABLE` sentinel** (never dropped), and **Non-Compensatory All-Aspect Pass** | `compute_classification_metrics()` · `evaluate_abstention_all_aspect_pass()` |
| **Split Leakage (`MPQ-1`)** | Ad-hoc test assertions on built-in packs only | Deterministic **`prepare_grouped_splits()`** + CLI **`data-hygiene`** gate catching group overlap, normalized duplicate texts, and corrupted labels | [`scripts/audit_receipts.py`](../scripts/audit_receipts.py) (`data-hygiene`) |
| **Report Integrity & Anti-Rationalization** | Manual review of Markdown tables | Zero-LLM **`receipts` auditor** cross-checking every Markdown cell against JSON receipts + vetoing post-hoc excuses when $\Delta \le 0$ | [`scripts/audit_receipts.py`](../scripts/audit_receipts.py) (`receipts`) |
| **Fine-Tuning Discipline** | Prose guidance only | Deterministic **`sft-gate`** wired into `lora_calibration_spike.py` (hard veto on leakage/math; soft gate on $N_{\text{train}} < 200$ & $\ge 80\%$ skew) | [`scripts/audit_receipts.py`](../scripts/audit_receipts.py) (`sft-gate`) |
| **External Public Grounding** | Synthetic clinical vignettes only | Live Apple M5 **Public Domain `ncbi/TrialGPT-Criterion-Annotations`** bridge (`N_test=72`, all 6 classes, audited paired bootstrap receipt) | [`benchmarks/eval_public_bridge.py`](../benchmarks/eval_public_bridge.py) · [`eval_trialgpt_bridge.md`](../benchmarks/results/public_bridge/eval_trialgpt_bridge.md) |
| **Automated Test Coverage** | 62 Python tests + 10 Go tests | **86 Python tests + 11 Go tests** (all offline, zero network required; includes `test_quant_drift.py` & cross-language v1.2 conformance) | `uv run pytest -v` |

### B. Paired Bootstrap Evidence Summary Across Committed Receipts (2,000 Draws, `seed=42`)

| Comparison (Saved Receipts) | Primary Metric Delta (95% CI) | Macro-F1 Delta (95% CI) | All-Aspect Pass | Audited Verdict |
| :--- | :---: | :---: | :---: | :--- |
| **Rung 0 → Rung 3** *(Stress v1.2, $N=6$: `E4B direct_e2e` → `split_span_gated`)* | **`33.3% → 100.0%`** (`+66.7pp [+33.3, +100.0]`, **sig.**) | **`0.3889 → 1.0000`** (`+0.6111 [+0.1667, +1.0000]`, **sig.**) | `FAIL → PASS` | `CANDIDATE IMPROVED` *(Variance Disclaimer active)* |
| **v1.1 → v1.2 Dual-Span Conflict** *(Stress, $N=6$: `E4B-llama-Q8` → `E4B-mlx-v1.2-nothink`)* | **`50.0% → 100.0%`** (`+50.0pp [+16.7, +83.3]`, **sig.**) | **`0.4889 → 1.0000`** (`+0.5111 [+0.0714, +0.8333]`, **sig.**) | `FAIL → PASS` | `CANDIDATE IMPROVED` *(Variance Disclaimer active)* |
| **Small-$N$ SFT Check** *(Baseline v1, $N=12$: `Base E4B` → `28-ex LoRA`)* | `91.7% → 91.7%` (`+0.0pp [0.0, 0.0]`, retained `0.0pp`) | `0.7143 → 0.7143` (`+0.0000`, retained `0.0000`) | `PASS → PASS` | **`NO-GO / BASELINE RETAINED`** *(`sft-gate`: `N_train=28 < 200`)* |
| **Public TrialGPT Bridge** *(`ncbi/TrialGPT`, $N=72$, `0` patient overlap: `E4B Q8` → `26B Q4_K_M`)* | **`51.4% → 72.2%`** (`+20.8pp [+6.9, +34.7]`, **sig.**) | `0.5090 → 0.5306` (`+0.0216 [-0.0940, +0.2561]`, n.s.) | `FAIL → FAIL` | `CANDIDATE IMPROVED` *(per-class recall exposed 26B `0.00` F1 on `not applicable` & `30.8%` False-Eligible → Rung-3 target)* |
| **8-Arm Quantization Drift** *(`medgemma-wbd`, Stress $N=6$ + Parity $N=9$: `E4B Q4_K_M`/`Q8_0`/`MLX` → `BF16`; `26B Q4_K_M`/`MLX-4bit` → `Q6_K`)* | **`100.0% → 100.0%`** (`+0.0pp [+0.0, +0.0]`, `6/6` agree) | `1.0000 → 1.0000` (`+0.0000`) | `PASS → PASS` | **`ZERO_DRIFT`** *(E4B refusal miss `0/1` persists in lossless `BF16` → capacity, not quant; `26B Q4_K_M` matches `Q6_K` `1/1`)* |

---

## 6. Further Reading & Governance Handoff
- **Architecture & 7 Clinical Workflow Families:** [`docs/clinical_patterns.md`](clinical_patterns.md)
- **Hardware Benchmarks & Local vs. Vertex AI Tradeoffs:** [`docs/onboarding.md`](onboarding.md) · [`docs/onboarding.pdf`](onboarding.pdf)
- **Institutional IRB / CMIO Stage-Gate Checklist:** [`docs/governance_checklist.md`](governance_checklist.md)
- **Methodology Reference:** Gao, C., et al. (2026). *Model Specializer: An Agentic System to Democratize LLM Fine-Tuning.* Google. [`arXiv:2612.25603v2`](https://arxiv.org/abs/2612.25603).
