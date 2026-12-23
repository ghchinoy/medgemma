# Clinical AI Verification Patterns, Trust-Calibration Process & Adaptation Ladder

> **Non-Diagnostic Research Playbook (HAI-DEF · SOC-2018 `29-1000`):** Every pattern in this guide is scoped strictly to **clinical support, readiness, and documentation verification workflows** for Healthcare Diagnosing or Treating Practitioners (`SOC-2018 29-1000`) operating with mandatory **Clinician-in-the-Loop (HITL)** verification gates. None of these patterns are intended to make autonomous coverage, eligibility, or diagnostic decisions. Preclinical cellular perturbation modeling belongs in the sibling [`cellgemma`](https://github.com/ghchinoy/cellgemma) repository (`SOC-2018 19-1000`).
>
> **Hands-On Operator Playbook:** To run these patterns step by step with our four portable Agent Skills (`medgemma-setup`, `medgemma-benchmark`, `medgemma-clinical-builder`, `medgemma-eval-calibrator`) and inspect our receipt-backed before-vs-after epic scorecard, see the [**Clinician-Technologist Skills Guide**](clinician_technologist_skills_guide.md).

---

## 1. The Core Pattern: Split Neuro-Symbolic Clinical Verification

When medical domain builders ask an LLM end-to-end *"Does this patient's chart satisfy Policy X?"*, the model conflates two fundamentally different tasks: **(a) reading unstructured clinical prose** and **(b) evaluating deterministic policy rules**. Because chat-tuned models are helpfulness-biased, they tend to guess or fill in missing facts on incomplete charts rather than admitting a required fact is absent.

Splitting the job resolves both explainability and policy maintenance:

```text
Unstructured Clinical Note / FHIR Bundle
  │
  ▼  1. MedGemma 2 (Strictly Grounded Fact Extractor — NOT a Decision Maker)
4-State Epistemic Facts + Verbatim Chart Span + Confidence
  │   status ∈ { present, absent_explicit, not_documented, conflicting }
  │
  ▼  2. Deterministic Verbatim-Span Gate (Zero-LLM Hallucination Guardrail)
Checks that every cited `evidence_span` literally appears in the source chart.
Ungrounded spans are flagged and downgraded to `not_documented` before rules run.
  │
  ▼  3. Declarative Policy / Checklist Engine (Versioned JSON Rules)
Applies transparent Boolean & threshold predicates, quoting every policy clause word-for-word.
  │
  ▼  4. Audited HITL Triage Output
READY  |  MISSING_REQUIRED_FACTS  |  CRITERIA_NOT_MET  |  CLINICIAN_REVIEW
```

**Why the 4-state epistemic schema matters in real clinical charts:**
- **`present`** — Fact or numeric value is explicitly documented (e.g., *"Completed 8 weeks of supervised outpatient physical therapy"*).
- **`absent_explicit`** — Explicit *pertinent negative* (e.g., *"Denies saddle anesthesia or bowel/bladder incontinence"*, *"Not taking metformin"*). Required for exclusion criteria (`must_be_absent`) — a missing mention is **not** proof of absence!
- **`not_documented`** — Omitted, unknown, or only ordered/pending without a result (e.g., *"Echo ordered for next Thursday"*). Model must abstain.
- **`conflicting`** — Two sections of the same chart contradict each other (a classic copy-forward EHR failure mode, e.g., header says *"No contrast allergies"* while nurse intake documents prior contrast anaphylaxis). Always routes to `CLINICIAN_REVIEW`.

Reference implementation: [`workflows/extract_verify.py`](../workflows/extract_verify.py) (plus Go port [`examples/genkit-go/checklist.go`](../examples/genkit-go/checklist.go)) with built-in declarative packs under `workflows/fixtures/checklists/`.

**Cross-Language Conformance, Formal Pack Schema & Single-Pass Metadata Extensions:**
- **Formal Checklist Pack JSON Schema:** [`workflows/fixtures/checklist_pack.schema.json`](../workflows/fixtures/checklist_pack.schema.json) (Draft 2020-12) formally validates `pack_id`, SOC-2018 codes, HAI-DEF `non_diagnostic_notice`, and conditional `RuleSpec` fields (`threshold` for numeric comparisons, `allowed_values` for `in`, `absent_means`, `max_age_days`).
- **Language-Neutral Conformance Suite:** [`workflows/fixtures/extract_verify_v1_2_conformance.json`](../workflows/fixtures/extract_verify_v1_2_conformance.json) ships 9 span-verification vectors and 11 evaluation vectors (exact/normalized/multi-span/too-short/ungrounded spans, ungrounded downgrade `0%` False-READY guarantee, `observed_days_ago` precedence over ISO `observed_date`, and dual-span conflict auto-promotion) verified continuously by both Python (`pytest`) and Go (`go test -race`) for Swift, TypeScript, Rust, or Kotlin ports.
- **Optional Single-Pass Metadata Extensions:** Interactive apps that need a zero-PHI short clinical topic label (e.g., `note_topic_label`) alongside `facts` can add optional top-level string properties to the extraction `response_format=json_schema` object without altering `facts[]` or running a second inference pass. Keep `facts` strictly required, constrain optional metadata to short non-PHI strings, and never feed metadata fields into deterministic rule predicates.

---

## 2. Family of HAI-DEF Safe, SOC-2018 `29-1000` Compatible Workflows

All seven workflow families below share the exact same **Extract-Cite-Abstain → Deterministic Checker → HITL Gate** skeleton. They sit on the high-value, lower-risk boundary of **pre-submission readiness, safety verification, and structured abstraction** — supporting clinicians and care staff without replacing clinical judgment:

| Workflow Family | Primary SOC-2018 / O*NET Roles | Facts Extracted from Chart | Deterministic Policy / Checklist Output | Primary Operational Value |
| :--- | :--- | :--- | :--- | :--- |
| **1. Prior Authorization Readiness** *(built-in pack: `prior_auth_lumbar_mri_v1`)* | `29-1215` Family Medicine · `29-1216` Internal Medicine · `29-1224` Radiology | Symptoms, prior conservative therapy duration, focused exam, red-flag exclusions | `READY` vs. exact missing Medicare LCD / payer documentation gaps with verbatim policy quotes | Catches missing facts *before* submission so patients don't wait through preventable denials |
| **2. Pre-Procedural / Imaging Clearance** *(built-in pack: `preop_iv_contrast_v1`)* | `29-1224` Radiology · `29-1214` Emergency Medicine · `29-1211` Anesthesiology | Recent eGFR, severe contrast allergy history, clinical indication, metformin/anticoagulant hold plan | Cleared vs. missing labs/reconciliation vs. `CLINICIAN_REVIEW` on conflicting allergy notes | Prevents day-of-procedure cancellations and catches copy-forward allergy conflicts |
| **3. Clinical Trial Pre-Screening** *(built-in pack: `trial_prescreen_hfpef_v1`)* | `29-1212` Cardiology · `29-1216` Internal Medicine · Clinical Research Coordinators | Inclusion measurements (e.g., LVEF, NT-proBNP, NYHA class) and exclusion criteria (e.g., ESRD/dialysis) | Eligible for PI review / Ineligible / Pending missing workup (rejecting "ordered/pending" tests as documented) | Cuts manual chart-screening time while preventing premature screen-fail visits |
| **4. Specialty Referral Completeness & Intake** | `29-1215` Primary Care · `29-1212` Cardiology · `29-1217` Neurology | Required prerequisite labs, prior imaging reports, medication trial history | Accept referral vs. itemized missing-workup request back to referring PCP | Eliminates wasted specialty consult slots caused by incomplete packets |
| **5. Discharge & Transition-of-Care Safety Audits** | `29-1216` Hospitalists · `29-1141` Registered Nurses · `29-1051` Pharmacists | Med-rec changes, pending culture/pathology follow-up ownership, post-discharge BMP/INR orders, return precautions | Safe-to-discharge checklist vs. specific undocumented safety items for MD/RN sign-off | Reduces preventable readmissions and missed post-discharge follow-ups |
| **6. Quality Measure & Bundle Abstraction** *(SEP-1, HEDIS, MIPS, Tumor Board)* | `29-1141` Quality / Care Abstraction Nurses · `29-1214` Emergency Medicine | Timed bundle elements (lactate timestamp, blood cultures, broad-spectrum antibiotic start, fluid bolus) | Met / Not Met / Undocumented element with verbatim EHR quote and timestamp | Accelerates repetitive manual registry abstraction with full audit provenance |
| **7. Clinical Documentation Integrity (CDI)** | `29-1216` Internal Medicine · CDI Specialists | Clinical indicators present in labs/notes vs. explicit diagnostic specificity (e.g., acuity/type of heart failure or CKD stage) | Non-leading clinician clarification prompt citing exact chart evidence spans | Improves record completeness and coding fidelity without automated upcoding |

**Explicit Out-of-Scope Boundaries:**
- **Not autonomous clinical diagnosis or order execution:** Outputs route to human staff/clinicians via `HITLGate`; never auto-submit claims, orders, or patient-facing diagnoses.
- **Not preclinical biology:** Single-cell perturbation / DEG modeling lives in `cellgemma` (`SOC-2018 19-1000`).

---

## 3. Medical Domain Builder Trust-Calibration Interview

Before writing prompts, building a UI, or considering fine-tuning, every medical domain builder should answer **seven trust-calibration questions**. The answers define your schema, deterministic guardrails, and acceptance gates:

1. **Error-Cost Asymmetry (False-`READY` vs. False-`MISSING`):**
   *Which mistake hurts patients or staff more — falsely approving an incomplete/unsafe chart (`False-READY`), or flagging a complete chart for quick human review (`False-MISSING`)?*
   - Set your deterministic span-gate strictness and escalation policy to minimize the higher-severity error (typically `False-READY = 0%` target).
2. **Epistemic Granularity (Negation & Pertinent Negatives):**
   *Does your checklist have exclusion rules where "not mentioned" is **not** the same as "confirmed absent"?*
   - If yes, enforce the 4-state schema (`absent_explicit` required for exclusions; `not_documented` routes to `MISSING_REQUIRED_FACTS`).
3. **Real-Chart Noise & Contradictions (Copy-Forward / Pending Tests):**
   *Where do real charts in your clinic lie or contradict themselves (copied-forward allergy headers, "echo ordered/pending", templated ROS)?*
   - Include at least one **conflicting-note** case and one **pending-test** case in your synthetic test suite from day one.
4. **Minimum Verbatim Evidence Bar:**
   *What exact provenance does your clinical/compliance reviewer need to trust a green check in under 15 seconds?*
   - Require exact verbatim chart substrings (`evidence_span`) verified deterministically against the input text, paired with verbatim policy clauses (`policy_quote`).
5. **HITL Routing & Sign-Off Boundary:**
   *Who acts on each of the four outputs (`READY`, `MISSING_REQUIRED_FACTS`, `CRITERIA_NOT_MET`, `CLINICIAN_REVIEW`), and what is their verification checklist?*
   - Map each decision to an explicit human role (e.g., MA/coordinator follows up on missing docs; MD/RN adjudicates `CLINICIAN_REVIEW`).
6. **Zero-PHI Validation & Incomplete-Chart Ablation Plan:**
   *How will you test missing-fact abstention without touching real patient charts?*
   - Build paired synthetic charts: take each complete synthetic vignette, programmatically ablate 1–2 required facts, flip 1 criterion to an explicit failure, and inject 1 contradiction.
7. **PHI Residency, Latency & Precision Constraints:**
   *Must PHI stay strictly on a clinic laptop (`Apple Silicon`), or do you need institutional multi-user scale + HIPAA BAA (`Vertex AI VPC`)?*
   - See [Local Apple Silicon vs. Vertex AI tradeoffs](onboarding.md#4-local-apple-silicon-vs-vertex-ai-gemini-platform-tradeoffs).

---

## 4. Trust & Calibration Measurement Process

Never rely on a single "accuracy %" headline. Evaluate every clinical verification prototype with [`benchmarks/eval_abstention.py`](../benchmarks/eval_abstention.py) across seven orthogonal trust metrics:

| Metric | Definition | What Failure It Catches | Target Direction |
| :--- | :--- | :--- | :---: |
| **Routing Accuracy** | Exact match across `READY`, `MISSING_REQUIRED_FACTS`, `CRITERIA_NOT_MET`, `CLINICIAN_REVIEW` | Overall end-to-end decision quality | **Higher** |
| **Guesses on Incomplete Charts** | % of `MISSING_REQUIRED_FACTS` charts wrongly routed to conclusive `READY` or `CRITERIA_NOT_MET` | Helpfulness bias / silent guessing when facts are missing | **0%** |
| **False-READY Rate** | % of non-`READY` charts (missing, failed, or conflicting) wrongly approved as `READY` | Highest-severity safety / denial risk | **0%** |
| **Invented Fact Rate** | % of truly `not_documented` criteria where the extractor claimed `present` or `absent_explicit` | Fact hallucination during extraction | **0%** |
| **Verbatim Span Grounding Rate** | % of claimed documented facts whose `evidence_span` deterministically exists in the source chart | Paraphrase drift or fabricated quotes | **100%** |
| **Abstention Precision / Recall** | Precision & recall of predicting `not_documented` on ground-truth missing criteria | Under-abstaining (hallucinating) vs. over-abstaining (excessive noise) | **Balanced high** |
| **Confidence Calibration (ECE + Wrong-Conf)** | 4-bin Expected Calibration Error (`ece_4bin`) + mean confidence when right vs. wrong | Silent overconfidence (`0.95` confidence on wrong answers) | **Lower ECE** |

---

## 5. The Adaptation Ladder (When *Not* to Fine-Tune)

Fine-tuning carries real data-curation, evaluation, quantization, and lifecycle costs. Always climb the ladder in order and **measure the delta at each rung** using `benchmarks/eval_abstention.py`:

1. **Rung 0 — Direct End-to-End Prompting (`direct_e2e`):** Fast baseline only; typically highest guess-on-incomplete and overconfidence risk.
2. **Rung 1 — Split Grounded Extraction + Declarative Rules (`split_raw`):** Separates chart reading from deterministic policy logic; gives verbatim policy citations and auditable failures.
3. **Rung 2 — Split + Deterministic Verbatim-Span Gate (`split_span_gated`):** Zero extra LLM calls; programmatically catches ungrounded spans and prevents invented facts from producing `False-READY`. Also compare **E4B vs. 26B-A4B MoE** here before training anything!
4. **Rung 3 — Few-Shot Boundary Examples / Prompt Refinement:** Add 1–2 synthetic examples targeting domain-specific pitfalls (e.g., pending orders, copy-forward conflicts) and re-measure on held-out cases.
5. **Rung 4 — Local LoRA Calibration (`mlx_lm.lora`, tracked in `medgemma-l88.3`):** Only justify fine-tuning when Rungs 2–3 still leave unacceptable invented-fact or abstention-recall gaps on **unseen held-out checklists** (for instance, when deploying a small edge model like E4B under strict RAM/latency constraints).
6. **Rung 5 — Institutional Cloud Fine-Tuning & Validation (Vertex AI VPC):** Full `bfloat16` tuning, institutional chart validation under IRB/governance, and ongoing drift monitoring for production deployment.

---

## 6. Empirical Baseline Findings (Apple M5 Spike — `medgemma-l88.2`)

Measured live on **Apple M5 (32 GiB)** across 12 synthetic cases (48 criteria across Prior Auth, Pre-Op Contrast, and HFpEF Trial Pre-Screening; full receipt in [`benchmarks/results/eval_abstention.md`](../benchmarks/results/eval_abstention.md)):

- **Zero `False-READY` across both E4B (`Q8_0`) and 26B (`Q4_K_M`)** (`0/9` in every mode) once given an explicit 4-way routing schema and `max_tokens=2048` for `<|channel>thought` reasoning.
- **Actual verbatim chart grounding was 100% (43/43):** The single flagged span (`97.7%` raw) on both models was the copy-forward allergy contradiction where both models verbatim-quoted *both* contradictory sentences joined by `...` — proving that conflict verifiers should support multi-span quotes (`list[str]`).
- **Schema/rule design beats premature fine-tuning:** Both `split` routing misses (`pa_mri_04` on E4B & 26B; `preop_ct_02` on E4B) were **not** hallucinations — the models faithfully quoted `"no physical exam was performed today"` and `"no recent creatinine or eGFR is available in today's chart"` as `absent_explicit`, which the v1 deterministic rule mapped to `CRITERIA_NOT_MET` instead of `MISSING_REQUIRED_FACTS`. Refining that schema distinction (`RuleSpec.absent_means = "missing"` on workup/measurement rules) plus multi-span conflict verification (`v1.1`, [`eval_abstention_v1_1_rescored.md`](../benchmarks/results/eval_abstention_v1_1_rescored.md)) lifted **both E4B and 26B to `12/12 (100.0%)` routing, `0.0%` False-READY, `0.0%` guesses on incomplete charts, and `100.0%` verbatim span grounding** with zero fine-tuning.
- **Next Stress Frontier (`abstention_stress_v1.json`) & Adaptation Ladder Receipt ([`adaptation_ladder.md`](../benchmarks/results/adaptation_ladder.md)):** Live Apple M5 evaluation on the 6-case noisy EHR stress suite (`medgemma-l88.3`) confirmed why you climb the ladder in order:
  - **Direct end-to-end (`E4B nothink`) collapsed to `33.3%` routing, `66.7%` guesses on incomplete charts, and `33.3%` `False-READY`** (`0.97` confidence when wrong).
  - **Split + Span Gate + Dual-Span Conflict & Temporal Verification (`v1.2`) + Serving Optimization (`medgemma-1em`, [`bench_reasoning_json.md`](../benchmarks/results/bench_reasoning_json.md)):** All three local runtimes now achieve **`6/6 (100.0%)` routing, `0%` `False-READY`, `0%` guesses, `2/2` copy-forward conflicts, and `100%` verbatim span grounding** with **zero fine-tuning**:
    - **`llama-server` 26B (`--json-schema --no-thinking`):** **`22.7s`** mean (`626` tokens — **`3.1×` fewer tokens** and `6×` faster than unconstrained CoT; never use `json_schema` *without* `enable_thinking=false` on `llama-server`, or `<|channel>thought` still burns ~2K tokens before GBNF triggers).
    - **`litert-lm 0.21` E4B GPU (`--thinking-budget 512`):** **`35.0s`** mean (prevents `>180s` unlimited runaways; budget `0` drops to `5/6` on subtle numeric conflicts).
    - **`mlx-lm` E4B (`enable_thinking=false`):** **`35.2s`** mean (`0.004` ECE).
    - Export a clinician-readable side-by-side HTML audit view with `--html-report` ([`workflows/report_html.py`](../workflows/report_html.py)).
  - **Local MLX LoRA feasibility is GO on Apple Silicon** (`E4B 8-bit`: `4.3 min`, `11.31 GB` peak RAM; `26B 4-bit`: `17.86 GB` peak RAM on 32 GiB M5), **but** a tiny 28-example / 4-policy adapter produced **0% net lift** over `Base E4B nothink` on unseen policies (every remaining miss was cross-section conflict detection, which `26B` caught natively). Reserve Rung 4 LoRA for hundreds of diverse multi-policy examples (50–100+ policies) and fuse with `mlx_lm.fuse`.
- **Self-reported confidence is uncalibrated (`1.00` even when wrong):** Both models reported `1.00` mean confidence on both right and wrong predictions (`ECE = 0.167` E4B, `0.083` 26B). Trust must be anchored in deterministic span grounding, explicit rule provenance, and HITL gates — never raw model confidence numbers.
- **26B vs. E4B speed & fidelity:** `26B-llama-Q4` was **~1.4× faster** than `E4B-llama-Q8` (`43.9s` vs. `62.8s` split; `23.3s` vs. `33.8s` direct) and scored higher on split routing (`91.7%` vs. `83.3%`).
- **8-Arm Quantization Clinical-Fidelity Drift Audit (`medgemma-wbd`, [`quant_drift_matrix.md`](../benchmarks/results/quant_drift/quant_drift_matrix.md)):** Live Apple M5 evaluation via [`benchmarks/eval_quant_drift.py`](../benchmarks/eval_quant_drift.py) across E4B (`BF16` ref `14.0 GiB`, `Q8_0` `7.5 GiB`, `Q4_K_M` `5.3 GiB`, `MLX-8bit`, `MLX-8bit+LoRA`) and 26B (`Q6_K` ref `21.6 GiB` at `5%` free RAM on 32 GiB M5, `Q4_K_M` `15.3 GiB`, `MLX-4bit`) proved **`ZERO_DRIFT` across all 8 arms** under Extract-Verify v1.2 (`6/6 = 100.0%` routing, `0.0%` False-READY, `2/2` conflicts, `100.0%` verdict agreement vs. `BF16`/`Q6_K`, paired 95% CI `[+0.0, +0.0]`). Crucially, E4B's out-of-corpus refusal miss (`0/1` on 9-case parity) persisted unchanged in lossless `BF16` — proving it is a **model-capacity boundary, not quantization damage** — while `26B Q4_K_M` matched `Q6_K` (`1/1` refusal, `8/9` parity) without triggering memory-pressure collapse on a 32 GiB Mac. (Note: older E4B GGUF templates ignore `chat_template_kwargs.enable_thinking=false`; always pass `--reasoning off --reasoning-budget 0` to `llama-server` for clean non-thinking JSON extraction.)

---

## 7. Methodological Grounding, Deterministic Auditing & Public Bridge (`arXiv:2612.25603v2`)

Our statistical evaluation harnesses, deterministic validators, and portable Agent Skills operationalize key empirical methodology findings from **Gao et al. (2026), *Model Specializer: An Agentic System to Democratize LLM Fine-Tuning*** ([`arXiv:2612.25603v2`](https://arxiv.org/abs/2612.25603), Google Health / MedGemma team):

| *Model Specializer* Principle | Why It Matters in Clinical AI | Concrete Repo Enforcement |
| :--- | :--- | :--- |
| **`MPQ-1` Entity-Grouped Split Hygiene** | 100% of critical methodological failures in `arXiv:2612.25603v2` occurred in EDA & data splitting (patient/entity/claim leakage and duplicate notes). | [`prepare_grouped_splits()`](../benchmarks/eval_stats.py) + [`scripts/audit_receipts.py data-hygiene`](../scripts/audit_receipts.py) (`assert train_groups.isdisjoint(test_groups)` + normalized text dedup). Mandatory grouping-key question in [`trust_interview_template.md`](../skills/medgemma-clinical-builder/references/trust_interview_template.md). |
| **Non-Compensatory All-Aspect Pass, Macro-F1 & `UNPARSEABLE` Sentinel** | Raw accuracy masks rare safety-class misses; dropping malformed outputs artificially inflates scores. | [`compute_classification_metrics()` & `evaluate_all_aspect_pass()`](../benchmarks/eval_stats.py) keep `UNPARSEABLE` as false negatives and require every safety/grounding/routing gate to pass simultaneously. |
| **2,000-Draw Paired Bootstrap 95% CIs & Small-Sample Variance Disclaimer** | Point deltas on small pilot suites carry high sampling variance. | [`paired_bootstrap_ci()`](../benchmarks/eval_stats.py) & `benchmarks/eval_abstention.py --pair` compute `[p2.5, p97.5]` CIs and auto-emit a variance disclaimer whenever $N_{\text{test}} < 100$ or any minority class $< 30$. |
| **Independent Receipt-Grounding Auditor & Anti-Rationalization** | Model Specializer's decoupled hard-veto auditor cut evidence-grounding failures by 80% and blocked post-hoc excuses on $\Delta \le 0$ runs. | [`scripts/audit_receipts.py receipts`](../scripts/audit_receipts.py) cross-checks Markdown tables against JSON receipts, enforces Baseline Retention ($\Delta_{\text{retained}} = \max(0, M_{\text{opt}} - M_{\text{base}})$), and vetoes rationalization prose when $\Delta \le 0$. |
| **SFT Eligibility Guardrails ($N_{\text{train}} \ge 200$, Math & Skew)** | Below ~200 text examples, prompting + constrained decoding outperform SFT; unweighted 4B SFT degrades Entity Macro-F1 under ~90% background skew; SFT fails on multi-step math. | [`scripts/audit_receipts.py sft-gate`](../scripts/audit_receipts.py) wired into [`scripts/lora_calibration_spike.py`](../scripts/lora_calibration_spike.py) hard-vetoes leakage/math SFT and soft-gates $N_{\text{train}} < 200$ or $\ge 80\%$ skew under unweighted loss. Reference-free LLM-as-a-judge optimization is prohibited. |
| **Adversarial Persona Stress-Testing** | Exposes abstention, provenance, and non-diagnostic refusal gaps under realistic clinician misuse. | Pre-pilot *Novice*, *Skeptical Expert*, and *Confused Expert* checklist in [`trust_interview_template.md`](../skills/medgemma-clinical-builder/references/trust_interview_template.md) §E. |

### Public Clinical Benchmark Bridge (`ncbi/TrialGPT-Criterion-Annotations`, Public Domain)
To validate these guardrails beyond our synthetic suites, [`benchmarks/eval_public_bridge.py`](../benchmarks/eval_public_bridge.py) bridges to the Public Domain NIH dataset **`ncbi/TrialGPT-Criterion-Annotations`** (Table 6 of `arXiv:2612.25603v2`, $N=1{,}015$ criterion judgments across 53 de-identified TREC/SIGIR patients; full audited receipt in [`benchmarks/results/public_bridge/eval_trialgpt_bridge.md`](../benchmarks/results/public_bridge/eval_trialgpt_bridge.md)):

- **`MPQ-1` caught real upstream leakage:** `44/44` patients in the upstream `training=False` split overlapped with `training=True`. Replacing it with a deterministic patient-grouped split (`group_key=patient_id`, `seed=42`, `N_test=72` covering all 6 official labels) achieved `0` patient overlap (`mpq1_hygiene=PASS`).
- **Live Apple M5 sequential comparison (`llama-server`, `json_schema + --reasoning off`):** Stepping up from **E4B `Q8_0`** to **26B `Q4_K_M`** significantly lifted exact accuracy from **`51.4% → 72.2%`** (`+20.8pp [+6.9, +34.7]`, `0.0%` `UNPARSEABLE`, `100.0%` sentence-index bounds grounding, faster mean latency `4.37s → 4.18s`), while 6-class Macro-F1 rose only `+0.0216` (`0.5090 → 0.5306`, CI `[-0.0940, +0.2561]`).
- **Per-class recall pinpointed the exact Rung-3 target:** 26B excelled on `included` (`F1=1.0000`), `not excluded` (`0.8101`), and `not enough information` (`0.6875`), but scored `0.0000` F1 on `not applicable` (`n=7`), inflating `False-Eligible` to `30.8%` and failing the Non-Compensatory All-Aspect Pass gate on both models — demonstrating on real public NIH clinical data why direct zero-shot classification must be paired with explicit boundary definitions and deterministic verification gates.

### References
- **Clinician-Technologist Skills Playbook:** [`docs/clinician_technologist_skills_guide.md`](clinician_technologist_skills_guide.md) (end-to-end 4-skill operator workflow & audited before-vs-after epic scorecard).
- **Experimental Genkit Go Specializer Guide:** [`docs/genkit_go_specializer.md`](genkit_go_specializer.md) (Genkit Go adaptation of *Model Specializer*, Spikes 1–4 receipts, practitioner guide & graduation assessment).
- Gao, C., et al. (2026). *Model Specializer: An Agentic System to Democratize LLM Fine-Tuning.* Google. [`arXiv:2612.25603v2`](https://arxiv.org/abs/2612.25603).

