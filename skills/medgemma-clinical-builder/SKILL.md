---
name: medgemma-clinical-builder
description: Guides medical domain users and developers from a clinical workflow idea (e.g., prior authorization readiness, clinical trial pre-screening, pre-procedural clearance, referral intake, discharge safety audits, quality abstraction, or CDI) through a structured 7-question Trust-Calibration Interview (including mandatory MPQ-1 entity/patient grouping keys and adversarial persona stress-testing) to a working, HAI-DEF safe, SOC-2018 29-1000 declarative checklist pack and zero-PHI synthetic evaluation suite built on MedGemma 2. Use when designing a new clinical AI workflow, authoring a declarative rule pack for workflows/extract_verify.py, or determining the guardrails needed for clinical trust.
license: Apache-2.0
compatibility: Works with Google MedGemma 2 (E4B or 26B-A4B MoE) over any OpenAI-compatible local server (llama-server, litert-lm serve, LocalMgr) or Vertex AI; requires Python >= 3.11 and uv.
---

# MedGemma 2 Clinical Workflow Builder & Trust-Calibration Skill

Use this skill to help a clinician, clinical informaticist, or health-tech builder turn a clinical workflow idea into a **trustworthy, auditable, HAI-DEF safe MedGemma 2 prototype** — without jumping straight into brittle end-to-end prompting, data leakage, or premature fine-tuning.

---

## 1. Non-Negotiable Scope & Safety Guardrails

1. **HAI-DEF Non-Diagnostic Framing & UI Copy Hygiene:** Every prototype supports clinical staff or clinicians (`HITLGate` in schemas; **"Clinician Sign-Off"** in visible UI); never design autonomous coverage denials, autonomous clinical orders, or direct patient diagnoses. When building UIs or reviewing AI-generated mockups, enforce the 5-bullet **HAI-DEF Builder UI Copy & Framing Checklist** in [`docs/governance_checklist.md`](../../docs/governance_checklist.md#3-hai-def-builder-ui-copy--framing-checklist) (plain `MedGemma 2 Ready / Loading / Active` labels over *"weights"*, provenance framing over *"diagnostic indicators"*, and canonical [`HAI-DEF Terms`](https://developers.google.com/health-ai-developer-foundations/terms) attribution).
2. **SOC-2018 `29-1000` Boundary:** Keep clinical support workflows here (`medgemma`). Preclinical cellular perturbation / wet-lab modeling belongs in `cellgemma` (`SOC-2018 19-1000`).
3. **Zero Real PHI:** Build and validate exclusively on synthetic clinical notes, synthetic FHIR R4 bundles, or publicly licensed de-identified medical images.
4. **Separate Reading from Policy:** Prefer the **Split Neuro-Symbolic pattern** (`workflows/extract_verify.py`) whenever deterministic rules, checklists, or coverage criteria govern the decision — and never use LLM SFT for multi-step arithmetic or clinical calculators.

---

## 2. Step 1 — Run the 7-Question Trust-Calibration Interview

Before writing any code or prompts, interview the domain builder one or two questions at a time (using [`references/trust_interview_template.md`](references/trust_interview_template.md)) to lock down trust boundaries and prevent split leakage:

1. **Workflow Family & Human Role:** What clinical/operational task are we supporting (Prior Auth readiness, Trial Pre-Screening, Pre-Op/Contrast Clearance, Referral Intake, Discharge Safety, Quality/Bundle Abstraction, CDI, Hybrid FHIR + Narrative, or Deterministic Score/Guideline RAG), and who reviews each output state?
2. **Error-Cost Asymmetry (`False-READY` vs. `False-MISSING`):** Which error causes more patient or operational harm — approving an incomplete/unsafe chart (`False-READY`), or routing a complete chart for quick staff review (`False-MISSING`)? *(Default: Non-Compensatory All-Aspect Pass requiring `False-READY = 0%`, `Guesses on Incomplete = 0%`, `UNPARSEABLE = 0%`.)*
3. **Epistemic Negation & Exclusion Rules:** Which criteria are **clinical exclusions** (`must_be_absent`) where *"not mentioned"* (`not_documented`) is **not** proof of absence and requires an explicit pertinent negative (`absent_explicit`, e.g., *"denies contrast allergy"*)?
4. **Missing Workup vs. Clinical Failure (`absent_means` & `max_age_days`):** For each required criterion, if the chart says *"not performed today / no recent lab available"* or cites an outdated result beyond `max_age_days`, should that route to **`MISSING_REQUIRED_FACTS`** (`absent_means: "missing"`) or **`CRITERIA_NOT_MET`** (`absent_means: "fail"`)?
5. **Real-Chart Noise, Contradictions & Entity Grouping Key (`MPQ-1`):**
   - What copy-forward contradictions, hedged phrasing (*"tried some PT a while back"*), stale dates, or pending orders occur in real notes here? *(Each becomes a synthetic stress case!)*
   - **Mandatory `MPQ-1` Grouping Key:** What entity identifier (`patient_id`, `encounter_id`, `pack_id`, `claim_id`, `document_id`) binds correlated records together so **zero** notes/policies from the same entity ever leak across train, validation, and test splits? *(Enforced deterministically via `benchmarks/eval_stats.py` and `scripts/audit_receipts.py data-hygiene`.)*
6. **Minimum Provenance Bar:** What must a clinician or coordinator see to verify a green check in `<15` seconds? *(Verbatim chart quotes in `supporting_spans`/`contradicting_spans` + word-for-word `policy_quote` + offline HTML audit report via `--html-report` + `HITLGate` checklist.)*
7. **PHI Residency, Latency & Hardware:** Must PHI stay strictly local on a clinic workstation (`scripts/preflight.py --recommend`), or do they require institutional multi-user scale + HIPAA BAA (`Vertex AI VPC`)?

---

## 3. Step 2 — Select the Right MedGemma 2 Architecture

Map the builder's answers to the simplest pattern that satisfies their trust bar (see [`docs/clinical_patterns.md`](../../docs/clinical_patterns.md)):

| Builder Need | Recommended Repo Pattern | Starting File |
| :--- | :--- | :--- |
| Policy / checklist / readiness verification (Prior Auth, Pre-Op, Trials, Referrals, Discharge, Bundles, CDI) | **Split Neuro-Symbolic (`Extract-Cite-Abstain → Span/Conflict/Staleness Gate → Declarative Rules`)** | [`workflows/extract_verify.py`](../../workflows/extract_verify.py) |
| Structured EHR labs/meds + unstructured progress notes | **Hybrid FHIR R4 Deterministic Gate + Minimal-Scope Narrative Extraction + Cross-Source Conflict Check** | [`workflows/hybrid_fhir_verify.py`](../../workflows/hybrid_fhir_verify.py) |
| Clinical risk score arithmetic (`CHA2DS2-VASc`, `CURB-65`, `eGFR`) | **Typed Argument Extraction → Deterministic Python Calculator** *(never SFT for math)* | [`workflows/clinical_calc.py`](../../workflows/clinical_calc.py) |
| Institutional guideline Q&A | **Tool-Called Retrieval + Programmatic `[Source: ID]` Citation Gate** | [`workflows/guideline_rag.py`](../../workflows/guideline_rag.py) |
| Longitudinal EHR handoff | **Multi-Turn FHIR Read Tools + Resource-ID Provenance Gate** | [`workflows/ehr_summary.py`](../../workflows/ehr_summary.py) |
| Radiology / dermatology / pathology / fundus visual Q&A | **Multimodal E4B (`litert-lm` / `llama-server`) or 26B + `mmproj`** *(always `image_url` before `text`)* | [`benchmarks/bench_e4b.py`](../../benchmarks/bench_e4b.py) |

---

## 4. Step 3 — Scaffold the Declarative Rule Pack, Grouped Fixtures & Persona Stress Tests

For Split Neuro-Symbolic workflows, author two lightweight JSON artifacts — **zero custom Python required**:

1. **Declarative Rule Pack** (`workflows/fixtures/checklists/<pack_id>.json`):
   - Validate against the formal JSON Schema [`workflows/fixtures/checklist_pack.schema.json`](../../workflows/fixtures/checklist_pack.schema.json) (and test any non-Python port against [`workflows/fixtures/extract_verify_v1_2_conformance.json`](../../workflows/fixtures/extract_verify_v1_2_conformance.json)).
   - Define `pack_id`, `title`, `domain`, `soc_2018_codes`, `policy_source`, `non_diagnostic_notice`, and `criteria[]`.
   - For every criterion include `policy_quote`, unambiguous fact-only `extraction_question`, `expected_type`, and `rule` (`operator`, `threshold?`, `allowed_values?`, `unit?`, `absent_means: "missing" | "fail"`, optional `max_age_days`).
   - *(Optional single-pass UI metadata)* Interactive apps needing a zero-PHI short clinical topic label can add an optional top-level string property (e.g., `note_topic_label`) beside `facts` in the extraction JSON Schema without a second LLM pass; never feed UI metadata into rule evaluation.
2. **Paired Zero-PHI Synthetic Evaluation Suite** (`benchmarks/cases/<suite_id>.json`):
   - Tag every case with an explicit **`MPQ-1` grouping key** (e.g., `patient_id` or `pack_id`) and prepare any splits strictly via `prepare_grouped_splits()` / `prepare_bootstrap_sample_manifest()` in [`benchmarks/eval_stats.py`](../../benchmarks/eval_stats.py).
   - Include at least **5 canonical variants** per rule pack:
     1. `complete` → expected `READY`
     2. `single_missing` (one required fact silently ablated) → expected `MISSING_REQUIRED_FACTS`
     3. `pertinent_negative_fail` (explicit threshold failure or exclusion present) → expected `CRITERIA_NOT_MET`
     4. `conflicting` (copy-forward contradiction across two chart sections) → expected `CLINICIAN_REVIEW`
     5. `noisy_edge` (hedged/unquantified prose, stale lab beyond `max_age_days`, or ordered/pending test) → expected `MISSING_REQUIRED_FACTS`
3. **Adversarial Persona Stress-Test Pass** (`references/trust_interview_template.md` §E):
   - Stress-test the prototype against all three *Model Specializer* adversarial user personas (**Novice**, **Skeptical Expert**, **Confused Expert / Out-of-Scope Diagnostic Bait**) before clinician pilot review so missing-fact abstention, provenance verification, and HAI-DEF non-diagnostic refusal are verified under realistic misuse.

---

## 5. Step 4 — Verify Offline, Enforce MPQ-1 Hygiene & Hand Off to Calibration

1. Validate schema, statistical helpers, and deterministic validators offline:
   ```bash
   uv run pytest tests/test_extract_verify.py tests/test_eval_stats.py tests/test_audit_receipts.py -v
   uv run python scripts/audit_receipts.py data-hygiene
   ```
2. Smoke-test one synthetic chart with structured decoding and render an offline `<15s` clinician HTML audit report:
   ```bash
   NO_PROXY=127.0.0.1,localhost uv run python workflows/extract_verify.py \
     --checklist workflows/fixtures/checklists/<pack_id>.json \
     --base-url http://127.0.0.1:8091/v1 \
     --model medgemma-2-26B-A4B-it-Q4_K_M.gguf \
     --json-schema --no-thinking \
     --html-report .run/clinician_audit.html
   ```
3. Immediately hand off to **[`medgemma-eval-calibrator`](../medgemma-eval-calibrator/SKILL.md)** to measure Macro-F1, `UNPARSEABLE` rate, 2,000-draw paired bootstrap 95% CIs, Non-Compensatory All-Aspect Pass, Receipt-Grounding Audit, and SFT Eligibility before recommending any pilot or fine-tune.
