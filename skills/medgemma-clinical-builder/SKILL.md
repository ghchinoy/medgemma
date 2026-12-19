---
name: medgemma-clinical-builder
description: Guides medical domain users and developers from a clinical workflow idea (e.g., prior authorization readiness, clinical trial pre-screening, pre-procedural clearance, referral intake, discharge safety audits, quality abstraction, or CDI) through a structured 7-question Trust-Calibration Interview to a working, HAI-DEF safe, SOC-2018 29-1000 declarative checklist pack and zero-PHI synthetic evaluation suite built on MedGemma 2. Use when designing a new clinical AI workflow, authoring a declarative rule pack for workflows/extract_verify.py, or determining the guardrails needed for clinical trust.
license: Apache-2.0
compatibility: Works with Google MedGemma 2 (E4B or 26B-A4B MoE) over any OpenAI-compatible local server (llama-server, litert-lm serve, LocalMgr) or Vertex AI; requires Python >= 3.11 and uv.
---

# MedGemma 2 Clinical Workflow Builder & Trust-Calibration Skill

Use this skill to help a clinician, clinical informaticist, or health-tech builder turn a clinical workflow idea into a **trustworthy, auditable, HAI-DEF safe MedGemma 2 prototype** — without jumping straight into brittle end-to-end prompting or premature fine-tuning.

---

## 1. Non-Negotiable Scope & Safety Guardrails

1. **HAI-DEF Non-Diagnostic Framing:** Every prototype supports clinical staff or clinicians (`HITLGate`); never design autonomous coverage denials, autonomous clinical orders, or direct patient diagnoses.
2. **SOC-2018 `29-1000` Boundary:** Keep clinical support workflows here (`medgemma`). Preclinical cellular perturbation / wet-lab modeling belongs in `cellgemma` (`SOC-2018 19-1000`).
3. **Zero Real PHI:** Build and validate exclusively on synthetic clinical notes, synthetic FHIR R4 bundles, or publicly licensed de-identified medical images.
4. **Separate Reading from Policy:** Prefer the **Split Neuro-Symbolic pattern** (`workflows/extract_verify.py`) whenever deterministic rules, checklists, or coverage criteria govern the decision.

---

## 2. Step 1 — Run the 7-Question Trust-Calibration Interview

Before writing any code or prompts, interview the domain builder one or two questions at a time (or load [`references/trust_interview_template.md`](references/trust_interview_template.md)) to lock down the exact trust boundaries:

1. **Workflow Family & Human Role:** What clinical/operational task are we supporting (Prior Auth readiness, Trial Pre-Screening, Pre-Op/Contrast Clearance, Referral Intake, Discharge Safety, Quality/Bundle Abstraction, CDI, or Deterministic Score/Guideline RAG), and who reviews each output?
2. **Error-Cost Asymmetry (`False-READY` vs. `False-MISSING`):** Which error causes more patient or operational harm — approving an incomplete/unsafe chart (`False-READY`), or routing a complete chart for quick staff review (`False-MISSING`)? *(Default: target `False-READY = 0%` via deterministic verbatim-span gating.)*
3. **Epistemic Negation & Exclusion Rules:** Which criteria are **clinical exclusions** (`must_be_absent`) where *"not mentioned"* (`not_documented`) is **not** proof of absence and requires an explicit pertinent negative (`absent_explicit`, e.g., *"denies contrast allergy"*)?
4. **Missing Workup vs. Clinical Failure (`absent_means`):** For each required criterion, if the chart explicitly says *"not performed today / no recent lab available"*, should that route to **`MISSING_REQUIRED_FACTS`** (`absent_means: "missing"`, e.g., missing physical exam or stale eGFR) or **`CRITERIA_NOT_MET`** (`absent_means: "fail"`, e.g., *"completed only 2 weeks of PT"* or *"declined therapy"*)?
5. **Real-Chart Noise & Contradictions:** What copy-forward traps, hedged phrasing (*"tried some PT a while back"*), stale date windows (*"eGFR from 9 months ago"*), or pending orders (*"echo ordered for Thursday"*) happen in real notes here? *(Every single one becomes a synthetic test case!)*
6. **Minimum Provenance Bar:** What must a clinician or coordinator see to verify a green check in <15 seconds? *(Verbatim chart substring(s) in `evidence_spans` + word-for-word `policy_quote` + `HITLGate` checklist.)*
7. **PHI Residency, Latency & Hardware:** Must PHI stay strictly local on a clinic workstation (`scripts/preflight.py --recommend`), or do they require institutional multi-user scale + HIPAA BAA (`Vertex AI VPC`)?

---

## 3. Step 2 — Select the Right MedGemma 2 Architecture

Map the builder's answers to the simplest pattern that satisfies their trust bar (see [`docs/clinical_patterns.md`](../../docs/clinical_patterns.md)):

| Builder Need | Recommended Repo Pattern | Starting File |
| :--- | :--- | :--- |
| Policy / checklist / readiness verification (Prior Auth, Pre-Op, Trials, Referrals, Discharge, Bundles, CDI) | **Split Neuro-Symbolic (`Extract-Cite-Abstain → Span Gate → Declarative Rules`)** | [`workflows/extract_verify.py`](../../workflows/extract_verify.py) |
| Clinical risk score arithmetic (`CHA2DS2-VASc`, `CURB-65`, `eGFR`) | **Typed Argument Extraction → Deterministic Python Calculator** | [`workflows/clinical_calc.py`](../../workflows/clinical_calc.py) |
| Institutional guideline Q&A | **Tool-Called Retrieval + Programmatic `[Source: ID]` Citation Gate** | [`workflows/guideline_rag.py`](../../workflows/guideline_rag.py) |
| Longitudinal EHR handoff | **Multi-Turn FHIR Read Tools + Resource-ID Provenance Gate** | [`workflows/ehr_summary.py`](../../workflows/ehr_summary.py) |
| Radiology / dermatology / pathology / fundus visual Q&A | **Multimodal E4B (`litert-lm` / `llama-server`) or 26B + `mmproj`** *(always `image_url` before `text`)* | [`benchmarks/bench_e4b.py`](../../benchmarks/bench_e4b.py) |

---

## 4. Step 3 — Scaffold the Declarative Rule Pack & Zero-PHI Ablation Fixtures

For Split Neuro-Symbolic workflows, author two lightweight JSON artifacts — **zero custom Python required**:

1. **Declarative Rule Pack** (`workflows/fixtures/checklists/<pack_id>.json`):
   - Define `pack_id`, `title`, `domain`, `soc_2018_codes`, `policy_source`, `non_diagnostic_notice`, and `criteria[]`.
   - For every criterion include:
     - `policy_quote`: verbatim policy/protocol clause
     - `extraction_question`: unambiguous fact question (never a policy decision question)
     - `expected_type`: `"boolean" | "number" | "string"`
     - `rule`: `{ operator, threshold?, allowed_values?, unit?, absent_means: "missing" | "fail" }`
2. **Paired Zero-PHI Synthetic Evaluation Suite** (`benchmarks/cases/<suite_id>.json`):
   - Create at least **5 canonical variants** per rule pack:
     1. `complete` → expected `READY`
     2. `single_missing` (one required fact silently ablated) → expected `MISSING_REQUIRED_FACTS`
     3. `pertinent_negative_fail` (explicit threshold failure or exclusion present) → expected `CRITERIA_NOT_MET`
     4. `conflicting` (copy-forward contradiction across two chart sections) → expected `CLINICIAN_REVIEW`
     5. `noisy_edge` (hedged/unquantified prose, stale lab outside window, or ordered/pending test) → expected `MISSING_REQUIRED_FACTS`

---

## 5. Step 4 — Verify Offline & Hand Off to Calibration

1. Validate the rule pack & fixture schema with `uv run pytest tests/test_extract_verify.py -v`.
2. Smoke-test one synthetic chart against a local MedGemma 2 endpoint (with `max_tokens >= 2048` and `NO_PROXY=127.0.0.1,localhost`):
   ```bash
   NO_PROXY=127.0.0.1,localhost uv run python workflows/extract_verify.py \
     --checklist workflows/fixtures/checklists/<pack_id>.json \
     --base-url http://127.0.0.1:8091/v1 \
     --model medgemma-2-26B-A4B-it-Q4_K_M.gguf
   ```
3. Immediately switch to the **[`medgemma-eval-calibrator`](../medgemma-eval-calibrator/SKILL.md)** skill to measure Routing Accuracy, Guesses on Incomplete, False-READY, Verbatim Span Grounding, and ECE — and use those numbers to decide whether rule/prompt refinement suffices or whether to climb the Adaptation Ladder.
