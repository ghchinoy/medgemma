# HAI-DEF Non-Diagnostic Boundaries, `SOC-2018 29-1000` Scope & Local-to-Institutional Trust

> **Plain-Language Governance Explainer:** This document explains *why* this repository enforces strict non-diagnostic framing, occupational scope boundaries (`SOC-2018 29-1000`), clinician-in-the-loop (`HITLGate`) accountability, zero-PHI synthetic prototyping, and staged graduation from local Apple Silicon workstations to HIPAA-eligible institutional cloud deployments. It is an engineering and governance orientation for clinicians, builders, and CMIO/IRB reviewers — not legal, regulatory, or medical advice.

---

## 1. What HAI-DEF Non-Diagnostic Framing Means in Practice

MedGemma 2 is an open clinical foundation model governed by Google's [**Health AI Developer Foundations (HAI-DEF) Terms of Use**](https://developers.google.com/health-ai-developer-foundations/terms) and Prohibited Use Policy. In plain language, HAI-DEF establishes a clear starting boundary:

- **Preliminary research starting point, not an autonomous clinician:** Out-of-the-box model outputs are *not* intended to directly inform clinical diagnosis, patient management, treatment recommendations, coverage determinations, or behavioral health care without institutional validation, domain adaptation, regulatory review, and independent clinician verification.
- **Decision-support readiness vs. SaMD boundary:** Positioning a workflow around *pre-submission chart completeness*, *verbatim evidence provenance*, and *structured documentation verification* keeps the system on the lower-risk clinician-support side of the line — while leaving formal legal and regulatory classification (clinical decision support vs. Software as a Medical Device) to each institution's CMIO, IRB, and legal counsel.

Crucially, HAI-DEF framing is not just a legal disclaimer buried in a README. It shapes every clinician-facing interface built on top of MedGemma 2 ([`docs/governance_checklist.md`](../governance_checklist.md)):

1. **Plain status naming:** Use clear operational labels (`MedGemma 2 Ready`, `MedGemma 2 Active`) rather than ML jargon (*"model weights ready"*).
2. **Provenance framing, never diagnostic claims:** Label badges and exports around *chart completeness* and *verbatim quote provenance* — never *"diagnostic indicators"* or *"automated coverage approval"*.
3. **Human-readable sign-off chrome:** Surface actionable **Clinician Sign-Off** or **Clinician Verification Checklist** headers in visible UIs, reserving `HITLGate` for internal JSON schemas and engineering docs.
4. **Scrub AI-generated design copy:** Audit wireframes and rapid UI mockups for unintended diagnostic claims or exaggerated accuracy language before writing code.
5. **Canonical attribution:** Preserve the HAI-DEF Terms of Use link in application About, Privacy, and export-footer views.

---

## 2. Why We Enforce a Strict `SOC-2018 29-1000` vs. `19-1000` Scope Boundary

Clinical AI repositories frequently drift when teams mix bedside practitioner workflows with preclinical biology experiments. We anchor this repository's scope to the U.S. Standard Occupational Classification (**SOC-2018**) taxonomy ([`workflows/soc_mapping.md`](../../workflows/soc_mapping.md)):

| Dimension | `medgemma` (This Repository) | `cellgemma` (Sibling Repository) |
| :--- | :--- | :--- |
| **SOC-2018 Major Group** | **`29-1000` Healthcare Diagnosing or Treating Practitioners** (e.g., `29-1212` Cardiology, `29-1214` Emergency Medicine, `29-1215` Family Medicine, `29-1216` Internal Medicine, `29-1224` Radiology, `29-1141` Registered Nurses, `29-1051` Pharmacists) | **`19-1000` Life, Physical, and Social Science Occupations** (`19-1021` Biochemists/Biophysicists, `19-1042` Medical Scientists) |
| **Workflow Domain** | Clinical readiness, pre-procedural clearance, trial pre-screening, referral intake, discharge audits, quality-bundle abstraction, CDI, deterministic scoring, guideline lookup, FHIR R4 summarization | Preclinical single-cell RNA-seq (`.h5ad`), drug/CRISPR perturbation screens, differentially expressed gene (DEG) prediction |
| **Oversight & Validation Gate** | **Clinician-in-the-Loop (`HITLGate`)** verification under HAI-DEF non-diagnostic framing | Wet-lab experimental validation; *in silico* research hypotheses only |

**Why keep these two worlds strictly separated?** Because they carry completely different evidence standards, data-governance regimes, and failure modes. A preclinical perturbation model generates wet-lab hypotheses where false positives cost bench time; a clinical `29-1000` workflow touches care delivery, where a `False-READY` approval or a missed copy-forward allergy conflict directly affects patient safety and clinical operations. Separating `29-1000` from `19-1000` keeps prompts, weights, evaluation gates, and governance checklists unambiguous for hospital reviewers.

Within `SOC-2018 29-1000`, all seven workflow families documented in [`docs/clinical_patterns.md`](../clinical_patterns.md) (prior authorization readiness, pre-procedural imaging clearance, clinical trial pre-screening, specialty referral intake, discharge safety audits, quality-measure abstraction, and clinical documentation integrity) share one uniform safety skeleton: **Extract-Cite-Abstain → Deterministic Checker → HITL Gate**.

---

## 3. `HITLGate` Accountability & the 15-Second Verification Standard

"Human-in-the-loop" fails in practice when an AI dumps three paragraphs of fluent prose onto a busy clinician, creating automation bias and rubber-stamping. In this repository, `HITLGate` (`requires_clinician_signoff: true`) is designed around a **15-second falsifiability standard** — a clinician or coordinator should be able to verify *why* a check passed or failed in seconds without re-reading an entire chart:

- **Deterministic arithmetic via code tools ([`workflows/clinical_calc.py`](../../workflows/clinical_calc.py)):** MedGemma 2 extracts typed clinical arguments, while audited deterministic Python/Go code computes `CHA2DS2-VASc`, `CURB-65`, and `CKD-EPI 2021 eGFR` — eliminating free-text LLM math errors.
- **Programmatic citation verification ([`workflows/guideline_rag.py`](../../workflows/guideline_rag.py)):** Every guideline claim must cite `[Source: <id>]`, and deterministic code rejects any cited ID not present in the retrieved passages.
- **FHIR R4 provenance & cross-source contradiction checks ([`workflows/ehr_summary.py`](../../workflows/ehr_summary.py), [`workflows/hybrid_fhir_verify.py`](../../workflows/hybrid_fhir_verify.py)):** Structured labs, dates, and medications are verified deterministically against FHIR resource IDs (`Patient/...`, `Observation/...`), while narrative notes are checked for contradictions against structured records.
- **Role-mapped 4-way triage & offline HTML audits ([`workflows/extract_verify.py`](../../workflows/extract_verify.py), [`workflows/report_html.py`](../../workflows/report_html.py)):** Every checklist run routes to an explicit human owner — `READY` (ready for clinician/staff final sign-off), `MISSING_REQUIRED_FACTS` (coordinator or MA requests missing documentation), `CRITERIA_NOT_MET` (explicitly documented exclusion or unmet threshold with verbatim quote), or `CLINICIAN_REVIEW` (copy-forward contradiction displaying *both* conflicting verbatim quotes side by side).

---

## 4. Zero-PHI Synthetic Prototyping & Public De-Identified Benchmarks

Developer laptops and CI pipelines are **never** the right place for real Protected Health Information (PHI). Every development, testing, and benchmarking workflow in this repository enforces a **zero-PHI boundary**:

- **Paired synthetic clinical vignettes (`workflows/fixtures/`):** For each clinical policy, builders author paired synthetic charts — a complete qualifying chart, single- and double-missing fact ablations, explicit pertinent-negative failures, stale-lab (`max_age_days`) cases, pending-order cases, and copy-forward contradictions — testing abstention and conflict handling without touching real patient records.
- **Synthetic FHIR R4 bundles & publicly licensed de-identified imaging:** EHR handoff tests use synthetic FHIR R4 JSON fixtures, and multimodal imaging benchmarks use exclusively CC0 or CC BY-SA 4.0 de-identified medical images.
- **Public Domain / MIT de-identified clinical benchmarks:** Larger statistical evaluations bridge to Public Domain NIH `ncbi/TrialGPT-Criterion-Annotations` and MIT-licensed `qiaojin/PubMedQA` (with raw caches gitignored locally and only sanitized SHA-256 split manifests and JSON/CSV/Markdown receipts committed).
- **Automated hygiene enforcement:** Pre-commit and CI checks scan for leaked tokens (`hf_...`), personal home paths, and real PHI before any change lands.

---

## 5. Local Apple Silicon vs. HIPAA-Eligible Institutional Cloud (Vertex AI)

A recurring question from CMIO and InfoSec reviewers is: *When does local Apple Silicon make sense, and when must a workload graduate to institutional cloud?* The two environments serve distinct, complementary stages of the clinical AI lifecycle ([`docs/onboarding.md`](../onboarding.md), [`docs/governance_checklist.md`](../governance_checklist.md)):

| Dimension | Local Apple Silicon (`litert-lm`, `llama-server`, `mlx-lm`, `turbo-fieldfare`, `LocalMgr`) | Institutional Cloud (Google Cloud Vertex AI Model Garden in VPC) |
| :--- | :--- | :--- |
| **Primary Role** | Zero-PHI prototyping, offline edge research, single-user interactive testing, `$0` marginal inference cost | Institutional pilots and production workloads handling real PHI under multi-user SLAs |
| **Privacy & Compliance** | Data never leaves the workstation, but device encryption, access control, and audit logging are developer-managed | Runs inside an institutional **VPC** with Cloud IAM, CMEK, Cloud Audit Logs, and **HIPAA BAA** eligibility |
| **Precision & Fidelity** | 4-bit / 8-bit quantization on 8–32 GB Macs (`ZERO_DRIFT` verified under Extract-Verify v1.2 in [`quant_drift_matrix.md`](../../benchmarks/results/quant_drift/quant_drift_matrix.md)) | Native uncompressed **`bfloat16`** on A100/H100/L4 GPUs; reference baseline for institutional fine-tuning |
| **Scale & Concurrency** | Single-user interactive (`31–45 tok/s` on 32 GB M5; `1–2` concurrent users max) | Auto-scaling HTTPS endpoints and high-throughput batch prediction jobs |

### The Three-Gate Graduation Path
Moving a MedGemma 2 workflow from a MacBook prototype to a hospital pilot follows three explicit stage gates ([`docs/governance_checklist.md`](../governance_checklist.md)):

1. **Gate A — Pre-Development (Clinician-Builder + Domain Owner):** Complete the 7-Question Trust-Calibration Interview ([`docs/clinical_patterns.md`](../clinical_patterns.md)), codify policy rules as versioned JSON checklists rather than prose prompts, and build a zero-PHI synthetic validation suite covering incomplete, stale, and conflicting charts.
2. **Gate B — Engineering & Calibration (ML Technologist):** Pass offline CI (`pytest`, `go test -race`, `ruff`, hygiene checks), verify `0%` `False-READY` and `100%` verbatim span grounding, climb the Adaptation Ladder honestly with deterministic `MPQ-1` and `sft-gate` auditing, and document quantization vs. reference precision parity.
3. **Gate C — Institutional Review & Shadow Pilot (CMIO / IRB / InfoSec):** Confirm HAI-DEF Terms compliance and regulatory classification, move real PHI into a HIPAA BAA-eligible VPC (or vetted hospital on-prem enclave), execute a **silent shadow-mode pilot** on IRB-approved or de-identified retrospective charts measuring clinician disagreement and review time, and establish ongoing post-deployment drift monitoring whenever models, runtimes, prompts, or policy JSON files change.

---

## Further Reading

- Architecture deep dive: [Why Split Neuro-Symbolic Extract-Verify Beats End-to-End Clinical Prompting](why_split_extract_verify.md)
- Statistical calibration & auditing: [The 6-Rung Adaptation Ladder, `MPQ-1` Leakage & Zero-LLM Auditing](adaptation_ladder_and_honest_auditing.md)
- Actionable committee checklist: [`docs/governance_checklist.md`](../governance_checklist.md)
- Hardware & platform tradeoffs: [`docs/onboarding.md`](../onboarding.md)
- Occupational taxonomy mapping: [`workflows/soc_mapping.md`](../../workflows/soc_mapping.md)
