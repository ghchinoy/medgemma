# Local-to-Institutional Clinical AI Governance Checklist

> **Non-Diagnostic Research Framing (HAI-DEF · SOC-2018 `29-1000`):** This checklist bridges **clinician-builders**, **hospital ML technologists**, and **CMIO / IRB / AI Governance committees** moving a MedGemma 2 prototype from local Apple Silicon exploration toward a formal institutional pilot. It is an engineering and governance readiness guide — not legal, regulatory, or medical advice.

---

## 1. Quick Mapping: Committee Question → Repo Artifact

Every item below maps a standard hospital AI governance or IRB review question directly to deterministic, auditable artifacts already built into this repository:

| Governance Question | Repo Control / Evidence Artifact | Verification Gate |
| :--- | :--- | :--- |
| **1. Intended Use & Scope Boundary** *(Is this autonomous diagnosis or clinician support?)* | HAI-DEF non-diagnostic notices + explicit SOC-2018 `29-1000` mapping in [`workflows/soc_mapping.md`](../workflows/soc_mapping.md) and [`docs/clinical_patterns.md`](clinical_patterns.md) | Every workflow wraps outputs in `HITLGate` (`requires_clinician_signoff: true`); zero automated order or claim execution. |
| **2. Hallucination & Citation Provenance** *(How do we stop invented clinical facts or citations?)* | Split neuro-symbolic architecture in [`workflows/extract_verify.py`](../workflows/extract_verify.py) + programmatic citation gate in [`workflows/guideline_rag.py`](../workflows/guideline_rag.py) | Verbatim-span verifier checks every cited `evidence_span` literally appears in the source chart (`0%` False-READY, `100%` span grounding on Stress v1); ungrounded spans downgrade to `not_documented`. |
| **3. Incomplete, Stale & Conflicting Charts** *(What happens on messy copy-forward EHR notes?)* | 4-state epistemic schema (`present`, `absent_explicit`, `not_documented`, `conflicting`), dual-span conflict promotion, and `max_age_days` temporal recency checks (`extract_verify v1.2`) | Incomplete or pending charts abstain (`MISSING_REQUIRED_FACTS`); conflicting sections always route to `CLINICIAN_REVIEW` with both conflicting verbatim quotes preserved. |
| **4. Calibration, Quantization & Model Sizing** *(Can we trust model confidence scores or small quantized models?)* | [`benchmarks/eval_abstention.py`](../benchmarks/eval_abstention.py), [`benchmarks/eval_stats.py`](../benchmarks/eval_stats.py), [`scripts/audit_receipts.py`](../scripts/audit_receipts.py), [`benchmarks/results/quant_drift/quant_drift_matrix.md`](../benchmarks/results/quant_drift/quant_drift_matrix.md), and [`benchmarks/results/adaptation_ladder.md`](../benchmarks/results/adaptation_ladder.md) | Raw LLM confidence (`1.00` even on misses) is **never** used as an approval gate; 8-arm drift audit (`medgemma-wbd`) proved `ZERO_DRIFT` from `Q4_K_M` → `BF16`/`Q6_K` under v1.2 verification while showing E4B's out-of-corpus refusal miss (`0/1`) persists in lossless `BF16` (requiring 26B MoE or deterministic citation gates). |
| **5. Clinician Auditability** *(Can a busy clinician verify an AI check in <15 seconds?)* | Offline, self-contained HTML clinician audit reports (`extract_verify.py`) + Genkit Dev UI visual trace ([`examples/genkit-go/README.md`](../examples/genkit-go/README.md)) | Side-by-side chart highlights, verbatim policy clauses, deterministic calculator inputs/outputs, and explicit clinician sign-off checklist. |
| **6. Privacy, PHI & Deployment Graduation** *(When do we move from a MacBook to institutional cloud?)* | Zero-PHI synthetic fixtures (`workflows/fixtures/`), automated CI hygiene gate ([`.github/workflows/ci.yml`](../.github/workflows/ci.yml)), and Local vs. Vertex AI comparison ([`docs/onboarding.md`](onboarding.md#4-local-apple-silicon-vs-vertex-ai-gemini-platform-tradeoffs)) | Local workstations are for **synthetic/de-identified prototyping & offline edge experiments**; real PHI requires institutional VPC, IAM, CMEK, audit logging, and HIPAA BAA (e.g., Vertex AI Model Garden `bfloat16` or approved on-prem enclave). |

---

## 2. Stage-Gate Checklist Before Institutional Pilot

### Gate A — Pre-Development (Clinician-Builder + Domain Owner)
- [ ] Complete the **7-Question Trust-Calibration Interview** ([`skills/medgemma-clinical-builder/SKILL.md`](../skills/medgemma-clinical-builder/SKILL.md)) documenting error-cost asymmetry (`False-READY` vs. `False-MISSING`), negation rules, and HITL routing owners.
- [ ] Author declarative policy rules as versioned JSON checklists (`workflows/fixtures/checklists/`) rather than burying clinical logic inside prompt prose.
- [ ] Build a **zero-PHI synthetic validation suite** including at least: (a) complete qualifying charts, (b) incomplete/pending-test charts, (c) explicit pertinent negatives, (d) stale labs (`max_age_days`), and (e) copy-forward contradictions (`conflicting`).

### Gate B — Engineering & Calibration (ML Technologist)
- [ ] Run offline CI ([`.github/workflows/ci.yml`](../.github/workflows/ci.yml)): `pytest`, `go test -race`, `ruff check`, JSON schema validity, and zero-PHI / zero-token / zero-personal-path hygiene.
- [ ] Run [`benchmarks/eval_abstention.py`](../benchmarks/eval_abstention.py) and verify **`False-READY = 0%`** and **`100%` verbatim span grounding** before escalating up the **Adaptation Ladder** ([`skills/medgemma-eval-calibrator/SKILL.md`](../skills/medgemma-eval-calibrator/SKILL.md)) to local LoRA or cloud fine-tuning.
- [ ] Enforce verified Gemma 4 / MedGemma 2 API invariants: `max_tokens >= 1024` (text) / `>= 2048` (26B/tools/structured JSON) / `>= 3072` (multimodal structured JSON), `llama-server --jinja --reasoning off --reasoning-budget 0` for non-thinking GGUF JSON extraction, `image_url` before `text`, `"name"` on Turn 2 `role: "tool"` messages, and deterministic arithmetic via code tools.
- [ ] Document quantization precision (`4-bit` vs. `8-bit` vs. `bfloat16`), run [`benchmarks/eval_quant_drift.py`](../benchmarks/eval_quant_drift.py) and [`scripts/audit_receipts.py`](../scripts/audit_receipts.py) (`data-hygiene` / `receipts` / `sft-gate`), and verify parity on institutional evaluation sets before production cutover.

### Gate C — Institutional Review & Shadow Deployment (CMIO / IRB / InfoSec)
- [ ] Confirm **HAI-DEF Terms of Use** compliance and institutional legal/regulatory classification (non-diagnostic decision support vs. SaMD boundary).
- [ ] Move real PHI workloads out of local developer laptops into an approved **HIPAA BAA-eligible environment** (e.g., Google Cloud Vertex AI inside an institutional VPC with CMEK & Cloud Audit Logs, or a vetted hospital on-prem enclave).
- [ ] Execute a **silent shadow-mode pilot** on de-identified or IRB-approved retrospective charts, auditing clinician disagreement rates, review time, and subgroup bias before any live workflow integration.
- [ ] Establish ongoing **post-deployment drift monitoring** (re-running frozen synthetic + institutional golden suites on every model, runtime, prompt, or policy JSON update).

---

## 3. HAI-DEF Builder UI Copy & Framing Checklist

When building clinician-facing desktop or web interfaces around MedGemma 2—especially when iterating with AI design tools or rapid UI mockups—apply these five framing rules before shipping:

1. **Plain Status Naming:** Prefer clear clinician-facing status labels (`MedGemma 2 Ready`, `Loading MedGemma 2…`, `MedGemma 2 Active`) rather than ML-engineering jargon such as *"model weights ready"*.
2. **Non-Diagnostic & Provenance Framing:** Frame all UI badges, subtitles, and exports strictly around *chart completeness*, *verbatim quote provenance*, and *readiness verification*—never *"diagnostic indicators"*, *"clinical diagnosis"*, or *"autonomous coverage/clinical decisions"*.
3. **Human-Readable Sign-Off Headers:** Display actionable **Clinician Sign-Off** (or **Clinician Verification Checklist**) headers in visible UI chrome, reserving `HITLGate` for internal JSON schemas and engineering docs.
4. **Scrub AI-Generated Design Copy:** Explicitly audit AI-generated design specs, wireframes, and marketing/onboarding mockups for unintended diagnostic claims or exaggerated accuracy language before implementing them in code.
5. **Canonical HAI-DEF Attribution:** Include the standard Google Health AI Developer Foundations Terms of Use notice and link ([`https://developers.google.com/health-ai-developer-foundations/terms`](https://developers.google.com/health-ai-developer-foundations/terms)) in application About, Privacy, and export-footer views.

---

## 4. Related Companion Repositories
- **Clinician EHR / FHIR R4 Workbench (`caduceus`):** Open-EMR integration using Medplum FHIR R4 where AI-drafted `ClinicalImpression`, `DocumentReference`, and `DetectedIssue` resources remain in `preliminary` / `in-progress` status until promoted by a clinician.
- **Preclinical Cellular Perturbation (`cellgemma`):** Strictly separated `SOC-2018 19-1000` life-sciences workbench (never mix preclinical perturbation weights or prompts into clinical `29-1000` workflows).
