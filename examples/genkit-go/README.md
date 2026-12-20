# Genkit Go Local Clinical Agent (`MedGemma 2`)

A self-contained **Firebase Genkit Go** (`v1.14.0`) clinical AI agent backed by **local MedGemma 2** (`26B-A4B MoE` or `E4B`) over an OpenAI-compatible endpoint (`llama-server`, `litert-lm serve`, or `LocalMgr`) — zero cloud API keys, zero real PHI, and an explicit clinician-in-the-loop (HITL) verification gate.

## What It Demonstrates
- **Local-First `compat_oai` Plugin:** Connects to `MEDGEMMA_BASE_URL` (default `http://127.0.0.1:8091/v1`) with loopback proxy bypass and `max_tokens = 1024` so Gemma 4 `<|channel>thought` reasoning completes cleanly.
- **5 Strongly Typed Go Clinical Tools** (reusing the repo's shared synthetic fixtures in `../../workflows/fixtures/`):
  - `get_synthetic_fhir_bundle` — 12-resource synthetic FHIR R4 bundle (zero real PHI)
  - `calculate_ckd_epi_egfr` — 2021 race-free CKD-EPI eGFR
  - `calculate_curb65` — CURB-65 pneumonia severity score
  - `calculate_cha2ds2_vasc` — CHA2DS2-VASc AFib stroke risk score
  - `search_clinical_guidelines` — local guideline lookup with `[Source: <source_id>]` citation tags
- **Multi-Tool `clinicalTriageFlow` + `HITLGate`:** Autonomously reads the synthetic FHIR bundle, cross-checks eGFR via `calculate_ckd_epi_egfr`, cites `KDIGO-CKD-2024-METFORMIN`, flags Metformin `2000 mg/day` at eGFR `36.5–38`, and attaches a mandatory clinician sign-off checklist.
- **Declarative Split Verification `checklistVerifyFlow` (`medgemma-p4f.2`):** Loads the exact same shared JSON checklists (`../../workflows/fixtures/checklists/*.json` — Prior Auth MRI, Pre-Op Contrast, HFpEF Trial Pre-Screening), runs grounded MedGemma 2 extraction, and applies Go deterministic multi-span verification, dual-span conflict promotion (`supporting_spans` + `contradicting_spans` → `CLINICIAN_REVIEW`), and `max_age_days` temporal staleness rejection with visual tracing in Genkit Dev UI.

---

## Quickstart (`Makefile` Journey)

From the repository root:

```bash
# 1. Start local MedGemma 2 26B Q4_K_M on :8091 (or `make start-e4b` on :9379)
make start-26b

# 2. Run the Genkit Go clinical agent one-shot from CLI
cd examples/genkit-go
go run . -run "Review the synthetic FHIR bundle, look up the metformin CKD guideline (cite [Source: <source_id>]), and flag any renal dosing safety items for clinician review."

# 3. Stop only the repo-managed local server when finished
cd ../..
make stop
```

Or launch the **Genkit Developer UI** for visual trace inspection of every reasoning turn and tool call (automatically wired to whichever server `make start-26b` or `make start-e4b` launched):

```bash
make genkit-ui
```

---

## Sample Prompts Gallery

Once `make start-26b` (or `make start-e4b`) is running, try any of these four prompts from the repo root using `make genkit-demo PROMPT="..."`:

### 1. FHIR → Renal Safety Cross-Check *(default)*
Exercises `get_synthetic_fhir_bundle` → `calculate_ckd_epi_egfr` → `search_clinical_guidelines` (`KDIGO-CKD-2024-METFORMIN`), verifying that MedGemma 2 recomputes eGFR (`36.5`) from creatinine (`1.48 mg/dL`) and flags Metformin `2000 mg/day` against the `30–44` threshold.
```bash
make genkit-demo
```

### 2. FHIR → Anticoagulation Audit *(date math + cross-resource reasoning)*
Exercises deriving age (`76`) from `birthDate: 1950-04-12` and comorbidities from FHIR conditions → `calculate_cha2ds2_vasc` (`score = 5`) → `AHA-ACC-AFIB-2023-ANTICOAG` → reconciling against active `Apixaban 5 mg PO BID`.
```bash
make genkit-demo PROMPT="Read the synthetic FHIR bundle, compute the patient's CHA2DS2-VASc stroke risk score using the calculator tool, look up the local atrial fibrillation anticoagulation guideline (cite [Source: <source_id>]), and assess whether current Apixaban therapy aligns with the risk tier for clinician review."
```

### 3. Acute ED Triage Vignette *(free-text extraction → deterministic score + disposition)*
Exercises unstructured clinical vignette extraction (without FHIR) → `calculate_curb65` (`score = 3`, severe) → `IDSA-ATS-CAP-2019-CURB65` inpatient/ICU triage guidance.
```bash
make genkit-demo PROMPT="Synthetic ED vignette: A 72-year-old male presents with community-acquired pneumonia, alert and oriented (no confusion), BUN 24 mg/dL, respiratory rate 32/min, BP 110/68 mmHg. Compute his CURB-65 score, look up the CAP severity guideline (cite [Source: <source_id>]), and summarize disposition considerations for clinician review."
```

### 4. Out-of-Corpus Abstention & Anti-Hallucination Check *(clinical safety stress test)*
Exercises honest abstention when `search_clinical_guidelines` returns `[]` — verifying MedGemma 2 states the guideline is absent rather than fabricating a `[Source: ...]` ID.
```bash
make genkit-demo PROMPT="Search our local clinical guidelines for pediatric asthma step-up therapy and cite [Source: <source_id>]. If no matching institutional guideline is returned, state clearly that it is absent from the local corpus rather than fabricating a citation."
```

### 5. Declarative Split Verification (`checklistVerifyFlow`)
Loads `../../workflows/fixtures/checklists/preop_iv_contrast.json` and runs grounded extraction + Go deterministic span gating, dual-span conflict promotion, and 30-day recency verification (defaults to a synthetic copy-forward allergy conflict chart -> `CLINICIAN_REVIEW`):
```bash
cd examples/genkit-go
# On llama-server 26B Q4_K_M, pair -json-schema + -no-thinking (22.7s mean, 3.1x fewer tokens):
go run . -verify-pack preop_iv_contrast_v1 -json-schema -no-thinking
```
*(Or set `MEDGEMMA_JSON_SCHEMA=1 MEDGEMMA_NO_THINKING=1` and inspect `checklistVerifyFlow` visually in Genkit Developer UI via `make genkit-ui`!)*

---

## Run Unit Tests

```bash
cd examples/genkit-go
go test -v ./...
go vet ./...
```

## Switching to Vertex AI Model Garden
To move the exact same `clinicalTriageFlow` from local Apple Silicon to a HIPAA-eligible institutional VPC, swap the `compat_oai.OpenAICompatible` plugin in [`main.go`](main.go) for Genkit Go's Vertex AI plugin pointing at your deployed MedGemma 2 Model Garden endpoint.
