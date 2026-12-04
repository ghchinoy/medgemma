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

Or launch the **Genkit Developer UI** for visual trace inspection of every reasoning turn and tool call:

```bash
cd examples/genkit-go
npx genkit-cli start -- go run .
```

## Run Unit Tests

```bash
cd examples/genkit-go
go test -v ./...
go vet ./...
```

## Switching to Vertex AI Model Garden
To move the exact same `clinicalTriageFlow` from local Apple Silicon to a HIPAA-eligible institutional VPC, swap the `compat_oai.OpenAICompatible` plugin in [`main.go`](main.go) for Genkit Go's Vertex AI plugin pointing at your deployed MedGemma 2 Model Garden endpoint.
