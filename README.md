# MedGemma 2 — Local Apple Silicon Starter, Benchmarks & Clinical Tool-Calling

A pragmatic, empirically verified starter repository for Google's [**MedGemma 2**](https://research.google/blog/introducing-medgemma-2-our-most-capable-open-model-for-health-ai-developers/) open health AI model family (built on **Gemma 4** with native chain-of-thought reasoning, structured tool calling, and source grounding).

> **Scope Boundary:** This repository is strictly scoped to **clinical AI workflows** (SOC-2018 `29-1000` Healthcare Diagnosing or Treating Practitioners — clinical text, medical imaging, deterministic clinical calculators, grounded guidelines, and FHIR/EHR summarization under clinician oversight). Preclinical cellular perturbation modeling lives in the sibling repository `cellgemma`.

---

## New to MedGemma 2? Choose Your Path

| Starting Point | Best For | Where to Go |
| :--- | :--- | :--- |
| **Environment Preflight** | Checking Hugging Face HAI-DEF gated access, unified memory headroom, and local runtimes (`litert-lm`, `llama-server`, `mlx-lm`, `LocalMgr`, `turbo-fieldfare`) | [`scripts/preflight.py`](scripts/preflight.py) |
| **Fastest Local First-Light (E4B)** | Running MedGemma 2 E4B in ~4–5 GB RAM via `litert-lm serve` (`>= 0.20.1`) or `LocalMgr` (`:4891`) with an OpenAI-compatible client | [`workflows/client.py`](workflows/client.py) · [`scripts/smoke_e4b.py`](scripts/smoke_e4b.py) |
| **26B MoE Local Feasibility (32 GB Mac)** | Evaluating whether `google/medgemma-2-26b-a4b-it` runs cleanly on 32 GB Apple Silicon via `turbo-fieldfare` (`.gturbo`), `mlx-lm`, or `llama-server` | [`benchmarks/feasibility_26b.py`](benchmarks/feasibility_26b.py) · [`feasibility_26b.md`](benchmarks/results/feasibility_26b.md) |
| **E4B Text + Medical Imaging Benchmarks** | Comparing latency, tok/s, peak RAM, and multimodal parity across `mlx-lm`, `llama-server`, `LocalMgr`, and `LiteRT-LM` | [`benchmarks/bench_e4b.py`](benchmarks/bench_e4b.py) · [`bench_e4b.md`](benchmarks/results/bench_e4b.md) |
| **Agentic Clinical Tool-Calling (SOC 29-1000)** | Clinician-in-the-loop prototypes: deterministic score calc, grounded guideline lookup, and synthetic FHIR EHR summarization | [`workflows/soc_mapping.md`](workflows/soc_mapping.md) · [`scripts/run_workflows.py`](scripts/run_workflows.py) |
| **Clinician & Developer Onboarding** | HAI-DEF terms, clinical safety guardrails, empirical M5 benchmarks, and local vs. Vertex AI tradeoffs (+ printable Typst PDF) | [`docs/onboarding.md`](docs/onboarding.md) · [`onboarding.pdf`](docs/onboarding.pdf) |
| **Portable Setup Agent Skill** | Guides AI coding harnesses through HAI-DEF preflight, runtime selection, launch recipes, and field gotchas | [`skills/medgemma-setup/SKILL.md`](skills/medgemma-setup/SKILL.md) |

---

## MedGemma 2 Model Variants

Reference specifications from the [official MedGemma 2 Get Started guide](https://developers.google.com/health-ai-developer-foundations/medgemma/get-started.md.txt):

| Variant | Precision / Format | Inference RAM | Recommended Hardware | Hugging Face / Ecosystem |
| :--- | :--- | :---: | :--- | :--- |
| **MedGemma 2 26B MoE** (4B active/token) | `bfloat16` (16-bit) | ~58 GB | 80 GB+ GPU (A100/H100) or quantized/streamed local Mac | [`google/medgemma-2-26b-a4b-it`](https://huggingface.co/google/medgemma-2-26b-a4b-it) |
| **MedGemma 2 E4B** | `bfloat16` (16-bit) | ~18 GB | 24 GB+ GPU (L4/4090) or 24 GB+ MacBook Pro | [`google/medgemma-2-e4b-it`](https://huggingface.co/google/medgemma-2-e4b-it) |
| **MedGemma 2 E4B (LiteRT-LM)** | 4/8-bit mixed (`.litertlm`) | ~4–5 GB | 12 GB+ mobile or desktop (CPU, GPU, Pixel TPU) | [`litert-community/medgemma-2-e4b-it-litert-lm`](https://huggingface.co/litert-community/medgemma-2-e4b-it-litert-lm) |

Ecosystem collections: [llama.cpp GGUF](https://huggingface.co/collections/ggml-org/medgemma-2) · [MLX](https://huggingface.co/collections/nativ-community/medgemma-2) · [Ollama](https://ollama.com/library/medgemma2) · [HAI-DEF Cookbook](https://github.com/Google-Health/cookbook) · [Google Health MedGemma GitHub](https://github.com/google-health/medgemma).

---

## Quickstart

### 1. Prerequisites
1. Accept the **Health AI Developer Foundations (HAI-DEF) Terms of Use** on Hugging Face for the MedGemma 2 repositories you plan to use, and authenticate locally:
   ```bash
   hf auth login
   ```
2. Install Python dependencies with `uv`:
   ```bash
   uv sync
   ```
3. Run the local environment, gated-access preflight, and hardware-aware runtime recommender:
   ```bash
   uv run python scripts/preflight.py --recommend --modality multimodal --need-tools
   ```

> **macOS Download Tip:** For large Hugging Face weight downloads (>5 GB), prefix with `HF_HUB_DISABLE_XET=1` to avoid signed `hf-xet` URL expiry mid-transfer.

### 2. Fastest On-Device Run (`LiteRT-LM`)
```bash
litert-lm run \
  --from-huggingface-repo=litert-community/medgemma-2-e4b-it-litert-lm \
  medgemma-2-e4b-it.litertlm \
  --backend=gpu \
  --prompt="Summarize key contraindications for metformin in chronic kidney disease."
```

Or expose a local OpenAI-compatible server (`litert-lm >= 0.20.1` required for Gemma 4 / MedGemma 2 Metal GPU ops) and run the first-light clinical text + tool-calling smoke test:
```bash
litert-lm serve --host 127.0.0.1 --port 9379
PYTHONPATH=. uv run python scripts/smoke_e4b.py
```

---

## Repository Layout

```text
medgemma/
├── pyproject.toml          # uv-managed Python environment
├── README.md               # Overview, model matrix, and quickstart
├── AGENTS.md               # Workspace guardrails and operational rules
├── scripts/
│   └── preflight.py        # HF gated-access + local runtime & RAM readiness check
├── benchmarks/
│   ├── cases/              # Synthetic clinical text prompts & de-identified imaging manifests
│   └── results/            # Saved JSON, CSV, and Markdown benchmark receipts
├── workflows/              # SOC 29-1000 agentic clinical tool-calling prototypes (HITL)
├── skills/medgemma-setup/  # Portable Agent Skill for local setup & runtime selection
└── docs/                   # Clinician/developer onboarding guide (.md, .typ, .pdf)
```

---

## Disclaimer & Terms of Use

- **HAI-DEF Terms of Use:** MedGemma 2 is governed by Google's Health AI Developer Foundations Terms of Use and Prohibited Use Policy.
- **Non-Diagnostic Research & Development Starting Point:** Outputs generated by MedGemma 2 are **not** intended to directly inform clinical diagnosis, patient management decisions, treatment recommendations, or any direct clinical practice applications (including mental and behavioral health) without appropriate validation, adaptation, and regulatory review. All outputs must be treated as preliminary and independently verified by qualified clinicians.
- **No Real PHI:** Never commit real Protected Health Information (PHI) or patient-identifiable data to this repository. Use only synthetic or publicly de-identified fixtures.
