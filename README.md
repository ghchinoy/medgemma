# MedGemma 2 — Local Apple Silicon Starter, Benchmarks & Clinical Specializer

Run, benchmark, and specialize Google's [**MedGemma 2**](https://research.google/blog/introducing-medgemma-2-our-most-capable-open-model-for-health-ai-developers/) (`E4B` multimodal and `26B-A4B MoE`) locally on Apple Silicon for clinician-in-the-loop (HITL) clinical AI workflows (`SOC-2018 29-1000`). Includes a RAM-aware runtime recommender, live Apple M5 benchmarks, declarative Extract-Verify clinical checklists, a graduated Genkit Go Specializer ([`specializer/`](specializer/)), and five portable Agent Skills.

[![CI](https://github.com/ghchinoy/medgemma/actions/workflows/ci.yml/badge.svg)](https://github.com/ghchinoy/medgemma/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![Go 1.24+](https://img.shields.io/badge/Go-1.24%2B-00ADD8?logo=go&logoColor=white)
![Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-M--Series-000000?logo=apple&logoColor=white)
![HAI-DEF Terms](https://img.shields.io/badge/Model%20Terms-HAI--DEF-0f4c5c)
[![License](https://img.shields.io/badge/License-Apache%202.0-2ea44f)](LICENSE)
[![Open in Antigravity](https://img.shields.io/badge/Open%20in-Antigravity-0f4c5c)](https://ghchinoy.github.io/open-in-antigravity/?prompt=Follow+skills%2Fmedgemma-setup%2FSKILL.md%2C+run+uv+run+python+scripts%2Fpreflight.py+--recommend+--modality+multimodal+--need-tools%2C+and+guide+me+through+local+MedGemma+2+serving.&context=https%3A%2F%2Fgithub.com%2Fghchinoy%2Fmedgemma&heading=Launch+MedGemma+2+Setup+Skill)

## Table of Contents

- [Installation](#installation)
- [Usage](#usage)
- [Choose a Runtime & Headline Benchmarks](#choose-a-runtime--headline-benchmarks)
- [Project Map](#project-map)
- [Local Development Setup](#local-development-setup)
- [Deployment & Publishing](#deployment--publishing)
- [Troubleshooting](#troubleshooting)
- [Contributing](#contributing)
- [License & Clinical Disclaimer](#license--clinical-disclaimer)

---

## Installation

### Prerequisites
- **macOS on Apple Silicon** (M1–M5, 8–128 GB unified RAM)
- **Python 3.11+** and [`uv`](https://docs.astral.sh/uv/)
- **Go 1.24+** *(optional — required for [`specializer/`](specializer/) and [`examples/genkit-go/`](examples/genkit-go/))*
- A **Hugging Face account** with accepted **HAI-DEF Terms of Use** for [`google/medgemma-2-E4B-it`](https://huggingface.co/google/medgemma-2-E4B-it), [`google/medgemma-2-26B-A4B-it`](https://huggingface.co/google/medgemma-2-26B-A4B-it), [`litert-community/medgemma-2-e4b-it-litert-lm`](https://huggingface.co/litert-community/medgemma-2-e4b-it-litert-lm), and/or [`ggml-org/medgemma-2-E4B-it-GGUF`](https://huggingface.co/ggml-org/medgemma-2-E4B-it-GGUF) / [`ggml-org/medgemma-2-26B-A4B-it-GGUF`](https://huggingface.co/ggml-org/medgemma-2-26B-A4B-it-GGUF)

### Clone & Install Dependencies

```bash
git clone https://github.com/ghchinoy/medgemma.git
cd medgemma
uv sync
hf auth login
```

Install at least one local inference runtime (`litert-lm >= 0.20.1` is the fastest low-RAM starter; `llama.cpp` adds OpenAI-compatible `--jinja` tool calling and multimodal `mmproj`):

```bash
uv tool install --upgrade litert-lm   # >= 0.20.1 required for Gemma 4 Metal GPU (~3.2 GB RAM)
brew install llama.cpp                # optional: llama-server for GGUF + mmproj + GBNF JSON
uv tool install mlx-lm                # optional: fastest 26B MoE text decode & local LoRA
```

---

## Usage

### 1. Probe Your Mac & Get a Calibrated Runtime Recommendation

```bash
uv run python scripts/preflight.py --recommend --modality multimodal --need-tools
```

Checks unified RAM, live `memory_pressure -Q`, Hugging Face gated access, and installed runtimes, then prints a `GO`/`WARN`/`NO-GO` primary and fallback launch command:

```text
System: Apple M5 · 32 GiB Unified RAM · memory_pressure: 68% free (NORMAL)
Recommended [GO]: llama-server · medgemma-2-26B-A4B-it-Q4_K_M.gguf (17.2 GB peak, 31.5 tok/s, Tools+Vision)
Fallback    [GO]: litert-lm serve · medgemma-2-e4b-it-litert-lm (3.2 GB peak, 15.7 tok/s, 4/4 Imaging)
```

### 2. Start Local MedGemma 2 & Run Clinical Samples

```bash
make start-e4b          # Start E4B via litert-lm serve (:9379, ~3.2 GB RAM)
# or: make start-26b    # Start 26B MoE via llama-server (:8091, --jinja, 31.5 tok/s)

make status             # Verify active PID, /v1/models health, and memory_pressure
make smoke              # Clinical text + CHA2DS2-VASc tool-calling round-trip
make workflows          # 3 SOC-2018 29-1000 HITL workflows (CURB-65, KDIGO RAG, FHIR)
make genkit-demo        # Genkit Go local clinical agent (FHIR + eGFR + KDIGO)
make stop               # Stop only the repo-managed server PID
```

Run `make help` to see all targets (`pull-e4b`, `pull-26b`, `bench-e4b`, `bench-26b`, `genkit-ui`, `test`, `lint`).

### 3. Run a Split Extract-Verify Clinical Checklist with Offline HTML Audit

```bash
NO_PROXY=127.0.0.1,localhost uv run python workflows/extract_verify.py \
  --checklist workflows/fixtures/checklists/prior_auth_lumbar_mri.json \
  --json-schema --no-thinking --html-report .run/prior_auth_audit.html
```

Extracts clinical facts with verbatim source spans, verifies them deterministically against quoted policy rules, and writes a `<15s` offline clinician sign-off HTML report (`0%` False-READY on synthetic stress suites).

### 4. Optional: One-Click Guided Setup in Google Antigravity

- **Web Launcher:** [**Open MedGemma 2 Setup in Antigravity →**](https://ghchinoy.github.io/open-in-antigravity/?prompt=Follow+skills%2Fmedgemma-setup%2FSKILL.md%2C+run+uv+run+python+scripts%2Fpreflight.py+--recommend+--modality+multimodal+--need-tools%2C+and+guide+me+through+local+MedGemma+2+serving.&context=https%3A%2F%2Fgithub.com%2Fghchinoy%2Fmedgemma&heading=Launch+MedGemma+2+Setup+Skill)
- **CLI (`agy`):**
  ```bash
  agy "Clone https://github.com/ghchinoy/medgemma, follow skills/medgemma-setup/SKILL.md, run uv run python scripts/preflight.py --recommend --modality multimodal --need-tools, and guide me through local MedGemma 2 serving."
  ```

---

## Choose a Runtime & Headline Benchmarks

Measured live on **Apple M5 (32 GiB unified RAM, macOS 26.7.3)** under single-model-owner isolation ([`feasibility_26b.md`](benchmarks/results/feasibility_26b.md) · [`bench_e4b.md`](benchmarks/results/bench_e4b.md)):

| Model & Runtime | Format / Quant | Peak RAM | Prefill (`tok/s`) | Decode (`tok/s`) | Best For |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **26B MoE · `mlx-lm`** | MLX 4-bit (`g64`) | `14.44 GB` | **`322.5`** | **`45.3`** | Max-speed text decode & local LoRA (32 GB+) |
| **26B MoE · `llama-server`** | GGUF `Q4_K_M` (`--jinja`) | `17.17 GB` | `287.2` | `31.5` | Multi-tool agents, Genkit Go, GBNF JSON & Vision (32 GB+) |
| **26B MoE · `turbo-fieldfare`** | `.gturbo` SSD-streaming | **`2.15 GiB`** | — | `20.0–21.9` | Low-RAM 26B on 8–16 GB Macs (macOS 26+ Metal 4) |
| **E4B · `litert-lm` v0.20.1+** | 4/8-bit `.litertlm` | **`3.18 GB`** | — | `13.3–15.7` | 8–16 GB edge default & fastest cold 4/4 imaging (`11.7–14.8s`) |
| **E4B · `llama-server`** | GGUF `Q8_0` + `mmproj` | `6.62 GB` | `220.6–335.5` | `12.8–16.6` | High-fidelity E4B multimodal & GBNF JSON |
| **E4B · `mlx-lm`** | MLX 8-bit | `8.12 GB` | `115.6–132.0` | `15.3–17.1` | Fast text E4B & Apple Silicon MLX LoRA tuning |

*(Front any local runtime behind [`LocalMgr`](https://github.com/ghchinoy/localmgr) on `:4891` for unified local reverse-proxying.)*

### Key Empirical Findings
- **Zero Quantization Drift Under v1.2 Verification:** Across 8 arms (`E4B Q4_K_M → BF16`, `26B Q4_K_M → Q6_K`), all 8 achieved **`ZERO_DRIFT`** (`6/6 = 100%`, `0%` False-READY, `100%` verdict agreement). Out-of-corpus refusal (`0/1` E4B even in lossless `BF16` vs. `1/1` on `26B Q4_K_M`) is a model-capacity boundary, not quantization ([`quant_drift_matrix.md`](benchmarks/results/quant_drift/quant_drift_matrix.md) · [`eval_clinical_parity.md`](benchmarks/results/eval_clinical_parity.md)).
- **Structured Decoding + Thinking Control Beats Naive Prompting:** Pairing `response_format=json_schema` with `--reasoning off --reasoning-budget 0` on `llama-server` (or `--thinking-budget 512` on `litert-lm >= 0.21`) lifted hard stress-suite routing from `3/6 → 6/6 (100%)` with `0%` False-READY and `3.1×` fewer tokens ([`bench_reasoning_json.md`](benchmarks/results/bench_reasoning_json.md) · [`eval_abstention_v1_1_rescored.md`](benchmarks/results/eval_abstention_v1_1_rescored.md)).
- **Graduated Genkit Go Specializer (`specializer/`):** Adapted *Model Specializer* ([`arXiv:2612.25603v2`](https://arxiv.org/abs/2612.25603)) with zero-LLM auditors (`MPQ-1`, `sft-gate`, 2,000-draw paired bootstrap CIs, Baseline Retention). Cleared **Gate 1** (`ncbi/TrialGPT` `N_test=92`: both Pure Rung 3 `G1-A` and Hybrid `R3 + LoRA-50` `G1-B` passed full Non-Compensatory All-Aspect Pass — [`gate1`](benchmarks/results/specializer/gate1_trialgpt_all_aspect.md)) and **Gate 2** (MIT `qiaojin/PubMedQA` `N_test=300`, `maybe=33 >= 30`, Small-Sample Disclaimer off — clean replication issuing an audited `NO-GO / ESCALATE` for `E4B thinking=off` — [`gate2`](benchmarks/results/specializer/gate2_pubmedqa_replication.md)).
- **Long-Context & Vision Scaling:** Full M5 `100 → 2K → 4K` EHR TTFT and `26B + mmproj` vs. `E4B` 4-modality imaging telemetry in [`bench_long_context.md`](benchmarks/results/bench_long_context.md) and [`bench_26b_vision.md`](benchmarks/results/bench_26b_vision.md).

---

## Project Map

| Area | What's Inside | Key Links |
| :--- | :--- | :--- |
| **Documentation Hub (Diátaxis)** | Tutorials, How-To Guides, Explanations & Reference Index organized across 4 audience paths (Clinician/CMIO, Developer, ML/Specializer, Governance/IRB) | [`docs/README.md`](docs/README.md) · [`First Local Checklist`](docs/tutorials/first_local_workflow.md) · [`First Specializer Run`](docs/tutorials/first_specializer_run.md) · [`Runtime & Quant Guide`](docs/how-to/choose_runtime_and_quantization.md) |
| **Core Workflows & Checklists** | Local OpenAI client, SOC-2018 `29-1000` HITL calculators/RAG/FHIR, declarative Extract-Verify JSON packs, formal JSON Schema & Python/Go conformance vectors | [`workflows/extract_verify.py`](workflows/extract_verify.py) · [`workflows/hybrid_fhir_verify.py`](workflows/hybrid_fhir_verify.py) · [`checklist_pack.schema.json`](workflows/fixtures/checklist_pack.schema.json) · [`docs/clinical_patterns.md`](docs/clinical_patterns.md) |
| **Graduated Genkit Go Specializer** | Closed-loop Rung 1–3 boundary optimizer (`vertexai/gemini-4-neon` + `gemini-helium` or local `26B`), `AppleSiliconMutex`, async `class_weighted` MLX LoRA + `mlx_lm.fuse` & zero-LLM hard-veto Auditor | [`specializer/README.md`](specializer/README.md) · [`docs/genkit_go_specializer.md`](docs/genkit_go_specializer.md) · [`scripts/mlx_lora_worker.py`](scripts/mlx_lora_worker.py) |
| **5 Portable Agent Skills** | Guardrailed operator skills for setup, M1–M5 benchmarking, 7-question clinical builder interviews, paired statistical calibration, and Specializer orchestration | [`5-Skill Playbook`](docs/clinician_technologist_skills_guide.md) · [`medgemma-setup`](skills/medgemma-setup/SKILL.md) · [`medgemma-benchmark`](skills/medgemma-benchmark/SKILL.md) · [`medgemma-clinical-builder`](skills/medgemma-clinical-builder/SKILL.md) · [`medgemma-eval-calibrator`](skills/medgemma-eval-calibrator/SKILL.md) · [`medgemma-specializer`](skills/medgemma-specializer/SKILL.md) |
| **Calibration, Auditors & Public Bridges** | 2,000-draw paired bootstrap CIs, Macro-F1 + `UNPARSEABLE` sentinels, `MPQ-1` / `sft-gate` / Receipt-Grounding auditors, TrialGPT & PubMedQA runners, 8-arm quantization drift | [`benchmarks/eval_stats.py`](benchmarks/eval_stats.py) · [`scripts/audit_receipts.py`](scripts/audit_receipts.py) · [`benchmarks/eval_public_bridge.py`](benchmarks/eval_public_bridge.py) · [`scripts/pubmedqa_eval_runner.py`](scripts/pubmedqa_eval_runner.py) |
| **Example Agents, Helper & Onboarding** | Genkit Go local clinical agent, zero-server Antigravity SDK multimodal agent, standalone `mlx-guided-server` XGrammar MLX helper (`tools/mlx-guided-server/`), printable Typst onboarding PDF & IRB/CMIO governance checklist | [`tools/mlx-guided-server/README.md`](tools/mlx-guided-server/README.md) · [`examples/genkit-go/README.md`](examples/genkit-go/README.md) · [`examples/agy-sdk-local/README.md`](examples/agy-sdk-local/README.md) · [`docs/onboarding.md`](docs/onboarding.md) · [`docs/onboarding.pdf`](docs/onboarding.pdf) · [`docs/governance_checklist.md`](docs/governance_checklist.md) |

---

## Local Development Setup

```bash
git clone https://github.com/ghchinoy/medgemma.git
cd medgemma

# 1. Python environment, tests, lint, format & MPQ-1 data-hygiene auditor (Python >= 3.11)
uv sync --frozen
uv run pytest -v
uv run ruff check benchmarks/ scripts/ workflows/ tests/ examples/agy-sdk-local/agent.py
uv run ruff format --check benchmarks/ scripts/ workflows/ tests/ examples/agy-sdk-local/agent.py
uv run python scripts/audit_receipts.py data-hygiene

# 2. Go modules (Go >= 1.24)
(cd examples/genkit-go && go vet ./... && go test -race -v ./...)
(cd specializer && go vet ./... && go test -race -v ./...)

# 3. Optional: recompile printable onboarding PDF (requires typst CLI)
typst compile docs/onboarding.typ docs/onboarding.pdf
```

### Environment Variables & Default Ports
- `HF_HUB_DISABLE_XET=1` — **Required on macOS** for >5 GB Hugging Face weight downloads (prevents signed `hf-xet` URL expiry).
- `NO_PROXY=127.0.0.1,localhost` — Prevents corporate `HTTP_PROXY` settings from intercepting local loopback servers.
- `MEDGEMMA_BASE_URL` / `MEDGEMMA_MODEL` — Override endpoint defaults (`:9379` `litert-lm serve`, `:8091` `llama-server`, `:4891` `LocalMgr`).
- `GOOGLE_CLOUD_PROJECT` & `GOOGLE_CLOUD_LOCATION=global` — Optional Vertex AI ADC credentials for `vertexai/gemini-4-neon` + `vertexai/gemini-helium` in [`specializer/`](specializer/).

---

## Deployment & Publishing

This repository is a local research starter, benchmark suite, and source-level toolkit — it is **not published to PyPI, Go binary releases, or a container registry**. For multi-user institutional clinical deployments requiring VPC isolation, HIPAA BAA eligibility, SLA, or uncompressed `bfloat16` batch inference, deploy MedGemma 2 via [Google Cloud Vertex AI Model Garden](https://console.cloud.google.com/agent-platform/publishers/google/model-garden/medgemma2) (see [`docs/onboarding.md`](docs/onboarding.md#4-local-apple-silicon-vs-vertex-ai-gemini-platform-tradeoffs) and [`docs/governance_checklist.md`](docs/governance_checklist.md)).

---

## Troubleshooting

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| `STABLEHLO_COMPOSITE` error on Metal GPU in `litert-lm` | Outdated `litert-lm` (`0.15.0`) | Run `uv tool upgrade litert-lm` (`>= 0.20.1` required). |
| Empty `message.content` or truncated JSON | `<\|channel>thought` exhausted `max_tokens` (or E4B GGUF ignored `enable_thinking=false`) | Set `max_tokens >= 1024` (`>= 2048` 26B/structured JSON; `>= 3072` multimodal JSON). On `llama-server`, pass `--jinja --reasoning off --reasoning-budget 0`; on `litert-lm >= 0.21`, pass `--thinking-budget 512`. |
| `litert-lm serve` hangs on Turn 2 after tool call | Missing `"name"` on `role: "tool"` message | Include `"name": tool_name` and omit `tools` on the synthesis turn. |
| `HTTP 400 Direct IP access is not allowed` | Shell `HTTP_PROXY` intercepting `127.0.0.1` | Prefix local commands with `NO_PROXY=127.0.0.1,localhost`. |
| False `HTTP 401`/`403` from native Swift/Go/Rust HF clients | Lowercase slug triggered `HTTP 307` stripping `Authorization`, or token lacked gated-repo scope | Use canonical mixed-case slugs (`google/medgemma-2-E4B-it`, `google/medgemma-2-26B-A4B-it`), preserve `Authorization` on same-origin `huggingface.co` redirects (strip on CDN/S3), and enable gated-repo read scope ([`runtime_recipes.md`](skills/medgemma-setup/references/runtime_recipes.md#6-native-http-client-auth-http-307-redirects--non-developer-token-checklist)). |

---

## Contributing

Pull requests, M1–M5 hardware benchmark submissions, and zero-PHI clinical workflow scenarios are welcome! For major code changes or new clinical workflows, please open an issue first to align on scope.

- **Submit Apple Silicon Telemetry:** Follow [`docs/COMMUNITY_BENCHMARKS.md`](docs/COMMUNITY_BENCHMARKS.md) or open a [**Benchmark Report Issue**](https://github.com/ghchinoy/medgemma/issues/new?template=benchmark.yml).
- **Propose a Clinical Scenario for Adaptation Ladder Triage:** Follow [`docs/CLINICIAN_SCENARIOS.md`](docs/CLINICIAN_SCENARIOS.md) or open a [**Clinician Scenario Viability Request**](https://github.com/ghchinoy/medgemma/issues/new?template=clinical-scenario.yml).

Before opening a PR:
1. Run `uv run pytest -v`, `uv run ruff check`, `uv run ruff format --check`, and `uv run python scripts/audit_receipts.py data-hygiene`.
2. If touching Go code, run `gofmt -l .`, `go vet ./...`, and `go test -race ./...` in `examples/genkit-go/` and `specializer/`.
3. Keep all fixtures **100% synthetic or publicly de-identified** (zero real PHI, zero personal `/Users/...` paths, zero tokens or model weight blobs).
4. Preserve HAI-DEF non-diagnostic framing and explicit clinician-in-the-loop (`HITLGate`) verification gates.

---

## License & Clinical Disclaimer

- **License:** Code, benchmark harnesses, documentation, and skills in this repository are licensed under the [Apache License 2.0](LICENSE).
- **HAI-DEF Terms of Use:** MedGemma 2 model weights are governed separately by Google's [Health AI Developer Foundations Terms of Use](https://developers.google.com/health-ai-developer-foundations/terms) ([MedGemma Get Started](https://developers.google.com/health-ai-developer-foundations/medgemma/get-started.md.txt)) and Prohibited Use Policy.
- **Scope & Non-Diagnostic Framing:** Strictly scoped to **clinical AI workflows** (`SOC-2018 29-1000`; preclinical cellular perturbation modeling lives in the sibling `cellgemma` repo, `SOC-2018 19-1000`). Outputs are **not** intended to directly inform clinical diagnosis, patient management decisions, treatment recommendations, or coverage decisions without institutional validation, regulatory review, and independent clinician verification.
- **Zero Real PHI:** Never store or commit real Protected Health Information (PHI) in this repository.
