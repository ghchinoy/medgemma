# MedGemma 2 — Local Apple Silicon Starter, Benchmarks & Clinical Tool-Calling

![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-M--Series-000000?logo=apple&logoColor=white)
![HAI-DEF Terms](https://img.shields.io/badge/Model%20Terms-HAI--DEF-0f4c5c)
[![License](https://img.shields.io/badge/License-Apache%202.0-2ea44f)](LICENSE)
[![Open in Antigravity](https://img.shields.io/badge/Open%20in-Antigravity-0f4c5c)](https://ghchinoy.github.io/open-in-antigravity/?prompt=Follow+skills%2Fmedgemma-setup%2FSKILL.md%2C+run+uv+run+python+scripts%2Fpreflight.py+--recommend+--modality+multimodal+--need-tools%2C+and+guide+me+through+local+MedGemma+2+serving.&context=https%3A%2F%2Fgithub.com%2Fghchinoy%2Fmedgemma&heading=Launch+MedGemma+2+Setup+Skill)

Run, benchmark, and prototype clinical AI workflows with Google's [**MedGemma 2**](https://research.google/blog/introducing-medgemma-2-our-most-capable-open-model-for-health-ai-developers/) (`26B-A4B MoE` and `E4B` multimodal, built on Gemma 4) locally on Apple Silicon — complete with a hardware-aware runtime recommender, live M5 benchmarks, SOC-2018 `29-1000` clinician-in-the-loop (HITL) tool-calling prototypes, a printable Typst onboarding guide, and a portable setup Agent Skill.

> **Scope Boundary:** Scoped strictly to **clinical AI workflows** (SOC-2018 `29-1000` Healthcare Diagnosing or Treating Practitioners — clinical text, medical imaging, deterministic calculators, grounded guidelines, and synthetic FHIR EHR summarization under clinician oversight). Preclinical cellular perturbation modeling lives in the sibling repository `cellgemma` (SOC-2018 `19-1000`).

## Table of Contents

- [Installation](#installation)
- [Open in Antigravity](#open-in-antigravity)
- [Usage](#usage)
- [Headline Benchmarks (32 GiB Apple M5)](#headline-benchmarks-32-gib-apple-m5)
- [Choose Your Path](#choose-your-path)
- [Local Development Setup](#local-development-setup)
- [Deployment & Publishing](#deployment--publishing)
- [Troubleshooting](#troubleshooting)
- [Contributing](#contributing)
- [Disclaimer & Terms of Use](#disclaimer--terms-of-use)

---

## Installation

Prerequisites: **macOS on Apple Silicon**, **Python 3.11+**, [`uv`](https://docs.astral.sh/uv/), and accepted **HAI-DEF Terms of Use** on Hugging Face for [`google/medgemma-2-E4B-it`](https://huggingface.co/google/medgemma-2-E4B-it), [`google/medgemma-2-26B-A4B-it`](https://huggingface.co/google/medgemma-2-26B-A4B-it), and/or [`litert-community/medgemma-2-e4b-it-litert-lm`](https://huggingface.co/litert-community/medgemma-2-e4b-it-litert-lm) *(plus [`ggml-org/medgemma-2-E4B-it-GGUF`](https://huggingface.co/ggml-org/medgemma-2-E4B-it-GGUF) / [`ggml-org/medgemma-2-26B-A4B-it-GGUF`](https://huggingface.co/ggml-org/medgemma-2-26B-A4B-it-GGUF) for GGUF)*.

```bash
git clone https://github.com/ghchinoy/medgemma.git
cd medgemma
uv sync
hf auth login
```

Install at least one local runtime (`litert-lm >= 0.20.1` is the fastest low-RAM starter; `llama.cpp` adds full OpenAI multimodal + `--jinja` tool calling):

```bash
uv tool install --upgrade litert-lm   # >= 0.20.1 required for Gemma 4 Metal GPU
brew install llama.cpp                # optional: llama-server for GGUF + mmproj
uv tool install mlx-lm                # optional: fastest 26B MoE text decode on 32 GB+ Macs
```

---

## Open in Antigravity

Launch **Google Antigravity** with a pre-filled prompt that loads the portable [`medgemma-setup`](skills/medgemma-setup/SKILL.md) Agent Skill, probes your Mac's unified RAM and installed runtimes, and walks you through local serving:

- **One-Click Web Launcher** *(powered by [`@ghchinoy/open-in-antigravity`](https://github.com/ghchinoy/open-in-antigravity))*:
  [**Open MedGemma 2 Setup in Antigravity →**](https://ghchinoy.github.io/open-in-antigravity/?prompt=Follow+skills%2Fmedgemma-setup%2FSKILL.md%2C+run+uv+run+python+scripts%2Fpreflight.py+--recommend+--modality+multimodal+--need-tools%2C+and+guide+me+through+local+MedGemma+2+serving.&context=https%3A%2F%2Fgithub.com%2Fghchinoy%2Fmedgemma&heading=Launch+MedGemma+2+Setup+Skill)
- **Antigravity CLI (`agy`) One-Liner:**
  ```bash
  agy "Clone https://github.com/ghchinoy/medgemma, follow skills/medgemma-setup/SKILL.md, run uv run python scripts/preflight.py --recommend --modality multimodal --need-tools, and guide me through local MedGemma 2 serving."
  ```
- **macOS Desktop Deep-Link (`antigravity://`):**
  ```bash
  open "antigravity://chat?prompt=Clone%20https%3A%2F%2Fgithub.com%2Fghchinoy%2Fmedgemma%2C%20follow%20skills%2Fmedgemma-setup%2FSKILL.md%2C%20run%20scripts%2Fpreflight.py%20--recommend%2C%20and%20guide%20me%20through%20local%20MedGemma%202%20serving."
  ```

---

## Usage

### 1. Probe Your Mac & Get a Calibrated Runtime Recommendation
```bash
uv run python scripts/preflight.py --recommend --modality multimodal --need-tools
```
Checks Hugging Face gated access, unified RAM, live `memory_pressure -Q`, and installed runtimes, then outputs a `GO`/`WARN`/`NO-GO` primary + fallback launch command.

### 2. Start Local MedGemma 2 & Run Samples (`Makefile` Lifecycle)
```bash
make preflight          # Probe RAM, HF access, and get recommended runtime
make start-e4b          # Start E4B via litert-lm serve (:9379, ~3.2 GB RAM)
# or: make start-26b    # Start 26B MoE via llama-server (:8091, --jinja, 31.5 tok/s)

make status             # Verify active PID, /v1/models health, and memory_pressure
make smoke              # Clinical text + CHA2DS2-VASc tool-calling round-trip
make workflows          # All 3 SOC-2018 29-1000 HITL clinical workflows (CURB-65, KDIGO RAG, FHIR)
make genkit-demo        # Genkit Go local clinical agent (multi-tool FHIR + eGFR + KDIGO)
make genkit-ui          # Launch Genkit Developer UI wired to the active local MedGemma server
make stop               # Cleanly stop only the repo-managed server PID
```
Run `make help` to see all targets (`pull-e4b`, `pull-26b`, `bench-e4b`, `bench-26b`, `test`, `lint`).

---

## Headline Benchmarks (32 GiB Apple M5)

Measured live on **Apple M5 (32 GiB unified RAM, macOS 26.7.3)** with zero competing servers (full receipts in [`benchmarks/results/feasibility_26b.md`](benchmarks/results/feasibility_26b.md) and [`benchmarks/results/bench_e4b.md`](benchmarks/results/bench_e4b.md)):

| Model & Runtime | Format / Quant | Peak RAM | Prefill (`tok/s`) | Decode (`tok/s`) | Vision / Tools | Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **26B MoE · `mlx-lm`** | MLX 4-bit (`g64`, 8-bit router) | **`14.44 GB`** | **`322.5`** | **`45.3`** | Text only | **GO** *(32 GB+ speed leader)* |
| **26B MoE · `llama-server`** | GGUF `Q4_K_M` (`--jinja`) | `17.17 GB` | `287.2` | `31.5` | **Tools PASS** (`10.7s`) + `mmproj` | **GO** *(32 GB+ OpenAI server)* |
| **26B MoE · `turbo-fieldfare`** | `.gturbo` SSD-streaming (`--model medgemma2`) | **`2.15 GiB`** (`1.62 GiB` RSS) | — | **`20.0–21.9`** | `TurboFieldfareCLI` / `Server` | **GO** *(8–16 GB & low-RAM 26B)* |
| **E4B · `litert-lm` v0.20.1** | 4/8-bit `.litertlm` | **`3.18–3.21 GB`** | — | `13.3–15.7` | **4/4 Imaging** (`11.7–14.8s`) + Tools | **GO** *(8–16 GB & edge default)* |
| **E4B · `llama-server`** | GGUF `Q8_0` + `mmproj` | `6.62–6.71 GB` | `220.6–335.5` | `12.8–16.6` | **4/4 Imaging** + Tools | **GO** *(high-fidelity multimodal)* |
| **E4B · `mlx-lm`** | MLX 8-bit | `8.12–8.16 GB` | `115.6–132.0` | `15.3–17.1` | Text only | **GO** *(text-only E4B)* |

### E4B vs. 26B Deep-Dive Comparisons (`medgemma-a51`)
- **9-Case Clinical & Tool-Calling Parity** ([`eval_clinical_parity.md`](benchmarks/results/eval_clinical_parity.md)): `26B-llama-Q4` (`8/9`, `28.7s` mean) and `E4B-llama-Q8` (`8/9`, `35.1s`) both nailed `4/4` deterministic calculators, **but only 26B MoE passed the out-of-corpus refusal safety check (`100%` vs `0%` on both E4B runtimes)**.
- **Long-Context EHR TTFT (`100 → 2K → 4K` tok)** ([`bench_long_context.md`](benchmarks/results/bench_long_context.md)): `mlx-lm` 26B leads (`0.45s → 2.94s → 5.77s`, up to `1,040 tok/s` prefill), followed by `llama-e4b` (`0.52s → 6.23s`) and `llama-26b` (`0.63s → 9.33s`); `turbo-fieldfare` passed all 3 tiers (`82% → 61%` MP free), while `litert-e4b` warned at `4K`.
- **26B + `mmproj` vs. E4B Medical Imaging** ([`bench_26b_vision.md`](benchmarks/results/bench_26b_vision.md)): `26B Q4_K_M + mmproj` passed `4/4` modalities in **`16.6–23.9s`** (`31 tok/s` decode) — **~2× faster than E4B `Q8_0 + mmproj`** (`29.2–48.5s`), while `litert-lm` E4B remains fastest for cold CLI single-image (`11.7–14.8s` in `3.2 GB`).
- **Incomplete-Chart Abstention & Trust Calibration (`medgemma-l88`)** ([`eval_abstention_v1_1_rescored.md`](benchmarks/results/eval_abstention_v1_1_rescored.md) · [`docs/clinical_patterns.md`](docs/clinical_patterns.md)): Across 12 synthetic cases (48 criteria covering Prior Auth, Pre-Op Contrast, and HFpEF Trial Pre-Screening), both `26B-llama-Q4` (`43.9s`) and `E4B-llama-Q8` (`62.8s`) achieved **`0%` False-READY** and **`100%` verbatim chart grounding** (`12/12` routing after v1.1 multi-span + `absent_means` rule refinement, zero fine-tuning), while exposing that raw model confidence (`1.00` even on misses) must never replace deterministic span gates + HITL review.
- **Reasoning-Budget & Structured-JSON Optimization (`medgemma-1em`)** ([`bench_reasoning_json.md`](benchmarks/results/bench_reasoning_json.md)): On the 6-case hard `abstention_stress_v1` suite, pairing `response_format=json_schema` with `enable_thinking=false` on **26B `llama-server`** jumped exact routing from `3/6 → 6/6 (100%)` (`0%` False-READY, `2/2` dual-span conflicts) while cutting tokens **3.1×** (`1,928 → 626`, `22.7s` mean); on **E4B `litert-lm 0.21`**, bounded **`--thinking-budget 512`** hit **`6/6 (100%)`** in `35.0s` while preventing `-1` unlimited `>180s` runaways.
- **Statistical Calibration, Deterministic Auditors & Public TrialGPT Bridge (`medgemma-ale`)** ([`eval_trialgpt_bridge.md`](benchmarks/results/public_bridge/eval_trialgpt_bridge.md) · [`docs/clinical_patterns.md`](docs/clinical_patterns.md#7-methodological-grounding-deterministic-auditing--public-bridge-arxiv261225603v2)): Operationalizes *Model Specializer* (Gao et al., 2026, [`arXiv:2612.25603v2`](https://arxiv.org/abs/2612.25603)) with zero-dependency 2,000-draw paired bootstrap 95% CIs, Macro-F1 + `UNPARSEABLE` sentinels, Non-Compensatory All-Aspect Pass gates ([`benchmarks/eval_stats.py`](benchmarks/eval_stats.py)), and deterministic `MPQ-1` split-hygiene, Receipt-Grounding / Anti-Rationalization, and `N_train >= 200` SFT eligibility validators ([`scripts/audit_receipts.py`](scripts/audit_receipts.py)). On a patient-grouped Public Domain **`ncbi/TrialGPT-Criterion-Annotations`** bridge (`N_test=72`, all 6 classes, eliminating `44/44` upstream patient overlap), **26B `Q4_K_M`** lifted exact accuracy over **E4B `Q8_0`** from `51.4% → 72.2%` (`+20.8pp [+6.9, +34.7]`, `0.0%` `UNPARSEABLE`, `100.0%` sentence bounds grounding, `4.18s` mean), while per-class recall exposed 26B's `0.00` F1 on `not applicable` and `30.8%` False-Eligible (All-Aspect Pass `FAIL`).
- **8-Arm Quantization Clinical-Fidelity Drift Audit (`medgemma-wbd`)** ([`quant_drift_matrix.md`](benchmarks/results/quant_drift/quant_drift_matrix.md) · [`benchmarks/eval_quant_drift.py`](benchmarks/eval_quant_drift.py)): Across E4B (`BF16` ref `14.0 GiB`, `Q8_0`, `Q4_K_M` `5.3 GiB`, `MLX-8bit`, `MLX-8bit+LoRA`) and 26B (`Q6_K` ref `21.6 GiB` at `5%` free RAM on 32 GiB M5, `Q4_K_M` `15.3 GiB`, `MLX-4bit`), **all 8 arms achieved `ZERO_DRIFT`** under Extract-Verify v1.2 (`6/6 = 100%`, `0%` False-READY, `100%` verdict agreement vs. reference). E4B's out-of-corpus refusal miss (`0/1`) persists in lossless `BF16` (model capacity, not quantization), while **`26B Q4_K_M` matches `Q6_K` (`1/1` refusal, `8/9` parity)** with healthy memory headroom.

> **Have an M1–M5 Mac (8–128 GB) or local GPU? Help calibrate `--recommend`!**
> See the [**Hardware Inventory & Community Benchmarks Guide**](docs/COMMUNITY_BENCHMARKS.md), run the portable [**`medgemma-benchmark` Agent Skill**](skills/medgemma-benchmark/SKILL.md) ([Launch in Antigravity →](https://ghchinoy.github.io/open-in-antigravity/?prompt=Follow+skills%2Fmedgemma-benchmark%2FSKILL.md+to+run+the+appropriate+MedGemma+2+benchmark+suite+for+this+machine+and+prepare+a+clean+benchmark+submission.&context=https%3A%2F%2Fgithub.com%2Fghchinoy%2Fmedgemma&heading=Run+MedGemma+2+Community+Benchmark)), or submit a [**Benchmark Report Issue**](https://github.com/ghchinoy/medgemma/issues/new?template=benchmark.yml).

---

## Choose Your Path

### Four Ways to Run MedGemma 2 Locally

| Goal / Hardware | Best Runtime | Peak RAM | Decode | Why Pick It |
| :--- | :--- | :---: | :---: | :--- |
| **1. Ultra-Low-RAM 26B MoE** *(8–16 GB Macs, or multitasking on 32 GB)* | **`turbo-fieldfare`** (`.gturbo`, macOS 26+ Metal 4) | **`2.15 GiB`** | **`20.0–21.9 tok/s`** | Full 26B clinical reasoning — faster *and* lower RAM than dense E4B. |
| **2. Max-Speed 26B MoE** *(32 GB+ Macs, text-only)* | **`mlx-lm`** (4-bit affine `g64`) | `14.44 GB` | **`45.3 tok/s`** | Highest raw prefill (`322.5 tok/s`) and decode throughput. |
| **3. Multi-Tool Agents, Genkit Go & OpenAI Vision** *(16–32 GB+ Macs)* | **`llama-server`** (`Q4_K_M` 26B or `Q8_0` E4B + `mmproj`, `--jinja`) | `6.7–17.2 GB` | `12.8–31.5 tok/s` | Powers `make workflows`, `make genkit-demo`, `make genkit-ui`, and multimodal OpenAI API. |
| **4. Cross-Platform Edge / Cold-Start Imaging** *(or macOS < 26)* | **`litert-lm`** (`>= 0.20.1`, `.litertlm`) | `3.18–3.21 GB` | `13.3–15.7 tok/s` | Fastest cold-start 4-modality imaging (`11.7–14.8s`); runs on macOS < 26, Linux, Windows, mobile. |

*(Front any of the four behind [`LocalMgr`](https://github.com/ghchinoy/localmgr) on `:4891` for unified local orchestration, or deploy to [Vertex AI Model Garden](https://console.cloud.google.com/agent-platform/publishers/google/model-garden/medgemma2) for HIPAA-eligible VPC & uncompressed `bfloat16`.)*

### Repository Map

| Starting Point | Best For | Where to Go |
| :--- | :--- | :--- |
| **Preflight & Recommender** | Checking HF gated access, RAM headroom, and best runtime for your Mac | [`scripts/preflight.py`](scripts/preflight.py) |
| **First-Light Local Client** | Shared OpenAI-compatible wrapper (`litert-lm`, `llama-server`, `LocalMgr`) | [`workflows/client.py`](workflows/client.py) · [`scripts/smoke_e4b.py`](scripts/smoke_e4b.py) |
| **26B MoE Feasibility** | Reproducible 3-runtime Apple Silicon 26B evaluation | [`benchmarks/feasibility_26b.py`](benchmarks/feasibility_26b.py) · [`feasibility_26b.md`](benchmarks/results/feasibility_26b.md) |
| **E4B Text + Imaging Suite** | 2 synthetic text + 4 public CC0/CC-BY medical imaging modalities | [`benchmarks/bench_e4b.py`](benchmarks/bench_e4b.py) · [`bench_e4b.md`](benchmarks/results/bench_e4b.md) |
| **E4B vs. 26B Deep Comparisons** | 9-case clinical parity, 100/2K/4K EHR TTFT scaling, and 26B vs E4B vision | [`eval_clinical_parity.md`](benchmarks/results/eval_clinical_parity.md) · [`bench_long_context.md`](benchmarks/results/bench_long_context.md) · [`bench_26b_vision.md`](benchmarks/results/bench_26b_vision.md) |
| **SOC 29-1000 HITL Workflows** | Deterministic calculators, citation-gated RAG, synthetic FHIR handoff | [`workflows/soc_mapping.md`](workflows/soc_mapping.md) · [`scripts/run_workflows.py`](scripts/run_workflows.py) |
| **Split Extract-Verify & Hybrid FHIR** | Declarative JSON policy packs, formal JSON Schema + language-neutral v1.2 conformance vectors (Python & Go CI-verified), dual-span conflict & `max_age_days` verifier, offline HTML audit view, Hybrid FHIR+note verifier & Adaptation Ladder receipt | [`workflows/extract_verify.py`](workflows/extract_verify.py) · [`checklist_pack.schema.json`](workflows/fixtures/checklist_pack.schema.json) · [`extract_verify_v1_2_conformance.json`](workflows/fixtures/extract_verify_v1_2_conformance.json) · [`workflows/hybrid_fhir_verify.py`](workflows/hybrid_fhir_verify.py) · [`docs/clinical_patterns.md`](docs/clinical_patterns.md) |
| **Statistical Calibration & Public Bridge** | 2,000-draw paired bootstrap 95% CIs, Macro-F1 + `UNPARSEABLE` sentinel, `MPQ-1` split-hygiene, Receipt-Grounding / Anti-Rationalization & SFT eligibility validators, and TrialGPT Public Domain bridge (`arXiv:2612.25603v2`) | [`benchmarks/eval_stats.py`](benchmarks/eval_stats.py) · [`scripts/audit_receipts.py`](scripts/audit_receipts.py) · [`benchmarks/eval_public_bridge.py`](benchmarks/eval_public_bridge.py) · [`eval_trialgpt_bridge.md`](benchmarks/results/public_bridge/eval_trialgpt_bridge.md) |
| **Quantization Clinical-Fidelity Drift** | 8-arm E4B (`Q4_K_M`→`BF16`) & 26B (`Q4_K_M`→`Q6_K`) drift audit proving `ZERO_DRIFT` under v1.2 verification & separating quantization from model capacity | [`benchmarks/eval_quant_drift.py`](benchmarks/eval_quant_drift.py) · [`quant_drift_matrix.md`](benchmarks/results/quant_drift/quant_drift_matrix.md) |
| **Genkit Go Clinical Agent** | Local Go agent (`compat_oai`, 5 typed tools, `checklistVerifyFlow`, Dev UI, `make genkit-demo`) | [`examples/genkit-go/README.md`](examples/genkit-go/README.md) · [`main.go`](examples/genkit-go/main.go) · [`checklist.go`](examples/genkit-go/checklist.go) |
| **Genkit Go Specializer (`specializer/`)** | Graduated *Model Specializer*-inspired (`arXiv:2612.25603v2`) Genkit Go control plane (`vertexai/gemini-4-neon`/`gemini-helium` or local 26B), deterministic hard-veto Auditor, async MLX LoRA + `mlx_lm.fuse`, Gate 1 `TrialGPT` `All-Aspect PASS`, and Gate 2 `PubMedQA` `N_test=300` replication | [`specializer/README.md`](specializer/README.md) · [`docs/genkit_go_specializer.md`](docs/genkit_go_specializer.md) · [`gate1`](benchmarks/results/specializer/gate1_trialgpt_all_aspect.md) · [`gate2`](benchmarks/results/specializer/gate2_pubmedqa_replication.md) |
| **Antigravity SDK Local Agent** | Zero-server offline multimodal E4B agent (`LiteRTAgentConfig`, `from_file()`, `--checklist` + HTML audit) | [`examples/agy-sdk-local/README.md`](examples/agy-sdk-local/README.md) · [`litert_v021_agy_report.md`](docs/litert_v021_agy_report.md) |
| **Onboarding Guide & PDF** | HAI-DEF governance, M5 telemetry, and Local vs. Vertex AI tradeoffs | [`docs/onboarding.md`](docs/onboarding.md) · [`docs/onboarding.pdf`](docs/onboarding.pdf) |
| **Governance Checklist & CI** | Local-to-Institutional IRB/CMIO stage-gate checklist + offline Python/Go/hygiene CI | [`docs/governance_checklist.md`](docs/governance_checklist.md) · [`.github/workflows/ci.yml`](.github/workflows/ci.yml) |
| **Portable Agent Skills & Playbook** | Clinician-technologist 5-skill operator guide + local setup, community benchmarks, clinical Trust-Calibration Interview, abstention calibration & Genkit Go Specializer | [`Clinician-Technologist Skills Guide`](docs/clinician_technologist_skills_guide.md) · [`medgemma-setup`](skills/medgemma-setup/SKILL.md) · [`medgemma-benchmark`](skills/medgemma-benchmark/SKILL.md) · [`medgemma-clinical-builder`](skills/medgemma-clinical-builder/SKILL.md) · [`medgemma-eval-calibrator`](skills/medgemma-eval-calibrator/SKILL.md) · [`medgemma-specializer`](skills/medgemma-specializer/SKILL.md) |
| **Community Benchmark Guide** | Running clean-host M1–M5 benchmarks and submitting hardware telemetry | [`docs/COMMUNITY_BENCHMARKS.md`](docs/COMMUNITY_BENCHMARKS.md) |
| **Clinician Scenario Intake** | Submitting zero-PHI clinical workflow scenarios for Adaptation Ladder & Specializer viability triage | [`docs/CLINICIAN_SCENARIOS.md`](docs/CLINICIAN_SCENARIOS.md) · [`.github/ISSUE_TEMPLATE/clinical-scenario.yml`](.github/ISSUE_TEMPLATE/clinical-scenario.yml) |

---

## Local Development Setup

```bash
# 1. Clone and install dev + runtime dependencies (Python >= 3.11)
git clone https://github.com/ghchinoy/medgemma.git
cd medgemma
uv sync

# 2. Run unit tests (recommender profiles + deterministic clinical tools/FHIR)
uv run pytest -v

# 3. Lint all Python modules
uv run ruff check benchmarks/ scripts/ workflows/ tests/

# 4. (Optional) Recompile printable Typst onboarding PDF (requires typst CLI)
typst compile docs/onboarding.typ docs/onboarding.pdf
```

**Environment Variables & Default Local Ports:**
- `HF_HUB_DISABLE_XET=1` — **Required on macOS** for >5 GB Hugging Face weight downloads to avoid signed `hf-xet` URL expiry.
- `NO_PROXY=127.0.0.1,localhost` — Prevents shell `HTTP_PROXY` settings from blocking loopback API calls.
- `MEDGEMMA_BASE_URL` / `MEDGEMMA_MODEL` — Override defaults (`http://127.0.0.1:9379/v1` for `litert-lm serve`; `http://127.0.0.1:4891/v1` for `LocalMgr`; `http://127.0.0.1:8091/v1` for `llama-server`).

---

## Deployment & Publishing

This repository is a local research starter and benchmark toolkit — it is **not published to PyPI or a container registry**. For production multi-user clinical deployments requiring institutional VPC isolation, HIPAA BAA eligibility, SLA, or uncompressed `bfloat16` batch inference, deploy MedGemma 2 via [Google Cloud Vertex AI Model Garden](https://console.cloud.google.com/agent-platform/publishers/google/model-garden/medgemma2) (see tradeoffs in [`docs/onboarding.md`](docs/onboarding.md#4-local-apple-silicon-vs-vertex-ai-gemini-platform-tradeoffs)).

---

## Troubleshooting

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| `STABLEHLO_COMPOSITE` error on Metal GPU in `litert-lm` | Outdated `litert-lm` (`0.15.0`) | Run `uv tool upgrade litert-lm` (`>= 0.20.1` required). |
| Empty `message.content` or missing tool call on MedGemma 2 | `<\|channel>thought` reasoning hit `max_tokens` (or older E4B GGUF ignored `enable_thinking=false`) | Set `max_tokens >= 1024` (`>= 2048` 26B/structured JSON; `>= 3072` multimodal JSON). For deterministic JSON on `llama-server`, launch with `--reasoning off --reasoning-budget 0`; on `litert-lm >= 0.21`, use `--thinking-budget 512`. |
| `litert-lm serve` hangs on Turn 2 after tool call | Missing `"name"` on `role: "tool"` message | Pass `"name": tool_name` and omit `tools` on synthesis turn. |
| `HTTP 400 Direct IP access is not allowed` | Shell `HTTP_PROXY` intercepting `127.0.0.1` | Prefix local commands with `NO_PROXY=127.0.0.1,localhost`. |
| False `HTTP 401` or `403` from native Swift/Go/Rust HF clients | Lowercase repo slug triggered `HTTP 307` redirect and client stripped `Authorization`, or fine-grained token lacked gated-repo permission | Use canonical mixed-case slugs (`google/medgemma-2-E4B-it`, `google/medgemma-2-26B-A4B-it`), preserve `Authorization` on same-origin `huggingface.co` redirects (strip on CDN/S3), check `/api/whoami-v2`, and enable **"Read access to contents of all public gated repos you can access"** (see [`runtime_recipes.md`](skills/medgemma-setup/references/runtime_recipes.md#6-native-http-client-auth-http-307-redirects--non-developer-token-checklist)). |

---

## Contributing

Pull requests, benchmark reports from additional Apple Silicon configurations (M1–M5, 8–128 GB RAM), and zero-PHI clinical workflow scenarios are welcome! Follow [`docs/COMMUNITY_BENCHMARKS.md`](docs/COMMUNITY_BENCHMARKS.md) (or open a [**Benchmark Report Issue**](https://github.com/ghchinoy/medgemma/issues/new?template=benchmark.yml)) for hardware telemetry, or follow [`docs/CLINICIAN_SCENARIOS.md`](docs/CLINICIAN_SCENARIOS.md) (or open a [**Clinician Scenario Viability Request**](https://github.com/ghchinoy/medgemma/issues/new?template=clinical-scenario.yml)) to propose a clinical workflow for automated Adaptation Ladder triage. For major code changes or new clinical workflow prototypes, please open an issue first to discuss scope.

Before opening a PR:
1. Run `uv run pytest -v` and `uv run ruff check benchmarks/ scripts/ workflows/ tests/`.
2. Keep all fixtures **100% synthetic or publicly de-identified** (zero real PHI, zero personal paths, zero tokens).
3. Preserve HAI-DEF non-diagnostic framing and explicit clinician-in-the-loop (HITL) verification gates.

---

## Disclaimer & Terms of Use

- **Repository License:** Code, benchmark harnesses, documentation, and skills in this repository are licensed under the [Apache License 2.0](LICENSE).
- **HAI-DEF Terms of Use:** MedGemma 2 weights are governed separately by Google's [Health AI Developer Foundations Terms of Use](https://developers.google.com/health-ai-developer-foundations/terms) ([MedGemma Get Started](https://developers.google.com/health-ai-developer-foundations/medgemma/get-started.md.txt)) and Prohibited Use Policy.
- **Non-Diagnostic Research Starting Point:** Outputs generated by MedGemma 2 are **not** intended to directly inform clinical diagnosis, patient management decisions, treatment recommendations, or mental/behavioral health care without institutional validation, domain adaptation, regulatory review, and independent clinician verification.
- **Zero Real PHI:** Never commit real Protected Health Information (PHI) to this repository.
