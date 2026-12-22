# MedGemma 2 Clinician & Developer Onboarding Guide

> **Non-Diagnostic Research Starting Point (HAI-DEF):** MedGemma 2 is an open foundation model governed by Google's **Health AI Developer Foundations (HAI-DEF) Terms of Use** and Prohibited Use Policy. Model outputs are preliminary and **not intended** to directly inform clinical diagnosis, patient management, treatment recommendations, or mental/behavioral health care without institutional validation, domain adaptation, regulatory review, and independent clinician verification.

---

## 1. What MedGemma 2 Is & Scope Boundary

Built on **Gemma 4**, MedGemma 2 extends medical text and imaging comprehension with **native chain-of-thought reasoning (`<|channel>thought`)**, **structured tool calling**, and **source grounding with passage citations**. It ships in two base sizes:

- **MedGemma 2 26B-A4B MoE** (`google/medgemma-2-26B-A4B-it`): 26B total parameters, ~4B active per token (`~58 GB` in `bfloat16`; `14.4–17.2 GB` in 4-bit). Best for multi-step clinical reasoning, deterministic tool orchestration, and EHR/FHIR workflows.
- **MedGemma 2 E4B** (`google/medgemma-2-E4B-it` & `litert-community/medgemma-2-e4b-it-litert-lm`): Effective 4B multimodal model (`~18 GB` in `bfloat16`; `3.2 GB` in 4/8-bit `.litertlm`; `6.6 GB` in `Q8_0` GGUF + `mmproj`). Best for offline edge workstations, mobile devices, and low-RAM multimodal imaging.

### Strict Clinical vs. Preclinical Scope Boundary
- **This repository (`medgemma` — SOC-2018 `29-1000`):** Scoped strictly to **Healthcare Diagnosing or Treating Practitioners** (clinical scoring, guideline retrieval, FHIR EHR summarization, and medical imaging under clinician oversight). See [`workflows/soc_mapping.md`](../workflows/soc_mapping.md).
- **Sibling repository (`cellgemma` — SOC-2018 `19-1000`):** Scoped to **preclinical cellular perturbation modeling** (single-cell RNA-seq `.h5ad`, drug/CRISPR screens, wet-lab hypotheses). Keep clinical and preclinical pipelines cleanly separated.

---

## 2. Clinical Safety Guardrails & Governance

Every developer and clinician prototype using MedGemma 2 must enforce five operational guardrails:

1. **Clinician-in-the-Loop (HITL) Sign-Off:** Never execute clinical orders or surface unreviewed recommendations directly to patients. Wrap every workflow output in an explicit clinician verification checklist (see `HITLGate` in [`workflows/clinical_calc.py`](../workflows/clinical_calc.py)).
2. **Deterministic Tooling for Arithmetic:** Never rely on free-text LLM arithmetic for clinical scores (`CHA2DS2-VASc`, `CURB-65`, `CKD-EPI 2021 eGFR`). Have MedGemma 2 extract typed arguments and execute audited deterministic Python code.
3. **Programmatic Citation Grounding:** When querying institutional guidelines, require `[Source: <id>]` citations and verify programmatically that every cited ID exists in the retrieved passages (rejecting hallucinated citations — see [`workflows/guideline_rag.py`](../workflows/guideline_rag.py)).
4. **Zero Real PHI in Dev/Eval:** Use only synthetic clinical vignettes, synthetic FHIR R4 bundles (`workflows/fixtures/synthetic_fhir_bundle.json`), and publicly licensed de-identified medical imaging samples (CC0 / CC BY-SA 4.0) during development and benchmarking.
5. **Bias, Drift & Reasoning-Budget Checks:** Quantization (4-bit vs. 8-bit/`bfloat16`) can shift subtle clinical rankings or edge-case findings; always validate quantized builds against a reference set and set **`max_tokens >= 1024`** (`>= 2048` for 26B MoE/tools; **`>= 3072` for multimodal + structured JSON**, since `<|channel>thought` + CXR JSON consumed `~2,032` tokens in Caduceus field tests) so reasoning completes cleanly before emitting answers or tool calls.

---

## 3. Empirical Local Apple Silicon Benchmarks (32 GB Apple M5)

Measured live on an **Apple M5 (32 GiB unified RAM, macOS 26.7.3)** with zero competing model servers:

### A. MedGemma 2 26B-A4B MoE (`medgemma-9u4.1`)

| Runtime | Format / Quant | Peak RAM | Prefill (`tok/s`) | Decode (`tok/s`) | Tool Calling | Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`mlx-lm`** | MLX 4-bit affine (`g64`, 8-bit router) | **`14.44 GB`** | **`322.45`** | **`45.27`** | CLI / `mlx_lm.server` | **GO** *(32 GB+ speed leader)* |
| **`llama-server`** | GGUF `Q4_K_M` (`--jinja`) | `17.17 GB` RSS | `287.15` | `31.47` | **PASS** (`10.72s`, 7/7 args) | **GO** *(OpenAI + tools + `mmproj`)* |
| **`turbo-fieldfare`** | `.gturbo` SSD-streaming (`--model medgemma2`, prefetch off) | **`2.15 GiB`** (`1.62 GiB` RSS) | `103 tok` vignette | **`20.00–21.91`** | `TurboFieldfareCLI` / `Server` | **GO** *(8–16 GB & low-RAM 26B)* |

### B. MedGemma 2 E4B Text + 4 Medical Imaging Modalities (`medgemma-9u4.2`)

| Runtime | Format | Text (2 cases) | Imaging (CXR, Derm, Path, Oph) | Prefill (`tok/s`) | Decode (`tok/s`) | Peak RAM |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`litert-lm`** (`v0.20.1`) | `4/8-bit .litertlm` | **2/2 PASS** (`14.4–38.9s`) | **4/4 PASS** (`11.7–14.8s` cold CLI) | — | `13.31–15.69` | **`3.18–3.21 GB`** |
| **`llama-server`** | `GGUF Q8_0 + mmproj` | **2/2 PASS** (`42.2–61.2s` w/ CoT) | **4/4 PASS** (`29.2–48.5s` w/ CoT) | **`220.6–335.5`** | `12.78–16.57` | `6.62–6.71 GB` RSS |
| **`mlx-lm`** | `MLX 8-bit` | **2/2 PASS** (`50.4–51.3s` w/ CoT) | `SKIP` *(text-only; needs `mlx-vlm`)* | `115.6–132.0` | **`15.32–17.14`** | `8.12–8.16 GB` |

### C. E4B vs. 26B Deep-Dive Comparisons (`medgemma-a51`)
- **9-Case Clinical & Tool-Calling Parity (`eval_clinical_parity.md`):** `26B-llama-Q4` (`8/9`, `28.7s` mean) and `E4B-llama-Q8` (`8/9`, `35.1s`) both achieved `4/4` deterministic calculator extraction, while `E4B-litert` scored `7/9` (`37.8s`). **Only 26B MoE passed the out-of-corpus refusal safety check (`100%` vs `0%` on both E4B runtimes)** — enforce programmatic citation gates or use 26B when refusal accuracy is critical.
- **Long-Context EHR TTFT (`100 → 2K → 4K` tok, `bench_long_context.md`):** `mlx-lm` 26B led (`0.45s → 2.94s → 5.77s`, prefill up to `1,040 tok/s`), ahead of `llama-e4b` (`0.52s → 6.23s`) and `llama-26b` (`0.63s → 9.33s`); `turbo-fieldfare` passed all 3 tiers (`82% → 61%` MP free), while `litert-e4b` warned at `4K` tokens.
- **26B + `mmproj` vs. E4B Medical Imaging (`bench_26b_vision.md`):** `26B Q4_K_M + mmproj` passed `4/4` modalities in **`16.6–23.9s`** (`31 tok/s` decode) — **~2× faster than E4B `Q8_0 + mmproj`** (`29.2–48.5s`), while `litert-lm` E4B remains fastest for cold single-image CLI (`11.7–14.8s` in `3.2 GB` RAM).
- **LiteRT-LM v0.21 Accelerators & Antigravity SDK (`medgemma-at4` / `medgemma-ayd`, [`litert_v021_agy_report.md`](litert_v021_agy_report.md)):** On M5 (`macOS 27.3`), `litert-lm-nightly 0.21.0` reaches **`3,278 tok/s` prefill / `33.8 tok/s` decode** (`108 ms` TTFT) on MedGemma 2 E4B Metal GPU (>2× faster than `0.20.1`), and [`examples/agy-sdk-local/`](../examples/agy-sdk-local/README.md) runs offline E4B text (`42.8s`) + CXR `from_file()` (`54.1s`) via `google-antigravity 0.1.24`. Apple Core AI ANE (`ai-edge-litert-sdk-apple-coreai`) is verified live on `macOS 27.3` (`6,565 tok/s` prefill / `54.2 tok/s` decode on `gemma-4-E2B-it_coreai_4k.litertlm`), while `medgemma-2-e4b-it.litertlm` awaits a Core AI (`*_coreai_*.litertlm`) and MTP export.
- **Split Verification, Abstention & Trust Calibration (`medgemma-l88`, [`clinical_patterns.md`](clinical_patterns.md)):** Separating grounded 4-state fact extraction (`workflows/extract_verify.py`) from declarative JSON policy rules achieved **`0%` False-READY** and **`100%` verbatim chart grounding** across 12 synthetic cases (`E4B-llama-Q8` `62.8s` vs. `26B-llama-Q4` `43.9s`; `12/12` routing after v1.1 multi-span + `absent_means` refinement with zero fine-tuning), while demonstrating that raw model confidence (`1.00` even on wrong routes) must never replace deterministic span gates and HITL review.
- **Statistical Calibration, Deterministic Auditing & Public TrialGPT Bridge (`medgemma-ale`, [`eval_trialgpt_bridge.md`](../benchmarks/results/public_bridge/eval_trialgpt_bridge.md)):** Operationalizes *Model Specializer* (Gao et al., 2026, [`arXiv:2612.25603v2`](https://arxiv.org/abs/2612.25603)) with 2,000-draw paired bootstrap 95% CIs, Macro-F1 + `UNPARSEABLE` sentinels, Non-Compensatory All-Aspect Pass gates (`benchmarks/eval_stats.py`), and zero-LLM `MPQ-1` split-hygiene, Receipt-Grounding / Anti-Rationalization, and `N_train >= 200` SFT eligibility validators (`scripts/audit_receipts.py`). On a patient-grouped Public Domain `ncbi/TrialGPT-Criterion-Annotations` split (`N_test=72`, eliminating `44/44` upstream patient leakage), **26B `Q4_K_M`** lifted exact accuracy over **E4B `Q8_0`** from `51.4% → 72.2%` (`+20.8pp [+6.9, +34.7]`, `0%` `UNPARSEABLE`, `100%` sentence bounds grounding, `4.18s` mean), while per-class recall exposed 26B's `0.00` F1 on `not applicable` and `30.8%` False-Eligible (All-Aspect Pass `FAIL`).
- **8-Arm Quantization Clinical-Fidelity Drift Audit (`medgemma-wbd`, [`quant_drift_matrix.md`](../benchmarks/results/quant_drift/quant_drift_matrix.md)):** Across E4B (`BF16` ref `14.0 GiB`, `Q8_0`, `Q4_K_M` `5.3 GiB`, `MLX-8bit`, `MLX-8bit+LoRA`) and 26B (`Q6_K` ref `21.6 GiB` at `5%` free RAM on 32 GiB M5, `Q4_K_M` `15.3 GiB`, `MLX-4bit`), **all 8 arms achieved `ZERO_DRIFT`** under Extract-Verify v1.2 (`6/6 = 100%`, `0%` False-READY, `100%` agreement vs. reference). E4B's out-of-corpus refusal miss (`0/1`) persists in lossless `BF16` (model capacity, not quantization), while **`26B Q4_K_M` matches `Q6_K` (`1/1` refusal, `8/9` parity)** with healthy RAM headroom.

**Key Insight (Four Local Options):** On a 32 GB Mac, **26B MoE 4-bit via `mlx-lm` (`45.3 tok/s`)** is 2.8× faster than dense E4B 8-bit (`15–17 tok/s`), while **26B MoE via `turbo-fieldfare` (`.gturbo`, `20.0–21.9 tok/s` in `2.15 GiB` peak footprint)** is now both faster *and* lower-RAM than dense E4B on macOS 26+ Metal 4 Macs. Pick **`turbo-fieldfare`** for ultra-low-RAM 26B, **`mlx-lm`** for max 26B text speed, **`llama-server` (`--jinja`)** for multi-tool agents / Genkit Go / OpenAI multimodal vision, and **`litert-lm` (`3.2 GB`)** for cross-platform edge, mobile, or macOS < 26.

---

## 4. Local Apple Silicon vs. Vertex AI (Gemini Platform) Tradeoffs

| Dimension | Local Apple Silicon (`litert-lm`, `llama-server`, `mlx-lm`, `LocalMgr`) | Google Cloud Vertex AI / Model Garden (VPC) |
| :--- | :--- | :--- |
| **PHI Residency & Privacy** | Data never leaves the workstation (ideal for offline clinics & local prototyping); device encryption & access controls are developer-managed. | Runs inside your institutional **VPC** with Cloud IAM, CMEK, audit logging, and HIPAA **BAA** eligibility. |
| **Precision & Fidelity** | Quantized (`4-bit` / `8-bit`) on 8–32 GB Macs; lossless `bfloat16` E4B on 24–32 GB+ and 26B on 64–96 GB+ Macs. | Native uncompressed **`bfloat16`** on A100/H100/L4 GPUs with zero quantization loss; reference baseline for fine-tuning. |
| **Latency & Concurrency** | Sub-second TTFT, `31–45 tok/s` single-user interactive decode; limited to 1–2 concurrent users per workstation. | Auto-scaling HTTPS endpoints for high-throughput multi-user serving and large-scale **batch prediction jobs**. |
| **Cost Profile** | **`$0` marginal inference cost** on existing Mac hardware; high value for dev, eval, and offline single-user workflows. | Pay-per-GPU-hour (online endpoints) or per-job (batch); best when SLA, BAA, and multi-user concurrency are required. |

---

## 5. Five-Minute Developer Quickstart & Known Gotchas

```bash
# 1. Accept HAI-DEF terms on Hugging Face, then authenticate
hf auth login

# 2. Install environment & run hardware-aware preflight + recommender
uv sync
uv run python scripts/preflight.py --recommend --modality multimodal --need-tools

# 3. Verify all 3 SOC-2018 29-1000 clinical tool-calling workflows
uv run pytest -v
```

### Real-World Friction Points Verified in This Repo
- **`litert-lm >= 0.20.1` required:** Earlier versions (`0.15.0`) fail on macOS Metal GPU (`STABLEHLO_COMPOSITE` ops unsupported). Run `uv tool upgrade litert-lm`.
- **Tool-response `"name"` field:** Include `"name": tool_name` on `role: "tool"` messages and omit `tools` on the synthesis turn to avoid a `litert-lm serve` conversation-cache hang.
- **Large HF downloads on macOS (>5 GB):** Prefix downloads with `HF_HUB_DISABLE_XET=1` to avoid signed `hf-xet` URL expiry.
- **Canonical HF repo casing & native HTTP `307` redirects:** Always use canonical mixed-case slugs (`google/medgemma-2-E4B-it`, `google/medgemma-2-26B-A4B-it`, `ggml-org/medgemma-2-E4B-it-GGUF`, `ggml-org/medgemma-2-26B-A4B-it-GGUF`; `litert-community/medgemma-2-e4b-it-litert-lm` is lowercase). Lowercase `google/` slugs return `HTTP 307`, causing native non-Python clients (`URLSession`, Go `net/http`, Rust `reqwest`) to strip `Authorization` and fail with false `401`s—preserve `Authorization` on same-origin `huggingface.co` redirects and strip on cross-origin CDN/S3 download hosts. For fine-grained tokens, enable **"Read access to contents of all public gated repos you can access"** and preflight with `/api/whoami-v2`.
- **Loopback proxy bypass:** If `HTTP_PROXY` is set in your shell, set `NO_PROXY=127.0.0.1,localhost` when calling local `llama-server` / `litert-lm serve` / `LocalMgr (:4891)`.
- **Gemma 4 modality order:** Always place `image_url` content items **before** `text` in multimodal chat messages.
- **Apple Silicon GPU vs. Neural Engine (ANE):** Every M1–M5 Mac has a hardware ANE, and **`macOS 27.0+`** unlocks Apple Core AI — **but** a model must also be exported with Core AI `NPU` graphs (`litert-lm describe` → `Text Backends: CPU GPU NPU`). Today's `medgemma-2-e4b-it.litertlm` only ships `CPU GPU` graphs, so passing `--backend npu` silently falls back to slower CPU (`18.4 tok/s` vs. `33.8 tok/s` Metal GPU on M5). Keep **`--backend gpu`** for MedGemma 2 E4B until a `*_coreai_*.litertlm` export ships.
- **Structured JSON & Reasoning Budgets (`medgemma-1em` / `medgemma-wbd`):** Never leave `<|channel>thought` unbounded on structured extraction endpoints. On **26B or E4B `llama-server` (`--jinja -np 1`)**, launch with **`--reasoning off --reasoning-budget 0`** and pass `response_format={"type": "json_schema", ...}` + `chat_template_kwargs={"enable_thinking": False}` (`6/6` `100%` on Stress v1, `0%` False-READY, `3.1×` fewer tokens, `22.7s` mean on 26B — older E4B GGUF templates ignore `enable_thinking=false` without the CLI flags). On **E4B `litert-lm 0.21`**, use **`--thinking-budget 512`** (`6/6` `100%` in `35.0s`, preventing `-1` unlimited `>180s` runaways).
