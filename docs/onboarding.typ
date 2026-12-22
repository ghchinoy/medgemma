#set page(
  paper: "us-letter",
  margin: (x: 0.72in, y: 0.72in),
  numbering: "1 / 1",
  footer: context [
    #set text(size: 8.5pt, fill: luma(110))
    MedGemma 2 Clinician & Developer Onboarding Guide #h(1fr) Page #counter(page).display("1 of 1", both: true)
  ],
)

#set text(font: "Helvetica Neue", size: 9.8pt, fill: rgb("#1f2428"))
#set par(leading: 0.62em, justify: false)
#set heading(numbering: "1.")

#show heading.where(level: 1): it => {
  v(0.7em)
  text(size: 13pt, weight: "bold", fill: rgb("#0f4c5c"), it)
  v(0.25em)
}

#show heading.where(level: 2): it => {
  v(0.5em)
  text(size: 10.8pt, weight: "bold", fill: rgb("#1b3a4b"), it)
  v(0.15em)
}

#let callout(title, accent, bg, body) = block(
  breakable: false,
  width: 100%,
  inset: (x: 10pt, y: 8pt),
  radius: 4pt,
  fill: bg,
  stroke: (left: 3pt + accent, rest: 0.5pt + accent.lighten(60%)),
)[
  #text(weight: "bold", fill: accent, size: 9.5pt)[#title] \
  #v(0.2em)
  #body
]

// Title Banner
#block(
  breakable: false,
  width: 100%,
  inset: (x: 14pt, y: 12pt),
  radius: 6pt,
  fill: rgb("#0f4c5c"),
)[
  #text(size: 17pt, weight: "bold", fill: white)[MedGemma 2 Clinician & Developer Onboarding Guide] \
  #v(0.25em)
  #text(size: 9.8pt, fill: rgb("#d8eef2"))[
    Local Apple Silicon Benchmarks, Clinical Safety Guardrails, SOC-2018 29-1000 Tool Calling, and Vertex AI Tradeoffs
  ]
]

#v(0.5em)

#callout(
  "HAI-DEF Non-Diagnostic Research Starting Point",
  rgb("#9a3412"),
  rgb("#fff7ed"),
)[
  MedGemma 2 is governed by Google's *Health AI Developer Foundations (HAI-DEF) Terms of Use* and Prohibited Use Policy. Outputs are preliminary and *not intended* to directly inform clinical diagnosis, patient management, treatment recommendations, or mental/behavioral health care without institutional validation, domain adaptation, regulatory review, and independent clinician verification.
]

= Overview & Clinical Scope Boundary

Built on *Gemma 4*, MedGemma 2 adds native chain-of-thought reasoning (`<|channel>thought`), structured tool calling, and source grounding with passage citations across two model sizes:

- *MedGemma 2 26B-A4B MoE* (`google/medgemma-2-26B-A4B-it`): 26B total parameters, approx. 4B active per token (approx. 58 GB `bfloat16`; 14.4--17.2 GB in 4-bit). Best for multi-step clinical reasoning, deterministic tool orchestration, and EHR/FHIR workflows.
- *MedGemma 2 E4B* (`google/medgemma-2-E4B-it` & `.litertlm`): Effective 4B multimodal model (approx. 18 GB `bfloat16`; 3.2 GB in 4/8-bit `.litertlm`; 6.6 GB in `Q8_0` GGUF + `mmproj`). Best for offline edge workstations, mobile devices, and low-RAM medical imaging.

*Strict Scope Separation:* This repository (`medgemma`) is scoped strictly to *SOC-2018 29-1000 (Healthcare Diagnosing or Treating Practitioners)* under clinician oversight. Preclinical cellular perturbation modeling (`cellgemma`, SOC-2018 19-1000 Life Scientists) remains strictly separated in its sibling repository.

= Clinical Safety Guardrails & Governance

Every developer and clinician prototype must enforce five non-negotiable guardrails:

+ *Clinician-in-the-Loop (HITL) Sign-Off:* Wrap every workflow output in an explicit verification checklist (`HITLGate`) before any clinical action. Never automate unsupervised orders.
+ *Deterministic Tooling for Arithmetic:* Never trust LLM mental math for clinical scores (`CHA2DS2-VASc`, `CURB-65`, `CKD-EPI 2021 eGFR`). Extract typed arguments and execute audited deterministic Python tools.
+ *Programmatic Citation Grounding:* Require `[Source: <id>]` tags on guideline answers and verify programmatically that every cited ID exists in retrieved passages (catching hallucinated citations).
+ *Zero Real PHI in Dev/Eval:* Use only synthetic vignettes, synthetic FHIR R4 bundles, and publicly licensed de-identified medical images (CC0 / CC BY-SA 4.0) during development and benchmarking.
+ *Quantization & Reasoning-Budget Hygiene:* Validate quantized builds against a reference set and set `max_tokens >= 1024` (`>= 2048` for 26B/tools; `>= 3072` for multimodal structured JSON) so `<|channel>thought` reasoning completes before emitting answers or tool calls.

#pagebreak()

= Empirical Apple Silicon Benchmarks (32 GiB Apple M5)

Measured live on an *Apple M5 (32 GiB unified RAM, macOS 26.7.3)* with zero competing model servers:

== MedGemma 2 26B-A4B MoE Feasibility (`medgemma-9u4.1`)

#block(breakable: false, width: 100%)[
  #set text(size: 8.6pt)
  #table(
    columns: (1.5fr, 1.8fr, 0.9fr, 0.85fr, 0.85fr, 1.15fr, 0.95fr),
    inset: 4pt,
    stroke: 0.5pt + luma(200),
    fill: (_, y) => if y == 0 { rgb("#e8f1f3") } else { none },
    [*Runtime*], [*Format / Quant*], [*Peak RAM*], [*Prefill*], [*Decode*], [*Tool Calling*], [*Verdict*],
    [`mlx-lm`], [MLX 4-bit affine (`g64`, 8-bit router)], [*14.44 GB*], [*322.5*], [*45.3*], [CLI / server], [*GO*],
    [`llama-server`], [GGUF `Q4_K_M` (`--jinja`)], [17.17 GB], [287.2], [31.5], [*PASS* (10.7s)], [*GO*],
    [`turbo-fieldfare`], [`.gturbo` SSD-streaming (`--model medgemma2`)], [*2.15 GiB*], [--], [*20.0--21.9*], [CLI / Server], [*GO*],
  )
]

#v(0.2em)
#text(size: 8.5pt, fill: luma(90))[
  Note: Prefill and Decode are in `tok/s`. `turbo-fieldfare` (`feat/medgemma2-4bit-preset` \@ `41f14e7`, Swift 6.3.3, prefetch off, 16 cache slots) measured 21.91 tok/s raw (2.14 GiB footprint) and 20.00 tok/s clinical vignette (2.15 GiB footprint, 1.62 GiB RSS, clean `endOfTurn`).
]

== MedGemma 2 E4B Text & Medical Imaging (`medgemma-9u4.2`)

#block(breakable: false, width: 100%)[
  #set text(size: 8.6pt)
  #table(
    columns: (1.25fr, 1.5fr, 1.25fr, 1.55fr, 0.95fr, 0.95fr, 0.85fr),
    inset: 4pt,
    stroke: 0.5pt + luma(200),
    fill: (_, y) => if y == 0 { rgb("#e8f1f3") } else { none },
    [*Runtime*], [*Format*], [*Text (2 cases)*], [*Imaging (4 modalities)*], [*Prefill*], [*Decode*], [*RAM*],
    [`litert-lm` v0.20.1], [`4/8-bit .litertlm`], [*2/2 PASS* (14--39s)], [*4/4 PASS* (11.7--14.8s)], [--], [13.3--15.7], [*3.2 GB*],
    [`llama-server`], [`Q8_0` + `mmproj`], [*2/2 PASS* (42--61s)], [*4/4 PASS* (29.2--48.5s)], [*221--336*], [12.8--16.6], [6.7 GB],
    [`mlx-lm`], [`MLX 8-bit`], [*2/2 PASS* (50--51s)], [SKIP (text-only)], [116--132], [*15.3--17.1*], [8.2 GB],
  )
]

== E4B vs. 26B Deep-Dive Comparisons (`medgemma-a51`, `medgemma-ale`, `medgemma-wbd`)

#block(width: 100%)[
  #set text(size: 9.0pt)
  #set par(leading: 0.56em)
  - *9-Case Clinical & Tool-Calling Parity:* `26B-llama-Q4` (8/9, 28.7s) and `E4B-llama-Q8` (8/9, 35.1s) nailed 4/4 calculators (`E4B-litert`: 7/9), but *only 26B MoE passed out-of-corpus refusal (100% vs 0% on E4B)*.
  - *Long-Context EHR TTFT (100 to 4K tok):* `mlx-lm` 26B led (`0.45s` to `5.77s`, `1,040 tok/s` prefill), ahead of `llama-e4b` (`0.52s` to `6.23s`) and `llama-26b` (`0.63s` to `9.33s`); `turbo-fieldfare` passed all 3 tiers; `litert-e4b` warned at `4K`.
  - *26B + `mmproj` vs. E4B Vision:* `26B Q4_K_M + mmproj` passed 4/4 modalities in *16.6--23.9s* (`31 tok/s`) -- approx. 2x faster than E4B `Q8_0 + mmproj` (29.2--48.5s).
  - *LiteRT-LM v0.21 & Antigravity SDK (`medgemma-at4`/`ayd`):* On M5 (`macOS 27.3`), `litert-lm-nightly 0.21.0` hits *3,278 tok/s prefill / 33.8 tok/s decode* on E4B Metal GPU (>2x `0.20.1`), and `examples/agy-sdk-local/` runs offline E4B text + CXR. Apple Core AI ANE is live on `macOS 27.3` (`54.2 tok/s` on `gemma-4-E2B_coreai`), while MedGemma 2 E4B awaits a `*_coreai_*.litertlm` export.
  - *Split Verification & Trust Calibration (`medgemma-l88`):* Grounded 4-state extraction (`workflows/extract_verify.py`) + declarative checklists achieved *0% False-READY* and *100% verbatim span grounding* on 12 synthetic cases (`12/12` post-v1.1, zero fine-tuning), while showing raw confidence (`1.00` even on misses) must never replace span gates + HITL.
  - *Statistical Calibration & Public TrialGPT Bridge (`medgemma-ale`, `arXiv:2612.25603v2`):* Adds 2,000-draw paired bootstrap 95% CIs, Macro-F1 + `UNPARSEABLE` sentinel, All-Aspect Pass (`benchmarks/eval_stats.py`), and zero-LLM `MPQ-1`, Receipt-Grounding, and `N_train >= 200` SFT validators (`scripts/audit_receipts.py`). On patient-grouped `ncbi/TrialGPT` (`N=72`, removing 44/44 leakage), *26B `Q4_K_M`* beat *E4B `Q8_0`* (*51.4% to 72.2%*, `+20.8pp [+6.9, +34.7]`, `0%` `UNPARSEABLE`, `4.18s`), while per-class recall exposed `0.00` F1 on `not applicable` (`30.8%` False-Eligible, `FAIL`).
  - *8-Arm Quantization Clinical-Fidelity Drift (`medgemma-wbd`):* Across E4B (`BF16` `14.0 GiB`, `Q8_0`, `Q4_K_M` `5.3 GiB`, `MLX-8bit`, `LoRA`) and 26B (`Q6_K` `21.6 GiB` at `5%` free RAM on 32 GiB M5, `Q4_K_M` `15.3 GiB`, `MLX-4bit`), *all 8 arms hit `ZERO_DRIFT`* under v1.2 (`6/6`, `0%` False-READY, `100%` agreement). E4B's refusal miss (`0/1`) persists in lossless `BF16` (capacity, not quantization), while `26B Q4_K_M` matches `Q6_K` (`1/1` refusal, `8/9`).
]

#pagebreak()

#callout(
  "Key Hardware Selection Insight — Four Local Options",
  rgb("#0f4c5c"),
  rgb("#f0f7f9"),
)[
  On macOS 26+ Apple Silicon, *26B MoE via `turbo-fieldfare` (20.0--21.9 tok/s in 2.15 GiB)* is now both faster and lower-RAM than dense *E4B (13--17 tok/s, 3.2--8.2 GB)*. Pick *`turbo-fieldfare`* for 8--16 GB or multitasking 26B, *`mlx-lm` (45.3 tok/s)* for max 32 GB+ text speed, *`llama-server` (`--jinja`)* for multi-tool agents / Genkit Go / OpenAI vision, and *`litert-lm` (3.2 GB)* for cross-platform edge or macOS < 26. Run `uv run python scripts/preflight.py --recommend` for an automated pick.
]

= Local Apple Silicon vs. Vertex AI (Gemini Platform)

#block(breakable: false, width: 100%)[
  #set text(size: 8.8pt)
  #table(
    columns: (1.25fr, 2.3fr, 2.3fr),
    inset: 6pt,
    stroke: 0.5pt + luma(200),
    fill: (_, y) => if y == 0 { rgb("#e8f1f3") } else { none },
    [*Dimension*], [*Local Apple Silicon (`litert-lm` / `llama-server` / `mlx-lm` / `LocalMgr`)*], [*Google Cloud Vertex AI / Model Garden (VPC)*],
    [*PHI & Privacy*], [Data stays 100% on-device (offline clinics & local dev); workstation encryption and access controls are user-managed.], [Runs inside institutional *VPC* with Cloud IAM, CMEK, audit logs, and HIPAA *BAA* eligibility.],
    [*Precision*], [4-bit / 8-bit quantized on 8--32 GB Macs; uncompressed `bfloat16` E4B on 24--32 GB+ and 26B on 64--96 GB+.], [Native uncompressed *`bfloat16`* on A100/H100/L4 GPUs; gold-standard baseline for fine-tuning.],
    [*Scale & SLA*], [Single-user interactive (31--45 tok/s); best for 1--2 local users and prototyping.], [Auto-scaling HTTPS endpoints, multi-user concurrency, SLA, and large-scale batch prediction jobs.],
    [*Cost*], [*\$0 marginal inference cost* on existing Apple Silicon hardware.], [Pay-per-GPU-hour (online) or per-job (batch); justified for production multi-user clinical apps.],
  )
]

= Five-Minute Quickstart & Verified Gotchas

#block(breakable: false, width: 100%, inset: 8pt, radius: 4pt, fill: luma(246), stroke: 0.5pt + luma(210))[
  #set text(font: "Menlo", size: 8.3pt)
  ```bash
  hf auth login
  uv sync
  uv run python scripts/preflight.py --recommend --modality multimodal --need-tools
  uv run pytest -v
  ```
]

*Verified Field Gotchas:*
#block(width: 100%)[
  #set text(size: 9.2pt)
  #set par(leading: 0.56em)
  - *`litert-lm >= 0.20.1` required:* Version `0.15.0` fails on macOS Metal GPU (`STABLEHLO_COMPOSITE` ops unsupported). Upgrade with `uv tool upgrade litert-lm`.
  - *Tool-response `"name"` field:* Always include `"name": tool_name` in `role: "tool"` messages and omit `tools` on the synthesis turn to avoid a `litert-lm serve` cache hang.
  - *Downloads >5 GB & native HF `307` redirects:* Set `HF_HUB_DISABLE_XET=1` on macOS. Use canonical mixed-case slugs (`google/medgemma-2-E4B-it`, `google/medgemma-2-26B-A4B-it`, `ggml-org/medgemma-2-*-GGUF`)—lowercase `google/` slugs return `HTTP 307` and native clients (`URLSession`, `net/http`, `reqwest`) strip `Authorization` by default (preserve on same-origin `huggingface.co`, strip on CDN/S3). Fine-grained tokens require *"Read access to contents of all public gated repos you can access"* (verify via `/api/whoami-v2`).
  - *Loopback proxy bypass & modality order:* Set `NO_PROXY=127.0.0.1,localhost` if `HTTP_PROXY` is active, and place `image_url` items *before* `text` in multimodal chat messages.
  - *Apple Silicon GPU vs. Neural Engine (ANE):* All M1--M5 Macs have an ANE and `macOS 27+` unlocks Apple Core AI, *but* `medgemma-2-e4b-it.litertlm` currently ships `CPU GPU` graphs only (`--backend npu` silently falls back to 18.4 tok/s CPU vs. 33.8 tok/s Metal GPU on M5). Check `litert-lm describe` and keep `--backend gpu` until a `*_coreai_*.litertlm` MedGemma export ships.
  - *Structured JSON & Reasoning Budgets (`medgemma-1em`/`wbd`):* On *`llama-server` (`--jinja -np 1`)*, launch with `--reasoning off --reasoning-budget 0` and pass `response_format=json_schema` + `enable_thinking: false` (6/6 Stress v1, 0% False-READY, 3.1x fewer tokens, 22.7s on 26B; older E4B GGUF templates ignore `enable_thinking: false` without CLI flags). On *E4B `litert-lm 0.21`*, use `--thinking-budget 512` (6/6 in 35.0s).
]
