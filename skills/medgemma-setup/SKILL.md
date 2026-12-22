---
name: medgemma-setup
description: Guides AI coding agents and developers through setting up, probing hardware compatibility, and serving Google MedGemma 2 (26B-A4B MoE and E4B multimodal) locally on Apple Silicon or via Vertex AI, enforcing HAI-DEF non-diagnostic HITL guardrails and zero-PHI hygiene. Use when installing MedGemma 2, choosing between litert-lm, llama-server, mlx-lm, LocalMgr, and turbo-fieldfare, troubleshooting Gemma 4 tool calling or Metal GPU errors, or onboarding a new clinical AI workspace.
license: Apache-2.0
compatibility: Designed for macOS Apple Silicon (8-64+ GB unified RAM) with uv, huggingface-hub, litert-lm >= 0.20.1, llama-server, and/or mlx-lm; also covers Vertex AI handoff.
---

# MedGemma 2 Local Setup & Serving Skill

Use this skill to configure, verify, and serve **Google MedGemma 2** (`26B-A4B MoE` or `E4B` multimodal) with zero guesswork and strict clinical safety guardrails.

---

## 1. Non-Negotiable Clinical & Scope Guardrails

1. **HAI-DEF Non-Diagnostic Framing:** MedGemma 2 outputs are preliminary research/development artifacts — never use them directly for diagnosis, patient management, or treatment without institutional validation, regulatory review, and explicit clinician-in-the-loop (HITL) sign-off.
2. **Zero Real PHI:** Use only synthetic clinical vignettes, synthetic FHIR R4 bundles, and publicly licensed de-identified medical imaging samples (CC0 / CC BY-SA 4.0) during setup, benchmarking, and testing.
3. **Clinical vs. Preclinical Boundary:** Keep clinical AI workflows (SOC-2018 `29-1000`) in `medgemma`, cleanly separated from preclinical cellular perturbation models (`cellgemma`, SOC-2018 `19-1000`).

---

## 2. Step-by-Step Setup Procedure

### Step 1 — Verify Hugging Face HAI-DEF Access (Canonical Slugs & Fine-Grained Token)
Confirm the user has accepted the Health AI Developer Foundations Terms of Use on Hugging Face for the **canonical mixed-case** target repos (`google/medgemma-2-E4B-it`, `google/medgemma-2-26B-A4B-it`, `ggml-org/medgemma-2-E4B-it-GGUF`, `ggml-org/medgemma-2-26B-A4B-it-GGUF`, and/or lowercase `litert-community/medgemma-2-e4b-it-litert-lm`) and is authenticated (`hf auth login` or a read-only fine-grained token).

- **Non-developer fine-grained token checklist:** When creating a fine-grained token at `huggingface.co/settings/tokens/new?tokenType=fineGrained`, check **"Read access to contents of all public gated repos you can access"** (leave all write scopes unchecked), validate the token against `GET https://huggingface.co/api/whoami-v2`, and see [`references/runtime_recipes.md`](references/runtime_recipes.md#6-native-http-client-auth-http-307-redirects--non-developer-token-checklist) for `401` vs. `403` remediation and native HTTP `307` redirect handling.

### Step 2 — Run Hardware-Aware Preflight & Recommender
Always run the repo's calibrated preflight probe before downloading multi-GB weights:

```bash
uv sync
uv run python scripts/preflight.py --recommend --modality multimodal --need-tools
```

- Use `--model e4b|26b|auto`, `--modality text|multimodal`, and `--need-tools` to match the user's workload.
- Verify `memory_pressure -Q` free percentage is `>= 25%` and no competing local model servers (`TurboFieldfare|llama-server|mlx_lm|litert-lm|diffgemma`) are holding unified RAM.

### Step 3 — Select Runtime by Host Unified RAM
Calibrated from live Apple M5 benchmarks (`medgemma-9u4.1` & `medgemma-9u4.2`):

| Host RAM | Recommended Model & Runtime | Peak RAM | Notes |
| :--- | :--- | :---: | :--- |
| **8–16 GB (macOS 26+ 26B)** | **26B MoE via `turbo-fieldfare` (`.gturbo`, `--model medgemma2`)** | **`2.15 GiB`** | Live verified `20.0–21.9 tok/s` decode (`1.62 GiB` RSS); faster and lower RAM than E4B. |
| **8–16 GB (edge/imaging/macOS < 26)** | **E4B via `litert-lm` (`>= 0.20.1`)** | `3.2 GB` | Fastest cold-start 4/4 medical imaging (`11.7–14.8s`); cross-platform. |
| **16–24 GB (tools/vision)** | **E4B via `llama-server` (`Q4_K_M` `5.3 GiB` or `Q8_0` + `mmproj`, `--jinja`)** | `5.3–6.7 GB` | Single OpenAI server for text, 4/4 imaging & tools (`Q4_K_M` verified `ZERO_DRIFT` vs `BF16` under v1.2). |
| **32 GB+ (text speed)** | **26B MoE via `mlx-lm` (`4-bit affine g64`)** | `14.4 GB` | `45.3 tok/s` decode (`2.8x` faster than E4B 8-bit); text-only; `ZERO_DRIFT` vs `Q6_K` under v1.2. |
| **32 GB+ (tools/vision)** | **26B MoE via `llama-server` (`Q4_K_M`, `--jinja`)** | `15.3–17.2 GB` | `31.5 tok/s` decode, verified tools + `mmproj`, `ZERO_DRIFT` vs `Q6_K` (`Q6_K` `21.6 GiB` leaves only `5%` free RAM on 32 GB Macs). |
| **64 GB+** | **26B MoE `8-bit` / `Q8_0`** | `~25 GB` | Zero 4-bit quantization loss; full-precision `bfloat16` E4B (`~18 GB`) also fits. |

See [`references/runtime_recipes.md`](references/runtime_recipes.md) for exact download, import, and server launch commands across `litert-lm`, `llama-server`, `mlx-lm`, `LocalMgr`, and `turbo-fieldfare-dgem`.

### Step 4 — Start, Verify & Stop with the `Makefile`
Use the repo's PID-scoped [`Makefile`](../../Makefile) targets to manage the local server cleanly (enforces single-model-owner safety, `HF_HUB_DISABLE_XET=1`, and `NO_PROXY=127.0.0.1,localhost`):

```bash
make start-e4b    # or: make start-26b (32 GB+ Macs)
make status       # verify PID, /v1/models health, and memory_pressure
make smoke        # clinical text + CHA2DS2-VASc tool-calling smoke test
make workflows    # all 3 SOC-2018 29-1000 HITL workflows
make stop         # stop only the repo-managed server PID
```

---

## 3. Verified Troubleshooting & Field Gotchas

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| `STABLEHLO_COMPOSITE` unsupported on Metal GPU in `litert-lm` | Outdated `litert-lm` (`0.15.0`) | Run `uv tool upgrade litert-lm` (requires `>= 0.20.1`). |
| Empty `message.content`, truncated structured JSON, or missing tool call on MedGemma 2 | `<|channel>thought` reasoning exhausted `max_tokens` (multimodal + JSON consumed `~2,032` tokens on a 4.1 MB PA CXR in Caduceus field tests, truncating at `1536`), or older E4B GGUF template ignored `enable_thinking: false` | Set `max_tokens >= 1024` for short text, `>= 2048` for 26B MoE / multi-tool / structured JSON, and **`>= 3072` for multimodal + structured JSON**. For deterministic JSON extraction (`medgemma-1em`/`wbd`), launch `llama-server` with **`--reasoning off --reasoning-budget 0`** alongside `response_format=json_schema` + `chat_template_kwargs: {"enable_thinking": false}` (`6/6`, `3.1×` fewer tokens, `22.7s` on 26B), or use **`--thinking-budget 512`** on E4B `litert-lm 0.21` (`6/6`, `35.0s`). |
| `litert-lm serve` hangs on Turn 2 after tool execution | Conversation cache hit missing `name` on `role: "tool"` | Include `"name": tool_name` on `role: "tool"` messages and omit `tools` on the synthesis turn. |
| `400 Direct IP access is not allowed` on `127.0.0.1` | Shell `HTTP_PROXY` intercepting loopback | Set `NO_PROXY=127.0.0.1,localhost` or strip proxy env vars for local clients. |
| Hugging Face download >5 GB stalls or expires on macOS | Signed `hf-xet` URL timeout | Prefix downloads with `HF_HUB_DISABLE_XET=1`. |
| False `HTTP 401` or `403` in Swift (`URLSession`), Go (`net/http`), or Rust (`reqwest`) HF clients | Lowercase `google/` slug triggered `HTTP 307` redirect and client stripped `Authorization`, or fine-grained token missed gated-repo scope / HAI-DEF license gate | Use canonical mixed-case slugs (`google/medgemma-2-E4B-it`, `google/medgemma-2-26B-A4B-it`), preserve `Authorization` on same-origin `huggingface.co` redirects (strip on cross-origin CDN/S3), verify token via `/api/whoami-v2`, and enable **"Read access to contents of all public gated repos you can access"**. |
| Multimodal image ignored or degraded | Wrong Gemma 4 modality order | Place `image_url` content blocks **before** `text` in user messages. (`litert-lm serve :9379` natively supports OpenAI `image_url` data URLs on `/v1/chat/completions` — no CLI workaround needed!) |
