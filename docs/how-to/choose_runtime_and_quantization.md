# How to Choose an Apple Silicon Runtime, Quantization Tier & Thinking Budget

> **HAI-DEF Non-Diagnostic Notice (`SOC-2018 29-1000`):** Runtime and quantization choices documented here support local research and clinician-in-the-loop (`HITLGate`) review workflows. Never process real PHI on unapproved hardware, and always validate safety gates on synthetic fixtures before deployment.

**Goal:** Select the optimal Apple Silicon runtime, quantization tier, and thinking/reasoning budget for your Mac's unified RAM and clinical workload (`E4B` vs. `26B-A4B MoE` vs. Vertex AI `bfloat16`).

---

## 1. Run Dynamic Hardware Preflight First

Do not guess RAM headroom or hardcode local checkout paths. Probe your Mac directly with [`scripts/preflight.py`](../../scripts/preflight.py):

```bash
# Auto-select model & runtime for text workloads
uv run python scripts/preflight.py --recommend

# Specify workload constraints explicitly
uv run python scripts/preflight.py --recommend --model 26b --modality multimodal --need-tools
uv run python scripts/preflight.py --recommend --model e4b --modality text --offline --json
```

> **macOS Download Hygiene:** Prefix all Hugging Face downloads larger than `5 GB` with `HF_HUB_DISABLE_XET=1` to prevent signed `hf-xet` URLs from expiring mid-transfer. Set `NO_PROXY=127.0.0.1,localhost` when calling loopback servers (`:9379`, `:8091`, `:8092`, `:4891`) if `HTTP_PROXY` is set.

---

## 2. Decision Matrix by Unified RAM & Workload

| Unified RAM | Workload | Recommended Primary Runtime | Model / Quant | Expected RAM & Verified M5 Telemetry | Fallback |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **8–16 GiB** | E4B text or multimodal | **`litert-lm`** (`>= 0.20.1`, `--backend=gpu`) | `litert-community/medgemma-2-e4b-it-litert-lm` | `3.18–3.21 GB`; `13.3–15.7 tok/s` text, `11.7–14.8s` imaging cold CLI | `llama-server` E4B `Q4_K_M` + `mmproj` |
| **8–16 GiB** *(macOS 26+ Metal 4)* | 26B MoE text | **`turbo-fieldfare`** (`.gturbo` SSD-streaming) | `nativ-community/medgemma-2-26B-A4B-it-4bit` (repacked) | `2.14–2.15 GiB` footprint (`1.45–1.62 GiB` RSS); `20.00–21.91 tok/s` decode | `litert-lm` E4B (`~3.2 GB`) |
| **8–16 GiB** *(macOS < 26)* | 26B MoE | **NO-GO** for 26B | Use E4B instead | In-RAM 26B (`14.4–17.2 GB`) swaps; Metal 4 unavailable | `litert-lm` E4B (`~3.2 GB`) |
| **16–24 GiB** | E4B multimodal or tool calling | **`llama-server`** (`--jinja -np 1`) | `ggml-org/medgemma-2-E4B-it-GGUF` (`Q8_0` + `mmproj`) | `6.62–6.71 GB` RSS; `220–335` prefill / `12.8–16.6` decode tok/s; 4/4 imaging | `litert-lm` E4B (`~3.2 GB`) |
| **24 GiB** *(tight headroom)* | 26B MoE | `mlx-lm` (text) or `llama-server` (`Q4_K_M`, tools/vision) | `26B-A4B-it-4bit` / `Q4_K_M` | `14.4–17.2 GB`; close heavy apps & watch `memory_pressure -Q` | `turbo-fieldfare` (`~2.15 GiB`) |
| **32 GiB+** | 26B text-only (speed leader) | **`mlx-lm`** | `nativ-community/medgemma-2-26B-A4B-it-4bit` | `14.44 GB` Metal; `45.3 tok/s` decode, up to `1040 tok/s` prefill | `llama-server` 26B `Q4_K_M` |
| **32 GiB+** | 26B tools or multimodal | **`llama-server`** (`--jinja -np 1`) | `ggml-org/medgemma-2-26B-A4B-it-GGUF` (`Q4_K_M`) | `17.17 GB` RSS; `287–702` prefill / `31 tok/s` decode; `7/7` tool accuracy | `mlx-lm` 26B 4-bit (text-only) |
| **36–48 GiB** | 26B higher precision | `llama-server` (`Q6_K`) | `ggml-org/medgemma-2-26B-A4B-it-GGUF` (`Q6_K`) | `~22.6 GB` unified RAM; `46.9 tok/s` decode (`48 GiB` M4 Pro) | `llama-server` 26B `Q4_K_M` |
| **64 GiB+** | 26B near-lossless | `mlx-lm` `8-bit` or `llama-server` `Q8_0` | `26B-A4B-it-8bit` / `Q8_0` | `~25 GB` | `llama-server` 26B `Q6_K` |

**Optional unified gateway — [`LocalMgr`](https://github.com/ghchinoy/localmgr):** Fronts `llama-server`, `mlx_lm.server`, `litert-lm`, and experimental `TurboFieldfareServer` behind `http://127.0.0.1:4891/v1` with kernel memory-pressure hooks. Point `MEDGEMMA_BASE_URL=http://127.0.0.1:4891/v1` to switch runtimes transparently.

> **Apple Silicon GPU vs. NPU (`litert-lm`):** Even on macOS 27+ with `litert-lm >= 0.21`, the published `medgemma-2-e4b-it.litertlm` declares `Text Backends: CPU GPU` only. Passing `--backend=npu` silently falls back to slower CPU (`18.4 tok/s` vs. `33.8 tok/s` Metal GPU on M5). Always keep `--backend=gpu` until a `*_coreai_*.litertlm` export ships.

---

## 3. Verified Quantization Clinical-Fidelity Envelope (`medgemma-wbd`)

From the live 8-arm Apple M5 drift audit ([`benchmarks/results/quant_drift/quant_drift_matrix.md`](../../benchmarks/results/quant_drift/quant_drift_matrix.md), `N_test = 6`, paired bootstrap 2,000 draws; see small-sample disclaimer in receipt):

| Family | Arm | Footprint | Stress v1 Routing | Macro-F1 | False-READY | Conflicts | Span Grounding | Parity (9 cases) | Refusal | Stress Lat (s) | Drift Verdict |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| E4B | `E4B-GGUF-BF16` | `14.0 GiB` (MP 15%) | `6/6 (100.0%)` | `1.0000` | `0.0%` | `2/2` | `100.0%` | `8/9 (88.9%)` | `0/1` | `86.31` | `REFERENCE (PASS)` |
| E4B | `E4B-GGUF-Q8_0` | `7.5 GiB` (MP 22%) | `6/6 (100.0%)` | `1.0000` | `0.0%` | `2/2` | `100.0%` | `8/9 (88.9%)` | `0/1` | `52.46` | `ZERO_DRIFT` |
| E4B | `E4B-GGUF-Q4_K_M` | `5.3 GiB` | `6/6 (100.0%)` | `1.0000` | `0.0%` | `2/2` | `100.0%` | `8/9 (88.9%)` | `0/1` | `33.03` | `ZERO_DRIFT` |
| E4B | `E4B-MLX-8bit` | `8.2 GB` | `6/6 (100.0%)` | `1.0000` | `0.0%` | `2/2` | `100.0%` | — | — | `35.23` | `ZERO_DRIFT` |
| E4B | `E4B-MLX-8bit-LoRA` | `8.2 GB + LoRA` | `6/6 (100.0%)` | `1.0000` | `0.0%` | `2/2` | `100.0%` | — | — | `45.06` | `ZERO_DRIFT` |
| 26B | `26B-GGUF-Q6_K` | `21.6 GiB` (MP 5%) | `6/6 (100.0%)` | `1.0000` | `0.0%` | `2/2` | `100.0%` | `8/9 (88.9%)` | `1/1` | `37.13` | `REFERENCE (PASS)` |
| 26B | `26B-GGUF-Q4_K_M` | `15.3 GiB` (MP 13%) | `6/6 (100.0%)` | `1.0000` | `0.0%` | `2/2` | `100.0%` | `8/9 (88.9%)` | `1/1` | `37.22` | `ZERO_DRIFT` |
| 26B | `26B-MLX-4bit` | `14.4 GB` | `6/6 (100.0%)` | `1.0000` | `0.0%` | `2/2` | `100.0%` | — | — | `26.99` | `ZERO_DRIFT` |

**Practical takeaway:** Under Extract-Verify v1.2, **`Q4_K_M` exhibits `ZERO_DRIFT`** vs. lossless `BF16` (E4B) and `Q6_K` (26B). E4B's out-of-corpus refusal miss (`0/1`) persists even in lossless `BF16` — it is a **model capacity** limit, not quantization drift. On 32 GiB Macs, prefer `26B Q4_K_M` (`15.3 GiB`, MP `13%`) over `26B Q6_K` (`21.6 GiB`, MP `5%`).

### Cross-Runtime Structured JSON Parity & `-np 1` KV Savings (`medgemma-1cx` + `medgemma-tf4`)

Head-to-head Apple M5 testing across **`mlx-guided-server` (XGrammar)**, **`llama-server` (GBNF)**, **`mlx-lm`**, and **`litert-lm`** on `abstention_stress_v1.json` ([`runtime_json_parity.md`](../../benchmarks/results/runtime_json_parity/runtime_json_parity.md)):
- **All 7 arms cleared `All-Aspect PASS`** (`6/6 = 100%` routing, `0.0%` parse error, `100.0%` verbatim span retention, `0.0%` False-READY, `2/2` conflicts).
- **Speed & TTFT tradeoffs:** **`26B mlx-guided-server` (XGrammar `fastForward: true`) is the fastest overall (`96.6s`, `16.1s/case`, `14.53 GiB` `phys_footprint` — `1.77×` faster than `llama-server` 26B `171.3s` and `1.23×` faster than Python `mlx_lm.server` `118.8s`)**; `llama-server` (`-ngl 99 -np 1 --jinja --reasoning off --reasoning-budget 0`) delivered the lowest TTFT (`0.24–0.25s`) and fastest E4B suite (`161.1s` vs. `172.2s` E4B `mlx-guided-server` / `232.5s` LiteRT-LM / `237.1s` Python MLX); `litert-lm` E4B kept the lowest RAM pressure (`4.42 GiB` RSS, `58%` MP free).
- **Public-Benchmark XGrammar Proof (`ncbi/TrialGPT`, `N_test = 92`):** On blind TrialGPT ([`spike_mlx_guided_trialgpt.md`](../../benchmarks/results/specializer/spike_mlx_guided_trialgpt.md)), `mlx-guided-server` eliminated unconstrained Python `mlx_lm.server`'s **`21.7% → 0.0%` `UNPARSEABLE`**, clearing zero-training `All-Aspect PASS` on `E4B 8-bit` (`3.37×` faster than Python MLX) and hitting `0.6752` Macro-F1 on `26B 4-bit` (`238.9s`).
- **Why `-np 1` is mandatory on single-user `llama-server` desktops:** At `8,192` tokens/slot, `-np 1 -c 8192` saved **`504 MiB` KV** on `E4B Q4_K_M` (`672 → 168 MiB`) and **`1,380 MiB` KV** on `26B Q4_K_M` (`1,840 → 460 MiB`, lifting free RAM `8% → 13%`), while preventing the silent `-np 4 -c 8192` → `n_ctx_slot = 2048` truncation trap.

---

## 4. Choose Your Thinking / Reasoning Budget & `max_tokens`

| Workload | Runtime Flags | API Settings | Why |
| :--- | :--- | :--- | :--- |
| **Deterministic structured JSON extraction** (`llama-server`) | `-ngl 99 -np 1 -c 8192 --jinja --reasoning off --reasoning-budget 0` | `response_format={"type": "json_schema", ...}` + `chat_template_kwargs={"enable_thinking": false}`, `max_tokens >= 1024` (`2048` for 26B/multi-tool) | Saves `504–1,380 MiB` KV vs `-np 4`, cuts output tokens **3.1×** (`1,928 → 626`), `0.24–0.25s` TTFT, `0.0%` parse errors, `6/6` `100%` on `abstention_stress_v1`. Older E4B GGUF templates ignore `enable_thinking=false` without the CLI flags. |
| **Bounded reasoning extraction** (`litert-lm >= 0.21`) | `litert-lm run ... --backend=gpu --thinking-budget 512` | `max_tokens >= 1024` | Avoids runaway `<|channel>thought` loops while preserving short verification reasoning. |
| **Multimodal + structured JSON** (`litert-lm serve` or `llama-server --mmproj`) | Place `image_url` content block **before** `text` | **`max_tokens >= 3072`** | Field tests observed `~2,032` output tokens on a `4.1 MB` PA CXR via `litert-lm serve :9379` (truncating at `1536`). |
| **Tool-calling Turn 2** (any runtime) | Include `"name": tool_name` on `role: "tool"` messages | Omit `tools` on synthesis turn | Avoids a `litert-lm serve` conversation-cache hang. |

Exact copy-paste launch commands for every runtime live in [`skills/medgemma-setup/references/runtime_recipes.md`](../../skills/medgemma-setup/references/runtime_recipes.md).

---

## 5. When to Escalate: `E4B` → `26B-A4B` → Vertex AI `bfloat16`

Use this checklist rather than tuning harder on an under-capacity model:

1. **Stay on `E4B` (`Q4_K_M` / `Q8_0` / `litert-lm`):**
   - Tight RAM (`8–16 GiB` without Metal 4), single-image bedside checks, or structured Extract-Verify checklists where programmatic span/citation gates catch missing facts.
2. **Escalate to `26B-A4B MoE` (`Q4_K_M` / `MLX-4bit` / `turbo-fieldfare`):**
   - High-stakes **out-of-corpus refusal** is required (`26B` scored `1/1` vs. `E4B` `0/1` even in `BF16`).
   - `4K+` token EHR notes (`litert-e4b` warned at 4K; `26B mlx-lm` hits `5.77s` TTFT).
   - `E4B` with thinking disabled hits a capacity floor (e.g., Gate 2 `PubMedQA` `N_test = 300`: `maybe` F1 stalled at `~0.21` even after `class_weighted` LoRA — see [`gate2_pubmedqa_replication.md`](../../benchmarks/results/specializer/gate2_pubmedqa_replication.md)).
3. **Escalate to Vertex AI `bfloat16`:**
   - Institutional multi-user concurrency or **HIPAA BAA** PHI residency requirements.
   - Lossless full-precision reference validation or larger batch evaluations exceeding single-Mac thermal/RAM envelopes.

---

## Related Guides
- [`skills/medgemma-setup/references/runtime_recipes.md`](../../skills/medgemma-setup/references/runtime_recipes.md) — Exact launch recipes & HF auth/redirect rules
- [`benchmarks/results/quant_drift/quant_drift_matrix.md`](../../benchmarks/results/quant_drift/quant_drift_matrix.md) — Full 8-arm quantization drift receipt
- [`docs/onboarding.md`](../onboarding.md) — Hardware & deployment onboarding overview
- [`docs/how-to/run_safe_mlx_lora_tuning.md`](run_safe_mlx_lora_tuning.md) — Safe MLX LoRA tuning once Rungs 1–3 are exhausted
- [`docs/how-to/embed_local_llama_server_desktop.md`](embed_local_llama_server_desktop.md) — Bundling, signing & notarizing local `llama-server` in a native macOS app
- [`docs/how-to/embed_local_mlx_guided_server_desktop.md`](embed_local_mlx_guided_server_desktop.md) — Bundling `mlx-guided-server` (XGrammar MLX) + `mlx-swift_Cmlx.bundle` in a native macOS app
