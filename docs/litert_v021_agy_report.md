# LiteRT-LM v0.21 Desktop Accelerators & Antigravity SDK — MedGemma 2 Comparative Report (`medgemma-at4`)

> **Non-Diagnostic Research Framing (HAI-DEF):** All evaluations used synthetic clinical prompts and publicly licensed de-identified medical imaging samples (CC0). Zero real PHI. Independent clinician verification is mandatory before any clinical use.

## References Evaluated
1. Google Developers Blog (Dec 17, 2026): [*Run Gemma 4 faster on desktop with new LiteRT accelerators*](https://developers.googleblog.com/run-gemma-4-faster-on-desktop-with-new-litert-accelerators/) — NVIDIA TensorRT-RTX 1.7, Apple Core AI (Neural Engine), and Intel OpenVINO NPU backends.
2. Google AI Edge Docs: [*LiteRT-LM Integration with Google Antigravity SDK*](https://developers.google.com/edge/litert-lm/integrations/antigravity) — `LiteRTAgentConfig`, `litert-lm-nightly` (v0.21.0 preview), MTP speculative decoding, and `from_file()` vision support.

---

## 1. Executive Conclusions (Go / No-Go on Apple M5 · macOS 26.7.3 → 27.3)

| Area | Empirical Finding (Dec 19, 2026) | Verdict |
| :--- | :--- | :--- |
| **Antigravity SDK + Local E4B (`LiteRTAgentConfig`)** | `google-antigravity==0.1.24` + `litert-lm-nightly==0.21.0.dev20261217` ran **100% offline, zero-server** on cached `medgemma-2-e4b-it.litertlm` (`backend="gpu"`): clinical text **PASS** (`42.8s`) and CXR `from_file()` multimodal **PASS** (`54.1s`). | **GO** *(use isolated `.venv` to avoid `0.20.1` collisions)* |
| **`litert-lm-nightly` (`0.21.0`) Metal GPU Speedup vs. `0.20.1`** | Clean-host M5 (`macOS 27.3`) hit **`3,277.6 tok/s` prefill (`108 ms` TTFT) and `33.82 tok/s` decode** (>2× `0.20.1`'s `13.3–15.7 tok/s`), cutting short/medium synthetic EHR latency **~2.0–2.1×** (`35.99s → 17.61s`, `45.36s → 21.32s`). | **GO (Preview)** *(still requires `max_tokens >= 1024–2048` for `<\|channel>thought`)* |
| **`4K`-Token Long-Context EHR on `litert-lm`** | `long` (`~4,050` approx. tok + system prompt) still rejected in `0.47s` under default `4096` KV-cache limit on GPU. | **NO-GO for 4K+ EHR** *(use `mlx-lm` `5.77s` or `llama-server` `6.23–9.33s`)* |
| **Apple Core AI (Neural Engine / ANE) — Validated on `macOS 27.3`** | `ai-edge-litert-sdk-apple-coreai==2.5.0` requires **`macOS 27.0+`** (`macosx_27_0_arm64`). Verified live on M5 `macOS 27.3`: **`6,564.6 tok/s` prefill, `54.15 tok/s` decode, `38–58 ms` TTFT** on `gemma-4-E2B-it_coreai_4k.litertlm`. **However**, published `medgemma-2-e4b-it.litertlm` lacks Core AI `TF_LITE_AUX` graphs and silently falls back to CPU (`18.43 tok/s`). | **STACK LIVE · MODEL WATCHLIST** *(keep `--backend gpu` for MedGemma 2 E4B until `*_coreai_*.litertlm` ships)* |
| **MTP Speculative Decoding (`--speculative-decoding=on`)** | Failed with `NOT_FOUND: tf_lite_mtp_drafter not found in the model` on `litert-community/medgemma-2-e4b-it-litert-lm` (`rev 077ef7b1dc`). Confirmed functional on `gemma-4-E2B-it_coreai_4k.litertlm` (`Speculative Decoding: YES`). | **BLOCKED ON MEDGEMMA CHECKPOINT** *(no drafter bundled yet)* |
| **MedGemma 2 26B `.litertlm` (TensorRT-RTX / OpenVINO)** | `litert-community/gemma-4-26B-A4B-it-litert-lm` is published, but **`medgemma-2-26B-A4B-it-litert-lm` is not yet published** on Hugging Face. | **WATCHLIST** ([Issue #5](https://github.com/ghchinoy/medgemma/issues/5)) |

---

## 2. Empirical Comparative Tables (32 GiB Apple M5)

### A. `litert-lm` Stable (`0.20.1`) vs. Nightly (`0.21.0.dev20261217`) on Synthetic EHR Tiers
Receipts: [`bench_long_context.md`](../benchmarks/results/bench_long_context.md) vs. [`spike_litert_v021/bench_long_context.md`](../benchmarks/results/spike_litert_v021/bench_long_context.md)

| Tier | Approx. Prompt | `litert-lm 0.20.1` | `litert-lm 0.21.0` Nightly | `mlx-lm` 26B 4-bit | `llama-server` E4B `Q8_0` | `llama-server` 26B `Q4_K_M` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`short`** | `~109 tok` | `35.99s` (PASS) | **`17.61s`** *(2.0× faster; CoT cap at 256)* | **`0.45s` TTFT** | `0.52s` TTFT | `0.63s` TTFT |
| **`medium`** | `~2,080 tok` | `45.36s` (PASS) | **`21.32s`** *(2.1× faster; CoT cap at 256)* | **`2.94s` TTFT** | `3.23s` TTFT | `4.52s` TTFT |
| **`long`** | `~4,050 tok` | `WARN` | `WARN` (`0.47s`, >4096 KV cap) | **`5.77s` TTFT** | `6.23s` TTFT | `9.33s` TTFT |

### B. Local Agent Architecture Comparison: Antigravity SDK vs. Genkit Go

| Dimension | Antigravity SDK ([`examples/agy-sdk-local/`](../examples/agy-sdk-local/)) | Genkit Go ([`examples/genkit-go/`](../examples/genkit-go/)) |
| :--- | :--- | :--- |
| **Model & Runtime** | MedGemma 2 E4B · `LiteRTAgentConfig` (`litert-lm-nightly`, `~3.2–6.4 GB`) | MedGemma 2 26B `Q4_K_M` · `compat_oai` (`llama-server --jinja`, `~17.2 GB`) |
| **Server Lifecycle** | **Zero-server** (SDK auto-manages loopback LiteRT engine) | External (`make start-26b` / `make stop` or `LocalMgr :4891`) |
| **Multimodal Vision** | **Native** (`from_file("cxr_pa.png")`, `54.1s` cold end-to-end PASS) | Text/tool-focused (multimodal possible via `mmproj`) |
| **Multi-Tool Clinical Safety** | Best for lightweight offline single-image / text assistants | **100% out-of-corpus refusal** (`26B`), 5 typed Go tools, visual Genkit Dev UI |
| **Measured Cold Latency (M5)** | `42.8s` text · `54.1s` CXR ([`agy_sdk_e4b_text.json`](../benchmarks/results/agy_sdk_e4b_text.json), [`agy_sdk_e4b_cxr.json`](../benchmarks/results/agy_sdk_e4b_cxr.json)) | `~10–29s` warm per clinical tool turn |

---

## 3. Apple Core AI (ANE) Deep-Dive on M5 · macOS 27.3 (`medgemma-ayd`)

Receipt: [`spike_litert_v021/apple_coreai_m5_macos27.json`](../benchmarks/results/spike_litert_v021/apple_coreai_m5_macos27.json) (`80%` free RAM, `0` competing servers, `ai-edge-litert-sdk-apple-coreai==2.5.0`, `coreai-core==1.0.0`, `litert-lm-nightly==0.21.0.dev20261217`).

### The 3-Layer Mental Model (For Clinician-Builders & Technologists)
Running on the Apple Neural Engine via LiteRT requires **all three layers** to align — missing Layer 2 throws an install error, while missing Layer 3 causes a **silent CPU fallback**:

| Layer | What It Is | Status on Apple M5 · macOS 27.3 |
| :--- | :--- | :--- |
| **1. Silicon (Hardware)** | 16-core Apple Neural Engine (present on every M1–M5 Mac) | **Present** |
| **2. OS Framework** | Apple Core AI (`macOS 27.0+` + `ai-edge-litert-sdk-apple-coreai`) | **Live** (`macOS 27.3`, `libLiteRtDispatch_AppleCoreAI.dylib`) |
| **3. Model Export** | `.litertlm` bundle containing `NPU` / `TF_LITE_AUX` Core AI graphs (`*_coreai_*.litertlm`) | **Live for `gemma-4-E2B`** (`_coreai_4k.litertlm`); **Not yet published for `medgemma-2-e4b-it`** (`CPU GPU` only) |

### Clean-Host Measurements (`litert-lm benchmark`, 2 runs after warmup)

| Model & Backend | Prefill (`tok/s`) | Decode (`tok/s`) | TTFT | Init Time | Actual Execution Path |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`medgemma-2-e4b-it.litertlm` · `--backend gpu`** (`256/128`) | **`3,277.58`** | **`33.82`** | **`108 ms`** | `6.72s` | **Metal ML Drift GPU** *(recommended today)* |
| **`medgemma-2-e4b-it.litertlm` · `--backend cpu`** (`256/128`) | `480.16` | `22.05` | `579 ms` | `4.13s` | XNNPACK CPU |
| **`medgemma-2-e4b-it.litertlm` · `--backend npu`** (`256/128`) | `432.75` | `18.43` | `646 ms` | `3.63s` | **Silent XNNPACK CPU fallback** (`TF_LITE_AUX` missing) |
| **`gemma-4-E2B-it_coreai_4k.litertlm` · `--backend npu`** (`256/128`, MTP off) | **`6,564.63`** | **`54.15`** | **`57.5 ms`** | `23.0–23.4s` | **Apple Core AI ANE** (`[LiteRT AppleCoreAI]`) |
| **`gemma-4-E2B-it_coreai_4k.litertlm` · `--backend npu`** (clinical prompt, MTP off) | `263.88` *(short)* | **`53.97`** | **`38.3 ms`** | `22.34s` | **Apple Core AI ANE** |
| **`gemma-4-E2B-it_coreai_4k.litertlm` · `--backend npu`** (clinical prompt, MTP on) | `219.52` | `43.09` | `83.5 ms` | `23.48s` | Apple Core AI ANE + MTP drafter *(overhead on short prompts)* |
| **`gemma-4-E2B-it_coreai_4k.litertlm` · `--backend gpu`** | — | — | — | — | **Error** (`!model_signatures.input_positions.empty()`) — Core AI bundles are NPU-only |

### Practical Operational Notes
- **Always check `litert-lm describe <model>` first:** Look at `Text Backends:`. If `NPU` is absent (`Text Backends: CPU GPU`), `--backend npu` will exit `0` while silently running on slower CPU (`18.4 tok/s` vs. `33.8 tok/s` GPU). [`examples/agy-sdk-local/agent.py`](../examples/agy-sdk-local/agent.py) now checks this automatically and warns on `stderr`.
- **Daemon vs. one-shot CLI latency:** Apple Core AI ANE delivers ultra-low steady-state TTFT (`38–58 ms`) and low power draw, but incurs a `~22–23s` process initialization cost — ideal for long-running local servers or persistent desktop apps, whereas Metal GPU (`6.7s` init) starts 3× faster for one-shot CLI calls.
- **Clean-host impact matters:** Running the exact same `medgemma-2-e4b-it --backend gpu` probe dropped from **`33.82 tok/s`** (`80%` free RAM, `0` competing servers) to **`20.52 tok/s`** (`44%` free RAM with an idle `llama-server` resident). Always follow the single-model-owner rule before benchmarking.

---

## 4. Actionable Next Steps
1. **Use `examples/agy-sdk-local/` with `--backend gpu`** when you want a zero-server, offline, multimodal E4B clinical prototype in Python (`~3–6 GB` RAM, isolated venv, `33.8 tok/s` decode on M5).
2. **Keep `llama-server` 26B `Q4_K_M`/`Q6_K` + Genkit Go (or `mlx-lm` 26B)** as the primary 32–48 GiB Apple Silicon recommendation for multi-tool clinical agents, high-stakes refusal (`100%` abstention), and `4K+` EHR notes.
3. **Track [Issue #5](https://github.com/ghchinoy/medgemma/issues/5) & [Issue #6](https://github.com/ghchinoy/medgemma/issues/6)** on Hugging Face `litert-community` for:
   - `medgemma-2-e4b-it_coreai_*.litertlm` (unlocking Apple Core AI ANE for MedGemma 2 E4B on macOS 27+),
   - an MTP drafter-enabled `medgemma-2-e4b-it.litertlm`, and
   - `medgemma-2-26B-A4B-it.litertlm` (unlocking TensorRT-RTX 1.7 on Windows/Linux RTX GPUs and OpenVINO on Intel Core Ultra NPUs).
