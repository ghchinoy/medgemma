# LiteRT-LM v0.21 Desktop Accelerators & Antigravity SDK — MedGemma 2 Comparative Report (`medgemma-at4`)

> **Non-Diagnostic Research Framing (HAI-DEF):** All evaluations used synthetic clinical prompts and publicly licensed de-identified medical imaging samples (CC0). Zero real PHI. Independent clinician verification is mandatory before any clinical use.

## References Evaluated
1. Google Developers Blog (Dec 17, 2026): [*Run Gemma 4 faster on desktop with new LiteRT accelerators*](https://developers.googleblog.com/run-gemma-4-faster-on-desktop-with-new-litert-accelerators/) — NVIDIA TensorRT-RTX 1.7, Apple Core AI (Neural Engine), and Intel OpenVINO NPU backends.
2. Google AI Edge Docs: [*LiteRT-LM Integration with Google Antigravity SDK*](https://developers.google.com/edge/litert-lm/integrations/antigravity) — `LiteRTAgentConfig`, `litert-lm-nightly` (v0.21.0 preview), MTP speculative decoding, and `from_file()` vision support.

---

## 1. Executive Conclusions (Go / No-Go on Apple M5, macOS 26.7.3)

| Area | Empirical Finding (Dec 19, 2026) | Verdict |
| :--- | :--- | :--- |
| **Antigravity SDK + Local E4B (`LiteRTAgentConfig`)** | `google-antigravity==0.1.24` + `litert-lm-nightly==0.21.0.dev20261217` ran **100% offline, zero-server** on cached `medgemma-2-e4b-it.litertlm` (`backend="gpu"`): clinical text **PASS** (`42.8s`) and CXR `from_file()` multimodal **PASS** (`54.1s`). | **GO** *(use isolated `.venv` to avoid `0.20.1` collisions)* |
| **`litert-lm-nightly` (`0.21.0`) GPU Speedup vs. `0.20.1`** | On our synthetic EHR prefill suite (`max_tokens=256`), total latency dropped **~2.0–2.1×**: `short` `35.99s → 17.61s`, `medium` (`3,052` tok) `45.36s → 21.32s`. | **GO (Preview)** *(still requires `max_tokens >= 1024–2048` for `<\|channel>thought`)* |
| **`4K`-Token Long-Context EHR on `litert-lm`** | `long` (`~4,050` approx. tok + system prompt) still rejected in `0.47s` under default `4096` KV-cache limit on GPU. | **NO-GO for 4K+ EHR** *(use `mlx-lm` `5.77s` or `llama-server` `6.23–9.33s`)* |
| **Apple Core AI (Neural Engine / ANE)** | `litert-lm-nightly` dispatches via `ai-edge-litert-sdk-apple-coreai`, whose wheel is tagged **`macosx_27_0_arm64`** (`macOS 27.0+` required). Blocked on macOS 26.7.3; testable on macOS 27.2.1+ (e.g., our M4 Pro community host). | **OS-GATED (`macOS 27+`)** |
| **MTP Speculative Decoding (`--speculative-decoding=on`)** | Failed with `NOT_FOUND: tf_lite_mtp_drafter not found in the model` on `litert-community/medgemma-2-e4b-it-litert-lm` (`rev 077ef7b1dc`). | **BLOCKED ON CHECKPOINT** *(no drafter bundled yet)* |
| **MedGemma 2 26B `.litertlm` (TensorRT-RTX / OpenVINO)** | `litert-community/gemma-4-26B-A4B-it-litert-lm` is published, but **`medgemma-2-26B-A4B-it-litert-lm` is not yet published** on Hugging Face. | **WATCHLIST** |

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

## 3. Actionable Next Steps
1. **Use `examples/agy-sdk-local/`** when you want a zero-server, offline, multimodal E4B clinical prototype in Python (`~3–6 GB` RAM, isolated venv).
2. **Keep `llama-server` 26B `Q4_K_M`/`Q6_K` + Genkit Go (or `mlx-lm` 26B)** as the primary 32–48 GiB Apple Silicon recommendation for multi-tool clinical agents, high-stakes refusal (`100%` abstention), and `4K+` EHR notes.
3. **Re-test Apple Core AI ANE (`ai-edge-litert-sdk-apple-coreai`)** on an Apple Silicon host running **`macOS 27.0+`** (such as the M4 Pro 48 GiB community host on `macOS 27.2.1`) to measure real ANE energy & 16K prefill gains on MedGemma 2 E4B.
4. **Watch Hugging Face `litert-community`** for a drafter-enabled `medgemma-2-e4b-it.litertlm` (MTP) and `medgemma-2-26B-A4B-it.litertlm` (unlocking TensorRT-RTX 1.7 on Windows/Linux RTX GPUs and OpenVINO on Intel Core Ultra NPUs).
