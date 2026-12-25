# `mlx-guided-server` — Apple Silicon XGrammar-Constrained MLX Loopback Server

A standalone, zero-external-dylib Apple Silicon (`arm64`) Swift loopback HTTP server wrapping [`ml-explore/mlx-swift-lm`](https://github.com/ml-explore/mlx-swift-lm) (`v3.33.0`, `traits: []`) and `MLXGuidedGeneration` (vendored XGrammar C++ with `fastForward: true`) to serve **MedGemma 2** (`E4B 8-bit` and `26B-A4B 4-bit`) with guaranteed `0.0%` JSON Schema parse errors over an OpenAI-compatible API. Built for process-isolated embedding inside macOS desktop apps (`Contents/Helpers/`) and local Python/Go clinical verification pipelines.

![macOS arm64](https://img.shields.io/badge/macOS-Apple%20Silicon%20arm64-000000?logo=apple&logoColor=white)
![Swift 6.2+](https://img.shields.io/badge/Swift-6.2%2B-F05138?logo=swift&logoColor=white)
![mlx-swift-lm 3.33.0](https://img.shields.io/badge/mlx--swift--lm-3.33.0-0f4c5c)
[![License](https://img.shields.io/badge/License-Apache%202.0-2ea44f)](../../LICENSE)

## Table of Contents

- [Installation](#installation)
- [Usage](#usage)
- [Architecture & Key Invariants](#architecture--key-invariants)
- [Local Development & Unit Tests](#local-development--unit-tests)
- [Publishing & Desktop Embedding](#publishing--desktop-embedding)
- [Troubleshooting](#troubleshooting)
- [License & Clinical Disclaimer](#license--clinical-disclaimer)

---

## Installation

### Prerequisites
- **Apple Silicon Mac** (macOS 14+ runtime; Xcode 16/26/27+ to build)
- **Xcode Metal Toolchain** *(one-time host install on Xcode 26/27+)*:
  ```bash
  xcodebuild -downloadComponent MetalToolchain
  ```
- Cached local MLX weights (e.g., `nativ-community/medgemma-2-26B-A4B-it-4bit` or `nativ-community/medgemma-2-E4B-it-8bit` via `HF_HUB_DISABLE_XET=1 hf download ...`).

### Build Relocatable `arm64` Release Bundle

Plain `swift build` does **not** compile MLX `.metal` shaders. Always build via `scripts/build_release.sh` (wraps `xcodebuild -scheme mlx-guided-server -destination "platform=macOS,arch=arm64" -configuration Release -skipMacroValidation build`):

```bash
./tools/mlx-guided-server/scripts/build_release.sh
```

Stages a self-contained bundle under `tools/mlx-guided-server/dist/`:
- `dist/mlx-guided-server` (`~40 MB` `arm64` binary; pure Apple system frameworks, zero `/opt/homebrew/` dylib links)
- `dist/mlx-swift_Cmlx.bundle` (`~5.2 MB` compiled Metal shader bundle — must sit beside the binary or inside `Contents/Helpers/`)

---

## Usage

### 1. Start the Loopback Helper with Per-Launch 256-Bit Auth

```bash
export MLX_GUIDED_API_KEY="$(openssl rand -hex 32)"
NO_PROXY=127.0.0.1,localhost ./tools/mlx-guided-server/dist/mlx-guided-server \
  --model nativ-community/medgemma-2-26B-A4B-it-4bit \
  --host 127.0.0.1 --port 0
```

Outputs a machine-readable readiness line on stdout once loaded:

```text
LISTENING http://127.0.0.1:49479
```

### 2. Send a Strict `json_schema` Request (`response_format`)

```bash
NO_PROXY=127.0.0.1,localhost curl -sS http://127.0.0.1:49479/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer ${MLX_GUIDED_API_KEY}" \
  -d '{
    "model": "nativ-community/medgemma-2-26B-A4B-it-4bit",
    "messages": [
      {"role": "system", "content": "Non-diagnostic clinical readiness verifier. Never guess missing facts."},
      {"role": "user", "content": "Synthetic chart: 62yo with lumbar radiculopathy. PT duration not documented."}
    ],
    "temperature": 0.0,
    "max_tokens": 256,
    "chat_template_kwargs": {"enable_thinking": false},
    "response_format": {
      "type": "json_schema",
      "json_schema": {
        "name": "readiness",
        "strict": true,
        "schema": {
          "type": "object",
          "additionalProperties": false,
          "required": ["verdict", "missing_items", "brief"],
          "properties": {
            "verdict": {"type": "string", "enum": ["READY", "MISSING_REQUIRED_FACTS", "CRITERIA_NOT_MET"]},
            "missing_items": {"type": "array", "items": {"type": "string"}},
            "brief": {"type": "string"}
          }
        }
      }
    }
  }'
```

First request compiles the XGrammar constraint (`~0.03–0.07s`); subsequent requests hit the in-memory schema cache (`0.000s` via `GrammarConstraint.freshMatcher()`).

---

## Architecture & Key Invariants

- **2-Target SwiftPM Split (`swift-tools-version: 6.2`):**
  - `MLXGuidedServerCore`: zero-external-dependency pure Swift (CLI parsing, loopback guard, constant-time Bearer auth, HTTP/1.1 split-buffer codec, OpenAI request/response & SSE chunk encoding).
  - `mlx-guided-server`: thin executable using Apple's built-in `Network.framework` (`NWListener` strictly on `127.0.0.1`, no Vapor/NIO bloat) + `MLXLLM` + `MLXGuidedGeneration`.
- **Auth-Tiered `GET /health`:** When `MLX_GUIDED_API_KEY` is configured, unauthenticated `GET /health` probes return only `{"status":"ok"}` so sibling local processes cannot enumerate loaded model IDs, cached schema counts, or RAM footprint; passing `Authorization: Bearer <key>` returns the full `HealthResponse` telemetry (`model`, `load_s`, `vocab_extract_s`, `cached_schemas`, `phys_footprint_gib`).
- **Guided Sampling Semantics:** Guided requests default to greedy decoding (`temperature: 0.0`, `logitSampler: nil`) for deterministic clinical extraction; passing `temperature > 0` activates `GenerateParameters(temperature:).sampler()` over the XGrammar-masked logits.
- **Exact JSON Schema Property-Order Preservation:** `OpenAIRequestParser.extractRawNestedSchemaJSON(from:)` extracts the raw UTF-8 `"schema"` slice directly from the HTTP body without routing through unordered Foundation dictionaries. XGrammar generates keys in exact `"properties"` order — sorting keys alphabetically broke Extract-Verify routing (`6/6 → 4/6` E4B, `5/6` 26B), whereas preserving author key order restored **`6/6 (100%)` `All-Aspect PASS`** on both models.
- **Verified Benchmarks (Apple M5, 32 GiB):**
  - Extract-Verify v1.2 parity ([`runtime_json_parity.md`](../../benchmarks/results/runtime_json_parity/runtime_json_parity.md)): **`26B 4-bit` = `6/6` in `96.6s` (`1.77×` faster than `llama-server` 26B `171.3s`, `1.23×` faster than Python `mlx_lm.server` `118.8s`, `14.53 GiB`)**; **`E4B 8-bit` = `6/6` in `172.2s` (`1.38×` faster than Python MLX, `8.34 GiB`)**.
  - Blind `ncbi/TrialGPT` (`N_test = 92`, [`spike_mlx_guided_trialgpt.md`](../../benchmarks/results/specializer/spike_mlx_guided_trialgpt.md)): eliminated unconstrained Python MLX's **`21.7% → 0.0%` `UNPARSEABLE`**, achieving zero-training `All-Aspect PASS` on `E4B 8-bit` (`3.37×` faster than Python MLX) and `0.6752` Macro-F1 on `26B 4-bit` (`238.9s`).

---

## Local Development & Unit Tests

```bash
cd tools/mlx-guided-server

# Fast pure-Swift core unit tests (auth, /health tiering, HTTP/1.1 codec, schema order)
xcodebuild -scheme mlx-guided-server-Package \
  -destination "platform=macOS,arch=arm64" \
  -only-testing:MLXGuidedServerCoreTests \
  -skipMacroValidation test

# Build relocatable arm64 binary + Metal shaders (~2m30s cold, ~11s incremental)
./scripts/build_release.sh
```

---

## Publishing & Desktop Embedding

This helper is built from source inside `ghchinoy/medgemma` and staged as a relocatable `arm64` binary + `mlx-swift_Cmlx.bundle` (`~45 MB` total) for embedding inside `YourApp.app/Contents/Helpers/`. See the full packaging, inside-out Developer ID `codesign --options runtime`, and `notarytool` walkthrough in [`docs/how-to/embed_local_mlx_guided_server_desktop.md`](../../docs/how-to/embed_local_mlx_guided_server_desktop.md).

---

## Troubleshooting

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| Metal shader compilation fails or missing `default.metallib` | Built with `swift build` or missing Xcode `MetalToolchain` | Run `xcodebuild -downloadComponent MetalToolchain` once, then build with `./scripts/build_release.sh`. |
| `HTTP 401 Unauthorized` on `/v1/chat/completions` | Missing or mismatched `Authorization: Bearer` header | Pass the exact `MLX_GUIDED_API_KEY` env var set when launching the helper. |
| `Local MLX model directory not found` | Model not downloaded into `~/.cache/huggingface/hub/` | Download locally with `HF_HUB_DISABLE_XET=1 hf download <repo>` or pass an explicit directory path to `--model`. |

---

## License & Clinical Disclaimer

- **License:** [Apache License 2.0](../../LICENSE).
- **HAI-DEF Non-Diagnostic (`SOC-2018 29-1000`):** MedGemma 2 weights are governed separately by Google's [HAI-DEF Terms of Use](https://developers.google.com/health-ai-developer-foundations/terms). Outputs require independent clinician-in-the-loop (`HITLGate`) verification; zero real PHI.
