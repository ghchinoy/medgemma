# How to Embed and Distribute Local `mlx-guided-server` in a Native macOS Desktop App

> **HAI-DEF Non-Diagnostic Notice (`SOC-2018 29-1000`):** This guide covers building, embedding, and signing [`tools/mlx-guided-server/`](../../tools/mlx-guided-server/) (`mlx-swift-lm v3.33.0` + `MLXGuidedGeneration` XGrammar) inside a standalone native macOS desktop app wrapping local **MedGemma 2** inference on Apple Silicon. Preserve explicit clinician-in-the-loop (`HITLGate`) review, HAI-DEF UI framing ([`docs/governance_checklist.md`](../governance_checklist.md)), and zero-PHI synthetic testing.

**Goal:** Ship a native macOS app that embeds `mlx-guided-server` as an isolated loopback helper in `Contents/Helpers/` — gaining **`1.77×` faster 26B structured JSON (`96.6s` vs. `171.3s` `llama-server`)** and **`0.0%` parse errors** via XGrammar `fastForward: true`, without adding 14 SwiftPM dependencies into your UI app or risking in-process Metal OOM crashes.

---

## 1. When to Bundle `mlx-guided-server` vs. `llama-server`

| Dimension | `mlx-guided-server` (`MLX` + XGrammar) | `llama-server` (`GGUF` + GBNF) |
| :--- | :--- | :--- |
| **26B-A4B Structured JSON Speed (M5, `abstention_stress_v1`)** | **`96.6s`** (`16.1s` mean — **fastest overall**, `1.77×` faster than `llama-server`) | `171.3s` (`28.6s` mean, `0.24s` TTFT) |
| **E4B Structured JSON Speed (M5, `abstention_stress_v1`)** | `172.2s` (`28.7s` mean, `8.34 GiB` `8-bit`) | **`161.1s`** (`26.9s` mean, `6.09 GiB` `Q4_K_M`) |
| **JSON Parse Error Rate (Extract-Verify v1.2 & TrialGPT `N=92`)** | **`0.0%`** (XGrammar `fastForward: true`) | **`0.0%`** (GBNF grammar) |
| **Multimodal Vision (`mmproj`)** | Text-only today (`Gemma4.swift` text path) | **4/4 medical imaging modalities** (`--mmproj`) |
| **Model Artifact Format** | Directory of `.safetensors` + `config.json` + tokenizer (`nativ-community/medgemma-2-*`) | Single `.gguf` file (`ggml-org/medgemma-2-*`) |
| **Helper Bundle Size (`arm64`)** | `~45 MB` (`40 MB` binary + `5.2 MB` `mlx-swift_Cmlx.bundle`; zero external dylibs) | `~10–25 MB` (`llama-server` + `libllama`/`libggml` dylibs) |
| **Platform Support** | Apple Silicon macOS `arm64` only (macOS 14+) | macOS, Linux, Windows |

See [`benchmarks/results/runtime_json_parity/runtime_json_parity.md`](../../benchmarks/results/runtime_json_parity/runtime_json_parity.md) and [`docs/how-to/embed_local_llama_server_desktop.md`](embed_local_llama_server_desktop.md) for the full 7-arm telemetry and `llama-server` checklist.

---

## 2. Build the Self-Contained `arm64` Helper + Metal Shader Bundle

Plain `swift build` does **not** compile MLX `.metal` shaders into `default.metallib`. On Xcode 26/27+, install Apple's standalone Metal compiler once per build host and build via `xcodebuild`:

```bash
# One-time host prerequisite on Xcode 26/27+
xcodebuild -downloadComponent MetalToolchain

# Build Release arm64 binary + mlx-swift_Cmlx.bundle (~2m30s cold, ~11s incremental)
./tools/mlx-guided-server/scripts/build_release.sh
```

Verify zero `/opt/homebrew/` external dylib dependencies before embedding:

```bash
otool -L tools/mlx-guided-server/dist/mlx-guided-server
# Expected: strictly /System/Library/Frameworks/* and /usr/lib/*
```

---

## 3. Bundle Layout, Secret Isolation & Inside-Out Developer ID Signing

Place **both** `mlx-guided-server` and `mlx-swift_Cmlx.bundle` together inside `Contents/Helpers/` so `MLX` locates `mlx-swift_Cmlx.bundle/Contents/Resources/default.metallib` beside the executable at runtime:

```text
YourApp.app/
  Contents/
    MacOS/YourApp
    Helpers/
      mlx-guided-server
      mlx-swift_Cmlx.bundle/
        Contents/Resources/default.metallib
```

> **Verified End-to-End Notarization Receipt:** This exact `Contents/Helpers/mlx-swift_Cmlx.bundle` + `Contents/Helpers/mlx-guided-server` inside-out Developer ID layout passed `codesign --verify --deep --strict`, Apple `notarytool` (both `.app.zip` and `.dmg`), `stapler`, and `spctl --assess` (`Notarized Developer ID`) on the first attempt with zero Gatekeeper or resource-bundle rejections — resolving `default.metallib` at runtime and executing ordered-schema XGrammar inference cleanly (`2.9s` warm load, `rc=0` on `SIGTERM`).

### 3.1 Secret & Signing-Config Isolation (Public Source Repo Hygiene)

Never commit Apple Developer distribution secrets or private signing configs into a public source repository:
- **Keep outside public git:** `Developer ID Application: ... (<TEAM_ID>)` identities, Team IDs, Apple IDs, App Store Connect API keys (`.p8`), signing certificates (`.p12`), `notarytool` Keychain profile names, and private app bundle IDs or release scripts.
- **Recommended separation pattern:** Store app-specific signing metadata and notarization scripts in a **separate private signing/release directory or private repository** (or local gitignored `.env.release` loaded at release time), and pass values into your build script strictly via environment variables (`DEVELOPER_ID_IDENTITY`, `NOTARY_KEYCHAIN_PROFILE`, `APP_BUNDLE_ID`).
- **Pre-release hygiene check:** Confirm `git status` and staged diffs contain zero `.p8`/`.p12`/`.provisionprofile` files, zero real Team IDs or Apple IDs, and zero personal home paths.

### 3.2 Sanitized Hardened Runtime Entitlements Templates

For direct (non-Mac App Store) distribution, sign with **Developer ID + Hardened Runtime *without* App Sandbox** (matching [`embed_local_llama_server_desktop.md`](embed_local_llama_server_desktop.md#inside-out-signing-order-mandatory)).

Minimal `entitlements/app.plist` (main SwiftUI / AppKit app — outbound HF downloads + loopback HTTP):

```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>com.apple.security.network.client</key>
    <true/>
</dict>
</plist>
```

Minimal `entitlements/helper.plist` (`Contents/Helpers/mlx-guided-server` — loopback listener only; add `com.apple.security.app-sandbox` + `com.apple.security.inherit` + `com.apple.security.network.server` *only* if your distribution requires App Sandbox):

```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>com.apple.security.network.server</key>
    <true/>
</dict>
</plist>
```

### 3.3 Inside-Out Signing, Notarization & Clean-Account Verification

Sign **strictly inside-out** (`mlx-swift_Cmlx.bundle` → `mlx-guided-server` → outer `.app`; **never** pass `--deep` to `codesign`):

```bash
# Inject from your private local signing config / env — do not hardcode in git
: "${DEVELOPER_ID_IDENTITY:?Set DEVELOPER_ID_IDENTITY in your private release environment}"
: "${NOTARY_KEYCHAIN_PROFILE:?Set NOTARY_KEYCHAIN_PROFILE in your private release environment}"

# 1. Sign the Metal resource bundle first
codesign --force --timestamp --options runtime --sign "$DEVELOPER_ID_IDENTITY" \
  YourApp.app/Contents/Helpers/mlx-swift_Cmlx.bundle

# 2. Sign the mlx-guided-server helper binary
codesign --force --timestamp --options runtime \
  --entitlements entitlements/helper.plist \
  --sign "$DEVELOPER_ID_IDENTITY" \
  YourApp.app/Contents/Helpers/mlx-guided-server

# 3. Sign the outer .app bundle last (never pass --deep)
codesign --force --timestamp --options runtime \
  --entitlements entitlements/app.plist \
  --sign "$DEVELOPER_ID_IDENTITY" \
  YourApp.app

# 4. Notarize (.app.zip and/or signed .dmg), staple, and verify
ditto -c -k --keepParent YourApp.app YourApp-arm64.zip
xcrun notarytool submit YourApp-arm64.zip --keychain-profile "$NOTARY_KEYCHAIN_PROFILE" --wait
xcrun stapler staple YourApp.app
xcrun stapler validate YourApp.app

# Optional DMG distribution (sign DMG -> notarize -> staple -> validate)
# codesign --force --timestamp --sign "$DEVELOPER_ID_IDENTITY" YourApp-arm64.dmg
# xcrun notarytool submit YourApp-arm64.dmg --keychain-profile "$NOTARY_KEYCHAIN_PROFILE" --wait
# xcrun stapler staple YourApp-arm64.dmg
# xcrun stapler validate YourApp-arm64.dmg

# 5. Final local & clean-account Gatekeeper verification
codesign --verify --deep --strict --verbose=2 YourApp.app
spctl --assess --type execute --verbose=4 YourApp.app
```

---

## 4. Runtime Launch, Loopback Security & Schema Invariants

1. **Ephemeral Loopback + Per-Launch 256-Bit API Key:**
   ```bash
   MLX_GUIDED_API_KEY="<64-hex-random>" \
   NO_PROXY="127.0.0.1,localhost" no_proxy="127.0.0.1,localhost" \
   YourApp.app/Contents/Helpers/mlx-guided-server \
     --model "<local-mlx-model-dir>" \
     --host 127.0.0.1 --port 0
   ```
   - Read the stdout line `LISTENING http://127.0.0.1:<port>` to discover the assigned ephemeral port, then poll `GET /health`. Unauthenticated probes receive only `{"status":"ok"}` when `MLX_GUIDED_API_KEY` is set; authenticated requests (`Authorization: Bearer <key>`) receive full telemetry (`model`, `load_s`, `vocab_extract_s`, `cached_schemas`, and kernel `phys_footprint_gib`).
   - Attach `Authorization: Bearer <key>` on all `/v1/*` requests and configure your Swift loopback `URLSessionConfiguration.ephemeral` with `connectionProxyDictionary = [:]`. Guided decoding defaults to greedy `argMax` at `temperature: 0.0` (honoring `temperature > 0` via `GenerateParameters(temperature:).sampler()` when requested).
2. **Preserve JSON Schema `"properties"` Order:** XGrammar enforces sequential JSON key emission in exact `"properties"` order. Send schemas with clinically logical field ordering (e.g., `criterion_id` → `status` → `evidence_span` → `confidence`, never alphabetically sorted — confirmed in end-to-end integration tests to eliminate parity diffs observed under alphabetically sorted JSON schemas); `mlx-guided-server` extracts the raw `"schema"` slice verbatim and caches the compiled `GrammarConstraint` (`0.000s` per repeat request via `freshMatcher()`).
3. **Single-Model-Owner & Clean Teardown:** Reuse the exact PID-tracked `SIGTERM` → `SIGKILL` teardown (`mlx-guided-server` exits cleanly with `rc=0` on `SIGTERM`) and `proc_pidpath`-verified crash cleanup from [`embed_local_llama_server_desktop.md`](embed_local_llama_server_desktop.md#4-single-model-owner-lifecycle--pid-tracked-clean-teardown). Check physical RAM before loading `26B-A4B 4-bit` (`~14.2–14.5 GiB` `phys_footprint`; require `>= 24–32 GiB` Mac) vs. `E4B 8-bit` (`~8.1–8.3 GiB` `phys_footprint`).
4. **Offline Local Model Directories:** `mlx-guided-server` accepts either a direct local MLX directory path or a cached Hugging Face repo ID (`~/.cache/huggingface/hub/models--...`), enabling completely offline clinical operation once weights are downloaded and SHA-256 verified.

---

## 5. Pre-Release Desktop Distribution Checklist

- [ ] `otool -L YourApp.app/Contents/Helpers/mlx-guided-server` shows strictly `/System/Library/Frameworks/*` and `/usr/lib/*` (zero `/opt/homebrew/` dylib links).
- [ ] Both `mlx-guided-server` and `mlx-swift_Cmlx.bundle` sit together inside `Contents/Helpers/` and were signed strictly inside-out (`mlx-swift_Cmlx.bundle` → `mlx-guided-server` → outer `.app`, never `--deep`).
- [ ] Signing identities, Team IDs, `.p8`/`.p12` credentials, and `notarytool` profiles live strictly outside the public source repository.
- [ ] `xcrun notarytool submit --wait`, `xcrun stapler staple`, `xcrun stapler validate`, `codesign --verify --deep --strict --verbose=2`, and `spctl --assess --type execute --verbose=4` all pass on a clean macOS account.
- [ ] Signed bundled helper resolves `default.metallib` at runtime, returns `{"status":"ok"}` on unauthenticated `GET /health`, returns full telemetry only with `Authorization: Bearer <key>`, passes ordered-schema XGrammar inference, and exits cleanly (`rc=0`) on `SIGTERM`.
- [ ] UI displays explicit **HAI-DEF non-diagnostic & Clinician-in-the-Loop (`HITLGate`)** copy ([`docs/governance_checklist.md`](../governance_checklist.md)) and ships zero real PHI.

---

## Related Guides
- [`tools/mlx-guided-server/README.md`](../../tools/mlx-guided-server/README.md) — Helper CLI flags, API examples & unit tests
- [`docs/how-to/embed_local_llama_server_desktop.md`](embed_local_llama_server_desktop.md) — Keychain, App Nap, HTTP Range resume & `llama-server` embedding checklist
- [`benchmarks/results/runtime_json_parity/runtime_json_parity.md`](../../benchmarks/results/runtime_json_parity/runtime_json_parity.md) — 7-arm Extract-Verify v1.2 parity matrix
- [`benchmarks/results/specializer/spike_mlx_guided_trialgpt.md`](../../benchmarks/results/specializer/spike_mlx_guided_trialgpt.md) — Blind `N_test = 92` TrialGPT XGrammar MLX proof
