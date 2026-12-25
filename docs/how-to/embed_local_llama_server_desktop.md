# How to Embed and Distribute Local `llama-server` in a Native Desktop App

> **HAI-DEF Non-Diagnostic Notice (`SOC-2018 29-1000`):** This guide covers engineering and packaging practices for standalone native desktop prototypes wrapping local **MedGemma 2** inference on Apple Silicon (e.g., macOS SwiftUI / AppKit, Electron, Tauri, or Go desktop wrappers). Preserve explicit clinician-in-the-loop (`HITLGate`) review, HAI-DEF UI framing ([`docs/governance_checklist.md`](../governance_checklist.md)), and zero-PHI synthetic testing during development.

**Goal:** Ship a secure, self-contained native macOS desktop app that bundles `llama-server`, downloads and verifies `5–15+ GB` GGUF weights reliably, isolates loopback traffic from corporate proxies and cross-origin callers, tears down cleanly on exit or crash, and passes Apple Developer ID signing and notarization.

---

## 1. Loopback-Only Binding, Ephemeral Port, Per-Session `LLAMA_API_KEY` & Proxy Bypass

Never hardcode a fixed port (`:8091`), bind to `0.0.0.0`, or run an unauthenticated local server (`llama-server` explicitly warns when CORS allows `*` with no API key).

### Launch Invariants (`medgemma-1cx` Verified Recipe)
1. **Bind strictly to `127.0.0.1` on an OS-allocated ephemeral port:** Open a temporary TCP socket on `127.0.0.1:0`, read the assigned port, close the probe socket, and pass `--host 127.0.0.1 --port <port>` to `llama-server`.
2. **Generate a per-launch 256-bit random `LLAMA_API_KEY` via environment variable:** Pass `LLAMA_API_KEY=<64-hex-chars>` in the child process environment rather than `--api-key` on the command line (avoiding exposure in `ps aux`), and attach `Authorization: Bearer <key>` on every client request.
3. **Use lean single-user Apple Silicon flags:**
   ```bash
   LLAMA_API_KEY="<per-session-256bit-hex>" \
   NO_PROXY="127.0.0.1,localhost" no_proxy="127.0.0.1,localhost" \
   ./llama-server \
     -m "<verified-local-model.gguf>" \
     --host 127.0.0.1 --port "<ephemeral-port>" \
     -ngl 99 -np 1 -c 8192 \
     --no-webui --flash-attn on \
     --jinja --reasoning off --reasoning-budget 0
   ```
   - `-ngl 99 -np 1 -c 8192` allocates **1 Metal KV slot** at full `8,192`-token context (`504 MiB` KV saved on `E4B Q4_K_M`, `1,380 MiB` saved on `26B-A4B Q4_K_M` vs. `-np 4 -c 32768`; also avoids the silent `-np 4 -c 8192` → `n_ctx_slot = 2048` truncation trap — see [`runtime_json_parity.md`](../../benchmarks/results/runtime_json_parity/runtime_json_parity.md)).
   - `--no-webui` disables `llama-server`'s built-in browser Web UI (enabled by default), reducing loopback attack surface; `--flash-attn on` explicitly enables Metal Flash Attention to lower KV memory and speed up 8K prefill.
   - `--jinja --reasoning off --reasoning-budget 0` paired with `response_format=json_schema` delivers `0.0%` JSON parse errors and `0.24–0.25s` TTFT while preventing `<|channel>thought` truncation on older E4B GGUFs.
4. **Enforce proxy bypass on BOTH the child environment AND native HTTP client:** Corporate/clinic PAC or `HTTP_PROXY` configurations intercept `127.0.0.1` and return `HTTP 400 Direct IP access is not allowed`.
   - **Swift (`URLSession`):** Create a dedicated loopback session using `URLSessionConfiguration.ephemeral` with `config.connectionProxyDictionary = [:]`, `config.urlCache = nil`, and `config.httpCookieStorage = nil`.
   - **Go (`net/http`):** Configure `&http.Transport{Proxy: nil}` for the loopback client.
5. **Support pre-existing local `.gguf` files (offline-capable):** Allow users to select an already-downloaded `.gguf` on disk alongside first-run Hugging Face downloads without requiring an HF token or internet access. Validate the local file offline by checking its GGUF magic header (`"GGUF"` / `0x47 0x47 0x55 0x46` + supported format version + non-zero size) and, when a matching entry exists, comparing its streaming SHA-256 against a **bundled known-good manifest** (requiring live HF `lfs.oid` lookup only during online HF downloads).

---

## 2. OS Credential Vault Storage (Async Off-Main-Actor Keychain)

Never store Hugging Face tokens in `UserDefaults`, `.plist` files, SQLite, or environment dump logs.

1. **Store in macOS Keychain with strict device-only accessibility:**
   - Use `kSecClassGenericPassword` with a dedicated `kSecAttrService` (e.g., `com.yourorg.yourapp.hf-token`) and **`kSecAttrAccessibleWhenUnlockedThisDeviceOnly`** (prevents plaintext backups or unintended iCloud Keychain sync).
   - Request a **Fine-Grained Read-Only Token** with only **"Read access to contents of all public gated repos you can access"** enabled.
2. **Never query Keychain synchronously on `@MainActor`:** Keychain IPC (`SecItemCopyMatching`) can stall hundreds of milliseconds on cold launch, locked Keychain prompts, or MDM-managed Macs. Wrap all Keychain reads/writes inside an async helper (`Task.detached` or a dedicated background Swift `actor`) so the UI renders immediately.
3. **Preserve `Authorization` on same-origin `huggingface.co` HTTP 307 redirects ONLY:**
   - Use canonical mixed-case model IDs (`google/medgemma-2-E4B-it`, `google/medgemma-2-26B-A4B-it`, `ggml-org/medgemma-2-E4B-it-GGUF`, `ggml-org/medgemma-2-26B-A4B-it-GGUF`).
   - In your `URLSessionTaskDelegate` (`willPerformHTTPRedirection`) or Go `CheckRedirect`: **keep** `Authorization: Bearer <token>` on same-origin `https://huggingface.co` redirects, and **strip** `Authorization` on cross-origin CDN/S3/LFS redirects (`cas-bridge.xethub.hf.co`, `cdn-lfs*.hf.co`, `*.amazonaws.com`).
   - Validate tokens first against `GET https://huggingface.co/api/whoami-v2` to separate bad tokens (`401`) from unaccepted HAI-DEF terms or missing gated-repo scope (`403`) — see [`runtime_recipes.md`](../../skills/medgemma-setup/references/runtime_recipes.md#6-native-http-client-auth-http-307-redirects--non-developer-token-checklist).

---

## 3. Resumable HTTP Range Downloads & Streaming SHA-256 Verification (5–15+ GB Weights)

Clinic Wi-Fi drops, sleep/wake cycles, and signed CDN URL expirations make single-shot downloads unreliable for `5–15+ GB` GGUFs.

1. **Fetch authoritative LFS metadata first:** Query `GET https://huggingface.co/api/models/<repo>/tree/main` to obtain the exact expected byte length (`size`) and `lfs.oid` (hex SHA-256 digest) before downloading.
2. **Download to a `.part` file with HTTP Range resume & macOS App Nap protection:**
   - Store weights under `~/Library/Application Support/<BundleID>/Models/` (mark the directory `isExcludedFromBackup = true` so Time Machine / iCloud Drive does not back up `15 GB` weight blobs).
   - **Prevent macOS App Nap throttling:** Wrap active `5–15+ GB` downloads in `ProcessInfo.processInfo.beginActivity(options: .userInitiated, reason: "Downloading MedGemma model weights")` (ending the activity token on completion, cancellation, or error) so macOS does not throttle backgrounded transfers.
   - **Use chunked `URLSessionDataDelegate` callbacks (not byte-by-byte `URLSession.bytes`):** On Apple platforms, stream chunks through `urlSession(_:dataTask:didReceive:)` directly to `FileHandle` + `CryptoKit.SHA256.update(data:)` rather than iterating `URLSession.bytes(for:)`, which incurs heavy per-byte async CPU overhead across multi-gigabyte files.
   - If `<model>.gguf.part` exists with `offset > 0`, send `Range: bytes=<offset>-` (optionally with `If-Range: <ETag>`).
   - Verify **`HTTP 206 Partial Content`** and matching `Content-Range` before appending; if the server responds `HTTP 200` (ignore-range), truncate and restart from byte `0`; if `HTTP 416` (range unsatisfied), check whether `offset == expectedSize` and verify SHA-256, otherwise restart cleanly.
   - If invoking Python `huggingface_hub` instead of a native downloader, always set `HF_HUB_DISABLE_XET=1` on macOS.
3. **Stream SHA-256 incrementally (constant memory):**
   - Hash chunks (`1–4 MiB` buffer) via Apple `CryptoKit.SHA256` (`update(data:)`) or `hashlib.sha256()` — **never** load a multi-GB GGUF into RAM.
   - On resume, hash the existing `.part` prefix from disk first (or run a final streaming pass over the completed `.part` file) and verify exact equality against `lfs.oid` **before** atomically moving `<model>.gguf.part` → `<model>.gguf`.
   - Delete or quarantine corrupted `.part` files on checksum mismatch and surface a clear retry action to the user.

---

## 4. Single-Model-Owner Lifecycle & PID-Tracked Clean Teardown

Apple Silicon unified memory cannot safely host two large clinical models concurrently on `16–32 GiB` Macs.

1. **Enforce single active helper instance:** Guard spawn/stop behind a single lifecycle actor. Before loading a `26B-A4B` GGUF (`~15.3–17.2 GiB`), check physical RAM (`ProcessInfo.processInfo.physicalMemory`) and `memory_pressure` headroom; guide `8–16 GiB` users toward `E4B Q4_K_M` (`~5.6 GiB`).
2. **Process-group isolation + PID file:** Spawn `llama-server` in its own process group (`setpgid`), record `{pid, binary_path, started_at}` in `~/Library/Application Support/<BundleID>/run/llama-server.pid`, and poll `GET http://127.0.0.1:<port>/health` (with `Authorization: Bearer <key>`) until `HTTP 200` before enabling inference UI.
3. **Clean teardown on normal quit, signals, and post-crash relaunch:**
   - **Normal quit (`applicationWillTerminate` / `SIGTERM` / `SIGINT`):** Send `SIGTERM` to the helper process group, wait up to `3–5s`, then escalate to `SIGKILL` and remove the PID file.
   - **Crash recovery on next launch (essential):** If a stale PID file exists at startup, verify the PID is alive **and** its executable path (`proc_pidpath`) still matches your bundled `llama-server` helper before sending `SIGTERM` — never blindly kill a recycled OS PID belonging to another process!
   - **Orphan watchdog caveat:** Stock `llama-server` does **not** exit automatically on `stdin` pipe EOF alone. If you need immediate teardown after an abrupt parent `SIGKILL` (without waiting for next-launch `proc_pidpath` cleanup), spawn `llama-server` through a thin `kqueue` (`EVFILT_PROC` / `NOTE_EXIT` watching the parent PID) supervisor wrapper.

---

## 5. macOS Inside-Out Developer ID Signing, Hardened Runtime & Notarization

Gatekeeper blocks unsigned or improperly signed bundled `llama-server` binaries on colleague Macs.

### Bundle Layout & Dylib Hygiene
Place the `arm64` `llama-server` binary and all dependent shared libraries inside your `.app` bundle with **zero** `/opt/homebrew/...` or personal-path references:

```text
YourApp.app/
  Contents/
    MacOS/YourApp
    Frameworks/
      libllama.dylib          # (and libggml*.dylib if dynamically linked)
    Helpers/
      llama-server            # arm64 helper (or static build with embedded Metal shaders)
    Resources/
      default.metallib        # if llama.cpp was built with external Metal library
```

Verify zero external dylib paths before signing:
```bash
otool -L YourApp.app/Contents/Helpers/llama-server
# Fix any /opt/homebrew/ or @rpath mismatches with:
# install_name_tool -change <old> @executable_path/../Frameworks/<lib>.dylib <binary>
```

### Inside-Out Signing Order (Mandatory)
Sign **innermost artifacts first**, outermost `.app` last, using `--timestamp --options runtime`:

```bash
# Inject from your private local signing config / env — do not hardcode in git
: "${DEVELOPER_ID_IDENTITY:?Set DEVELOPER_ID_IDENTITY in your private release environment}"

# 1. Sign every bundled dylib / framework first
for dylib in YourApp.app/Contents/Frameworks/*.dylib; do
  codesign --force --timestamp --options runtime --sign "$DEVELOPER_ID_IDENTITY" "$dylib"
done

# 2. Sign the bundled llama-server helper (with minimal helper entitlements if needed)
codesign --force --timestamp --options runtime \
  --entitlements entitlements/helper.plist \
  --sign "$DEVELOPER_ID_IDENTITY" \
  YourApp.app/Contents/Helpers/llama-server

# 3. Sign the outer .app bundle last (NEVER use --deep; it can apply wrong entitlements to helpers)
codesign --force --timestamp --options runtime \
  --entitlements entitlements/app.plist \
  --sign "$DEVELOPER_ID_IDENTITY" \
  YourApp.app
```

**Recommended Distribution Posture & Minimal Hardened Runtime Entitlements (`app.plist` / `helper.plist`):**
- **Direct (non-Mac App Store) distribution:** Ship with **Developer ID + Hardened Runtime *without* App Sandbox**. App Sandbox blocks spawning arbitrary `Process()` helper binaries unless the helper carries `com.apple.security.app-sandbox` + `com.apple.security.inherit`, and requires **Security-Scoped Bookmarks** (`NSOpenPanel` + `startAccessingSecurityScopedResource()`) to retain read access to user-selected pre-existing local `.gguf` files across launches.
- Enable `com.apple.security.network.client` (outbound HTTPS to `huggingface.co` + loopback requests).
- Enable `com.apple.security.network.server` on the helper **only if** App Sandbox is explicitly required (needed to bind `127.0.0.1:<port>` inside a sandbox).
- Leave `com.apple.security.cs.disable-library-validation` **disabled** when all bundled `.dylib`s are signed with the same Team ID.

### Secret & Signing-Config Isolation (Public Source Repo Hygiene)
Keep Apple Developer signing identities (`Developer ID Application: ... (<TEAM_ID>)`), Team IDs, `.p8` App Store Connect API keys, `.p12` certificates, `notarytool` Keychain profile names, and private app bundle IDs **strictly outside public source repositories** (inject via environment variables from a local gitignored release config or a separate private signing/release directory or repo). See [`embed_local_mlx_guided_server_desktop.md`](embed_local_mlx_guided_server_desktop.md#32-sanitized-hardened-runtime-entitlements-templates) for minimal placeholder `app.plist` / `helper.plist` Hardened Runtime entitlements templates.

### Notarize, Staple & Verify
```bash
# Inject credentials from your private release environment — never hardcode in git
: "${NOTARY_KEYCHAIN_PROFILE:?Set NOTARY_KEYCHAIN_PROFILE in your private release environment}"

# Archive cleanly preserving symlinks & resource forks (or build a signed .dmg)
ditto -c -k --keepParent YourApp.app YourApp-arm64.zip

# Submit to Apple Notary Service (store credentials once via `xcrun notarytool store-credentials`)
xcrun notarytool submit YourApp-arm64.zip \
  --keychain-profile "$NOTARY_KEYCHAIN_PROFILE" --wait

# Staple ticket to .app (or .dmg) for offline Gatekeeper verification
xcrun stapler staple YourApp.app
xcrun stapler validate YourApp.app

# Final local verification before shipping
codesign --verify --deep --strict --verbose=2 YourApp.app
spctl --assess --type execute --verbose=4 YourApp.app
```

---

## 6. Pre-Release Desktop Distribution Checklist

- [ ] `llama-server` binds strictly to `127.0.0.1:<ephemeral-port>` with per-launch 256-bit `LLAMA_API_KEY` passed via env var.
- [ ] Loopback HTTP client bypasses system proxies (`connectionProxyDictionary = [:]`) and child env sets `NO_PROXY=127.0.0.1,localhost`.
- [ ] Launch command uses `-ngl 99 -np 1 -c 8192 --no-webui --flash-attn on --jinja --reasoning off --reasoning-budget 0` and supports offline local `.gguf` selection (magic-header + bundled manifest SHA-256).
- [ ] Hugging Face token is stored in Keychain (`kSecAttrAccessibleWhenUnlockedThisDeviceOnly`), read asynchronously off `@MainActor`, and stripped on cross-origin CDN redirects.
- [ ] Model downloads assert `beginActivity(.userInitiated)` against App Nap, stream chunked `URLSessionDataDelegate` buffers into `.part` with HTTP `Range` resume, exclude weights from Time Machine backup, and pass streaming SHA-256 verification against HF `lfs.oid` before atomic rename.
- [ ] Single-model-owner lock prevents concurrent model loads; PID-tracked `SIGTERM` → `SIGKILL` teardown and `proc_pidpath`-verified stale-PID cleanup (or `kqueue` `EVFILT_PROC` wrapper) pass kill-test verification.
- [ ] `otool -L` confirms zero `/opt/homebrew/` or machine-specific dylib links, and signing identities / Team IDs / `.p8` / `notarytool` profiles remain strictly outside the public source repository.
- [ ] Inside-out Developer ID `codesign --options runtime` (Hardened Runtime without App Sandbox for direct non-MAS distribution), `notarytool --wait`, `stapler staple`, `stapler validate`, `codesign --verify --deep --strict`, and `spctl --assess` all pass on a clean macOS user account.
- [ ] UI displays explicit **HAI-DEF non-diagnostic & Clinician-in-the-Loop (`HITLGate`)** copy ([`docs/governance_checklist.md`](../governance_checklist.md)) and ships zero real PHI.

---

## Related Guides
- [`benchmarks/results/runtime_json_parity/runtime_json_parity.md`](../../benchmarks/results/runtime_json_parity/runtime_json_parity.md) — Verified `-ngl 99 -np 1` KV savings & 5-arm Extract-Verify v1.2 JSON parity
- [`skills/medgemma-setup/references/runtime_recipes.md`](../../skills/medgemma-setup/references/runtime_recipes.md) — Canonical HF slugs, HTTP 307 redirect rules & fine-grained token checklist
- [`docs/how-to/choose_runtime_and_quantization.md`](choose_runtime_and_quantization.md) — Unified RAM & quantization selection guide
- [`docs/governance_checklist.md`](../governance_checklist.md) — HAI-DEF builder UI copy checklist & IRB/CMIO stage gates
