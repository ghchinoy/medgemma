# MedGemma 2 Local Runtime Launch Recipes

All >5 GB Hugging Face downloads on macOS should be prefixed with `HF_HUB_DISABLE_XET=1`.

---

## 1. LiteRT-LM (`>= 0.20.1` — E4B, ~3.2 GB RAM)

```bash
# Upgrade CLI if < 0.20.1
uv tool upgrade litert-lm
litert-lm --version

# Download via HF cache (reuses `hf auth login`) and import
HF_HUB_DISABLE_XET=1 uv run python -c "
import subprocess
from huggingface_hub import hf_hub_download
p = hf_hub_download('litert-community/medgemma-2-e4b-it-litert-lm', 'medgemma-2-e4b-it.litertlm')
subprocess.run(['litert-lm', 'import', p, 'medgemma-2-e4b-it'], check=True)
"

# Serve OpenAI-compatible API (default port 9379 — supports both text AND OpenAI `image_url` vision!)
litert-lm serve --host 127.0.0.1 --port 9379

# OpenAI `image_url` multimodal request against `litert-lm serve` (place `image_url` BEFORE `text`,
# and set `max_tokens >= 3072` so `<|channel>thought` + structured JSON does not truncate)
NO_PROXY=127.0.0.1,localhost uv run python -c "
import base64, json, pathlib, urllib.request
b64 = base64.b64encode(pathlib.Path('<image.png>').read_bytes()).decode('ascii')
payload = {
    'model': 'medgemma-2-e4b-it',
    'messages': [{'role': 'user', 'content': [
        {'type': 'image_url', 'image_url': {'url': f'data:image/png;base64,{b64}'}},
        {'type': 'text', 'text': 'Describe key visible structures in structured JSON for clinician review.'},
    ]}],
    'temperature': 0.0,
    'max_tokens': 3072,
}
req = urllib.request.Request('http://127.0.0.1:9379/v1/chat/completions', data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json'})
print(urllib.request.urlopen(req, timeout=180).read().decode())
"

# Single-image multimodal CLI inference
litert-lm run medgemma-2-e4b-it --backend=gpu --vision-backend=gpu \
  --attachment <image.png> --temperature=0.0 --prompt "Describe key visible structures."

# Inspect model capabilities & verify supported backends before selecting --backend=npu
litert-lm describe medgemma-2-e4b-it

# Bounded reasoning for structured clinical JSON extraction (litert-lm >= 0.21; avoids -1 runaway)
litert-lm run medgemma-2-e4b-it --backend=gpu --temperature=0.0 --thinking-budget 512 \
  --prompt "Extract chart facts as strict JSON..."

# Quick microbenchmark (GPU vs CPU vs NPU; clean host required)
litert-lm benchmark medgemma-2-e4b-it --backend gpu -p 256 -d 128 --runs 2
```

> **Apple Silicon GPU vs. Neural Engine (ANE) Note:** All Apple Silicon Macs have an ANE, and **`macOS 27.0+`** unlocks Apple Core AI (`ai-edge-litert-sdk-apple-coreai` + `litert-lm >= 0.21`), **but** a model must also be exported with Core AI `NPU` graphs (`Text Backends: CPU GPU NPU` in `litert-lm describe`). Today's `medgemma-2-e4b-it.litertlm` only ships `CPU GPU` graphs — passing `--backend=npu` silently falls back to slower CPU (`18.4 tok/s` vs. `33.8 tok/s` Metal GPU on M5). Always use `--backend=gpu` for MedGemma 2 E4B until a `*_coreai_*.litertlm` export ships.

---

## 2. `llama-server` (GGUF — Lean Single-User Desktop Recipe)

Always pass **`-ngl 99 -np 1 -c 8192 --jinja --reasoning off --reasoning-budget 0`** for single-user Apple Silicon desktop apps and structured JSON extraction:

```bash
# MedGemma 2 26B-A4B MoE (Q4_K_M, ~15.3-17.2 GiB; -np 1 saves 1,380 MiB KV vs -np 4 at 8,192 tok/slot)
HF_HUB_DISABLE_XET=1 hf download ggml-org/medgemma-2-26B-A4B-it-GGUF medgemma-2-26B-A4B-it-Q4_K_M.gguf
llama-server -m <path/medgemma-2-26B-A4B-it-Q4_K_M.gguf> \
  --host 127.0.0.1 --port 8091 -ngl 99 -np 1 -c 8192 \
  --jinja --reasoning off --reasoning-budget 0

# MedGemma 2 E4B Lean Q4_K_M (~5.6 GiB RSS; -np 1 saves 504 MiB KV vs -np 4 at 8,192 tok/slot; ideal for 16-24 GB Macs)
HF_HUB_DISABLE_XET=1 hf download ggml-org/medgemma-2-E4B-it-GGUF medgemma-2-E4B-it-Q4_K_M.gguf
llama-server -m <path/medgemma-2-E4B-it-Q4_K_M.gguf> \
  --host 127.0.0.1 --port 8092 -ngl 99 -np 1 -c 8192 \
  --jinja --reasoning off --reasoning-budget 0

# MedGemma 2 E4B Multimodal (Q8_0 + mmproj, ~6.7 GB RSS, 4/4 imaging modalities)
HF_HUB_DISABLE_XET=1 hf download ggml-org/medgemma-2-E4B-it-GGUF \
  medgemma-2-E4B-it-Q8_0.gguf mmproj-medgemma-2-E4B-it-Q8_0.gguf
llama-server -m <path/medgemma-2-E4B-it-Q8_0.gguf> \
  --mmproj <path/mmproj-medgemma-2-E4B-it-Q8_0.gguf> \
  --host 127.0.0.1 --port 8092 -ngl 99 -np 1 -c 8192 \
  --jinja --reasoning off --reasoning-budget 0
```

> **Why `-ngl 99 -np 1` Matters on 16–32 GB Macs (`medgemma-1cx` / GH #11):**
> - Passing `-c 8192` **without** `-np 1` splits context across `llama-server`'s 4 default slots (`n_slots = 4, n_ctx_slot = 2048`), silently truncating 4K+ clinical charts.
> - Keeping `8,192` tokens per slot across 4 slots (`-np 4 -c 32768`) wastes **4× KV memory**: live M5 `-lv 4` probes measured **`672 → 168 MiB` (`504 MiB` saved)** on `E4B Q4_K_M` and **`1,840 → 460 MiB` (`1,380 MiB` saved, lifting `memory_pressure` free RAM `8% → 13%`)** on `26B-A4B Q4_K_M` ([`runtime_json_parity.md`](../../../benchmarks/results/runtime_json_parity/runtime_json_parity.md)).
> - **Pre-Existing Local `.gguf` Support:** Desktop apps should allow users to select or pass an already-downloaded local `.gguf` path (validating its SHA-256 digest before launch) alongside first-run Hugging Face downloads, avoiding redundant `5–15 GB` transfers when weights are already cached in `~/.cache/huggingface/hub/` or an institutional mirror.

> **Fastest Structured JSON on `llama-server` (`medgemma-1em` / `medgemma-wbd` / `medgemma-1cx`):** Combine **`--jinja --reasoning off --reasoning-budget 0`** with `response_format={"type": "json_schema", "json_schema": {...}}` + `chat_template_kwargs={"enable_thinking": False}` (cuts output tokens **3.1×** from `1,928 → 626`, `0.24–0.25s` TTFT, `0.0%` parse errors, `6/6` `100%` on `abstention_stress_v1`). Older E4B GGUF templates ignore `enable_thinking=false` without the CLI `--reasoning off --reasoning-budget 0` flags. Both `E4B Q4_K_M` (`5.3 GiB`) and `26B Q4_K_M` (`15.3 GiB`) verified **`ZERO_DRIFT`** vs. lossless `BF16`/`Q6_K` under Extract-Verify v1.2 (`Q6_K` `21.6 GiB` leaves only `5%` free RAM on 32 GiB Macs).

---

## 3. `mlx-lm` (Apple Silicon Native — Text-Only Speed Leader)

```bash
# 26B MoE 4-bit affine g64 + 8-bit router (~14.4 GB Metal, 45.3 tok/s decode on M5)
HF_HUB_DISABLE_XET=1 mlx_lm.generate \
  --model nativ-community/medgemma-2-26B-A4B-it-4bit \
  --max-tokens 1024 --temp 0.0 --prompt "Summarize metformin renal dosing thresholds."

# E4B 8-bit (~8.2 GB Metal, 15.3-17.1 tok/s decode)
HF_HUB_DISABLE_XET=1 mlx_lm.generate \
  --model nativ-community/medgemma-2-E4B-it-8bit \
  --max-tokens 1024 --temp 0.0 --prompt "Summarize metformin renal dosing thresholds."
```

> **Grammar-Constrained MLX (`tools/mlx-guided-server/`, `medgemma-tf4`):** Python `mlx_lm.server` lacks grammar-constrained JSON decoding (`21.7%` `UNPARSEABLE` on blind TrialGPT). For **`0.0%` parse errors** at native MLX speed (`96.6s` on `abstention_stress_v1` for `26B 4-bit` — **`1.77×` faster than `llama-server` 26B**, `14.53 GiB` `phys_footprint`), build and launch [`tools/mlx-guided-server/`](../../../tools/mlx-guided-server/README.md) (`mlx-swift-lm v3.33.0` + XGrammar `fastForward: true`):
> ```bash
> ./tools/mlx-guided-server/scripts/build_release.sh
> export MLX_GUIDED_API_KEY="$(openssl rand -hex 32)"
> NO_PROXY=127.0.0.1,localhost ./tools/mlx-guided-server/dist/mlx-guided-server \
>   --model nativ-community/medgemma-2-26B-A4B-it-4bit --host 127.0.0.1 --port 0
> ```

---

## 4. `turbo-fieldfare` (`.gturbo` SSD-Streaming — 26B MoE in ~2.15 GiB RAM, macOS 26+ Metal 4)

Verified live on Apple M5 (`32 GiB`, macOS 26.7.3, Swift 6.3.3, `feat/medgemma2-4bit-preset` @ `41f14e7`, `drumih/turbo-fieldfare#205`): **`20.00–21.91 tok/s` decode** in **`2.14–2.15 GiB` peak footprint** (`1.45–1.62 GiB` max RSS) — faster and lower RAM than dense E4B.

```bash
# Build release binaries from a turbo-fieldfare checkout with the medgemma2 preset
swift build -c release --product TurboFieldfareRepack --product TurboFieldfareCLI --product TurboFieldfareServer

# Stream & repack nativ-community/medgemma-2-26B-A4B-it-4bit (rev 399439b1, 37 files, 14.29 GB)
HF_HUB_DISABLE_XET=1 .build/release/TurboFieldfareRepack \
  --model medgemma2 \
  --output ./scratch/medgemma2-26b-a4b.gturbo

# Verify installed .gturbo pack integrity
.build/release/TurboFieldfareRepack --verify-install \
  --input-gturbo ./scratch/medgemma2-26b-a4b.gturbo

# Run a clinical vignette via CLI (prefetch off, 16 cache slots -> ~20.0 tok/s, 2.15 GiB)
.build/release/TurboFieldfareCLI \
  --model ./scratch/medgemma2-26b-a4b.gturbo \
  --chat-prompt "In 3 concise bullets, summarize metformin eGFR dosing thresholds in CKD." \
  --max-new 512 --temperature 0.0 --early-expert-read off --expert-cache-slots 16

# Or expose the loopback OpenAI-compatible server
.build/release/TurboFieldfareServer --model ./scratch/medgemma2-26b-a4b.gturbo
```

---

## 5. `LocalMgr` (`http://127.0.0.1:4891/v1`)

- **[`LocalMgr`](https://github.com/ghchinoy/localmgr):** Fronts `llama-server`, `mlx_lm.server`, `litert-lm`, and experimental `TurboFieldfareServer` behind `http://127.0.0.1:4891/v1` with kernel memory-pressure hooks. Point `MEDGEMMA_BASE_URL=http://127.0.0.1:4891/v1` to switch runtimes transparently.

---

## 6. Native HTTP Client Auth, HTTP 307 Redirects & Non-Developer Token Checklist

Python's `huggingface_hub` handles case-canonicalization redirects automatically, whereas native HTTP stacks (**Apple `URLSession`**, **Go `net/http`**, **Rust `reqwest`**) strip `Authorization: Bearer ...` on *every* redirect by default—causing misleading `HTTP 401 Unauthorized` errors even with valid tokens and accepted HAI-DEF terms.

### Canonical Hugging Face Repository IDs
Always use canonical repository casing in code, deep-links, and preflight checks:
- `google/medgemma-2-E4B-it` *(lowercase `google/medgemma-2-e4b-it` returns `HTTP 307`)*
- `google/medgemma-2-26B-A4B-it` *(lowercase `google/medgemma-2-26b-a4b-it` returns `HTTP 307`)*
- `ggml-org/medgemma-2-E4B-it-GGUF`
- `ggml-org/medgemma-2-26B-A4B-it-GGUF`
- `nativ-community/medgemma-2-E4B-it-8bit` / `nativ-community/medgemma-2-26B-A4B-it-4bit`
- `litert-community/medgemma-2-e4b-it-litert-lm` *(canonical slug is lowercase; returns `HTTP 200`)*

### Safe Redirect Rule for Native HTTP Clients
When implementing custom redirect delegates (`URLSessionTaskDelegate`, `http.Client.CheckRedirect`, `reqwest::redirect::Policy`):
1. **Same-origin `huggingface.co` redirects** (e.g., `HTTP 307` case canonicalization or `/resolve/` metadata redirects on `https://huggingface.co`): **preserve** the `Authorization: Bearer <token>` header.
2. **Cross-origin CDN / S3 / LFS download redirects** (e.g., `cas-bridge.xethub.hf.co`, `cdn-lfs*.hf.co`, `*.amazonaws.com`): **strip** the `Authorization` header (never leak the user's HF token to third-party storage hosts; signed query params authorize the blob fetch).

### Non-Developer Fine-Grained Token Checklist
1. **Create a Fine-Grained Read-Only Token** at `https://huggingface.co/settings/tokens/new?tokenType=fineGrained`.
2. Under **Repositories Permissions**, explicitly enable:
   - **`Read access to contents of all public gated repos you can access`** *(leave all write/create permissions unchecked)*.
3. **Accept HAI-DEF Terms of Use** on the target gated repo page(s) above until the page confirms *"You have been granted access to this model"*.
4. **Preflight Validation & Error Triage:**
   - First check token validity via `GET https://huggingface.co/api/whoami-v2` with `Authorization: Bearer <hf_...>`.
   - **`HTTP 401 Unauthorized` on `/api/whoami-v2`:** Token is mistyped, expired, or revoked → mint a fresh fine-grained read-only token.
   - **`HTTP 200` on `/api/whoami-v2`, then `HTTP 401` on gated model `HEAD`/`GET`:** Almost always a client stripping `Authorization` on a `307` redirect (check canonical casing + same-origin redirect rule above).
   - **`HTTP 200` on `/api/whoami-v2`, then `HTTP 403 Forbidden` on gated model `HEAD`/`GET`:** Either the user has not clicked **Agree** on the HAI-DEF model license gate, or the fine-grained token is missing **"Read access to contents of all public gated repos you can access"**.
