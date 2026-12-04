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

# Serve OpenAI-compatible API (default port 9379)
litert-lm serve --host 127.0.0.1 --port 9379

# Single-image multimodal CLI inference
litert-lm run medgemma-2-e4b-it --backend=gpu --vision-backend=gpu \
  --attachment <image.png> --temperature=0.0 --prompt "Describe key visible structures."
```

---

## 2. `llama-server` (GGUF — 26B `Q4_K_M` or E4B `Q8_0` + `mmproj`)

```bash
# MedGemma 2 26B-A4B MoE (Q4_K_M, ~17.2 GB RSS, 31.5 tok/s, verified tool calling)
HF_HUB_DISABLE_XET=1 hf download ggml-org/medgemma-2-26B-A4B-it-GGUF medgemma-2-26B-A4B-it-Q4_K_M.gguf
llama-server -m <path/medgemma-2-26B-A4B-it-Q4_K_M.gguf> \
  --host 127.0.0.1 --port 8091 -ngl 99 -c 8192 --jinja

# MedGemma 2 E4B Multimodal (Q8_0 + mmproj, ~6.7 GB RSS, 4/4 imaging modalities)
HF_HUB_DISABLE_XET=1 hf download ggml-org/medgemma-2-E4B-it-GGUF \
  medgemma-2-E4B-it-Q8_0.gguf mmproj-medgemma-2-E4B-it-Q8_0.gguf
llama-server -m <path/medgemma-2-E4B-it-Q8_0.gguf> \
  --mmproj <path/mmproj-medgemma-2-E4B-it-Q8_0.gguf> \
  --host 127.0.0.1 --port 8092 -ngl 99 -c 8192 --jinja
```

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

---

## 4. `LocalMgr` (`http://127.0.0.1:4891/v1`) & `turbo-fieldfare-dgem` (`.gturbo`)

- **LocalMgr (`~/projects/localmgr`):** Fronts `llama-server`, `mlx_lm.server`, `litert-lm`, and experimental `TurboFieldfareServer` behind `http://127.0.0.1:4891/v1` with kernel memory-pressure hooks. Point `MEDGEMMA_BASE_URL=http://127.0.0.1:4891/v1` to switch transparently.
- **TurboFieldfare (`~/projects/turbo-fieldfare-dgem`, macOS 26+ Metal 4):** `nativ-community/medgemma-2-26B-A4B-it-4bit` has **1,695 / 1,695** text/MoE tensor-key parity with `mlx-community/gemma-4-26b-a4b-it-4bit` (index SHA-256 `2e483aeaacb5f0062a6da90aec0cdfff5eb3cb7631dc78c0d2f2d35b1b422c53`). Registering this repo + SHA-256 in `SourceFingerprint.swift` enables `.gturbo` SSD-streaming (~2.1 GiB RAM) on 8–16 GB Macs.
