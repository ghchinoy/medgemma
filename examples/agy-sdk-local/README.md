# Offline Multimodal MedGemma 2 Agent (Google Antigravity SDK + LiteRT-LM)

An isolated-environment example running **MedGemma 2 E4B** (`medgemma-2-e4b-it.litertlm`) **100% offline** inside the [**Google Antigravity Python SDK**](https://developers.google.com/edge/litert-lm/integrations/antigravity) via `LiteRTAgentConfig` — zero cloud API keys and zero manual server management.

> **Why an isolated environment?** Per Google's LiteRT-LM Antigravity integration guide, `litert-lm-nightly` (v0.21.0 preview) collides with the stable `litert-lm` (`0.20.1`) release package. Keeping this example in its own `pyproject.toml` + `.venv` prevents any conflict with the root repo.

## Prerequisites
1. Import MedGemma 2 E4B once from the repo root (creates `~/.litert-lm/models/medgemma-2-e4b-it/model.litertlm`):
   ```bash
   make pull-e4b
   ```
2. Sync this example's isolated environment:
   ```bash
   cd examples/agy-sdk-local
   uv sync
   ```

## Usage

### 1. Offline Clinical Text Q&A (`backend="gpu"` on Apple Silicon)
```bash
uv run python agent.py
```

### 2. Offline Multimodal Medical Imaging (`from_file()`)
Uses any of the repo's public CC0 / CC BY-SA 4.0 de-identified imaging fixtures (cached by `make bench-e4b` under `../../benchmarks/cases/.cache/`):

```bash
uv run python agent.py \
  --image ../../benchmarks/cases/.cache/cxr_pa.png \
  --prompt "Describe the key visible anatomic structures and any notable findings in this chest X-ray in 3 concise bullet points. Include a clinician verification reminder."
```

### 3. Optional Accelerator Flags
- `--backend npu` — NVIDIA TensorRT-RTX (Windows/Linux RTX 30/40/50) or Apple Core AI ANE (where supported)
- `--mtp` — Enable Multi-Token Prediction (MTP) speculative decoding
- `--output <path.json>` — Save a sanitized JSON execution receipt (zero personal paths, zero PHI)

## HAI-DEF Non-Diagnostic Notice
All outputs are preliminary research artifacts governed by Google's Health AI Developer Foundations Terms of Use and require independent clinician verification before any patient care action.
