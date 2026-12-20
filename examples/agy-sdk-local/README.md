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

### 3. Zero-Server Offline Split Verification & Multimodal Referral Intake (`--checklist`)
Reuses the repo's declarative JSON packs (`workflows/fixtures/checklists/*.json`) and deterministic v1.2 verifier (`workflows/extract_verify.py`) completely offline with zero external server, plus optional `--image` packet review via `from_file()` and `--html-report` clinician audit export. Defaults to **`--thinking-budget 512`** (`~35s` on M5 Metal GPU, `6/6` Stress v1 per `medgemma-1em`, avoiding `>180s` unbounded thinking runaways; pass `--thinking-budget -1` to use `LiteRTAgentConfig` + `response_schema`):

```bash
# Offline text verification (built-in synthetic copy-forward contrast allergy conflict -> CLINICIAN_REVIEW)
uv run python agent.py \
  --checklist preop_iv_contrast_v1 \
  --thinking-budget 512 \
  --html-report ../../benchmarks/results/agy_offline_audit.html \
  --output ../../benchmarks/results/agy_checklist_text_smoke.json

# Offline multimodal specialty referral intake (synthetic pulm referral note + public CC0 CXR)
uv run python agent.py \
  --checklist referral_pulm_cxr_intake_v1 \
  --thinking-budget 512 \
  --image ../../benchmarks/cases/.cache/cxr_pa.png \
  --output ../../benchmarks/results/agy_checklist_multimodal_smoke.json
```

### 4. Accelerator Selection Guide (Apple Silicon GPU vs. NPU / Core AI)

| Backend Flag | When to Use It | M5 (`macOS 27.3`) Notes |
| :--- | :--- | :--- |
| **`--backend gpu`** *(default — recommended)* | **Best choice for MedGemma 2 E4B today** on macOS 26 & 27 | **`3,278 tok/s` prefill · `33.8 tok/s` decode** (`108 ms` TTFT, `6.7s` init) via Metal ML Drift |
| **`--backend npu`** | Only when running a **Core AI-exported** `.litertlm` bundle (`*_coreai_*.litertlm`) on **`macOS 27.0+`** (or Windows/Linux TensorRT-RTX / OpenVINO NPU) | Requires `uv pip install --prerelease=allow ai-edge-litert-sdk-apple-coreai` (`macOS 27+`). **Warning:** Published `medgemma-2-e4b-it.litertlm` declares `Text Backends: CPU GPU` only — passing `--backend npu` silently falls back to slower CPU (`18.4 tok/s`). `agent.py` checks `litert-lm describe` automatically and warns on `stderr`. |
| **`--mtp`** | Models bundling `tf_lite_mtp_drafter` (`Speculative Decoding: YES`) | Not yet bundled in `litert-community/medgemma-2-e4b-it-litert-lm` (tracked in [Issue #5](https://github.com/ghchinoy/medgemma/issues/5)). |
| **`--output <path.json>`** | Save a sanitized JSON receipt (zero personal paths, zero PHI) | Useful for reproducible benchmark & HITL audit logs. |

> **Why doesn't `--backend npu` speed up MedGemma 2 E4B yet?** Every Apple Silicon Mac (M1–M5) has a hardware Neural Engine (ANE), and `macOS 27+` unlocks Apple's Core AI framework (`6,565 tok/s` prefill / `54.2 tok/s` decode verified on M5 with `gemma-4-E2B-it_coreai_4k.litertlm`). However, LiteRT-LM also requires a Core AI-exported `.litertlm` model file — see [`docs/litert_v021_agy_report.md`](../../docs/litert_v021_agy_report.md) for full details.

## HAI-DEF Non-Diagnostic Notice
All outputs are preliminary research artifacts governed by Google's Health AI Developer Foundations Terms of Use and require independent clinician verification before any patient care action.
