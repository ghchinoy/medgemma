# MedGemma 2 26B-A4B MoE — Local Apple Silicon Feasibility Matrix (`medgemma-9u4.1`)

- **Timestamp (UTC):** `2026-12-04T20:52:54.145841+00:00`
- **Host:** `Apple M5` · `32.0 GiB` unified RAM · `macOS-26.7.3-arm64-arm-64bit-Mach-O`
- **Non-Diagnostic Framing:** Synthetic educational prompts only; clinician-in-the-loop verification required.

## Feasibility Matrix

| Runtime | Format / Quant | Peak RAM | Prefill (`tok/s`) | Decode (`tok/s`) | Tool Calling | Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **mlx-lm** | MLX 4-bit affine (`g64`, 8-bit router) | `14.438 GB` | `322.447` | `45.265` | CLI / `mlx_lm.server` | **GO** |
| **llama-server** | GGUF `Q4_K_M` (`16.34 GiB`) | `17.17 GB` | `287.15` | `31.47` | `True` | **GO** |
| **turbo-fieldfare-dgem** | `.gturbo` SSD-streaming (4-bit `g64`, 8-bit router) | `~2.1 GiB (SSD-streaming)` | N/A (pending repo pin) | N/A (pending repo pin) | `TurboFieldfareServer` | **CONDITIONAL GO** |

## `turbo-fieldfare-dgem` Architectural Audit

- **Source Repo:** `nativ-community/medgemma-2-26B-A4B-it-4bit`
- **Index SHA-256:** `2e483aeaacb5f0062a6da90aec0cdfff5eb3cb7631dc78c0d2f2d35b1b422c53`
- **Tensor Key Parity vs. Gemma 4 26B-A4B:** `1695` / `1697` keys (`0` extra keys; only `2` vision-projection quant keys kept in `bfloat16`).
- **Notes:** 100% text/MoE tensor key & quantization match (4-bit affine g64 + 8-bit router). Only 2 vision-projection quant keys differ (kept bf16). Stock TurboFieldfareRepack pins SupportedModelSource.repoID/sourceIndexSHA256; registering this repo + SHA-256 in the fork enables .gturbo repacking for 8-16 GB Macs.

