# MedGemma 2 26B-A4B MoE — Local Apple Silicon Feasibility Matrix (`medgemma-9u4.1`, updated `medgemma-n7w`)

- **Timestamp (UTC):** `2026-12-08` (original `mlx-lm` / `llama-server` run `2026-12-04T20:52:54Z`; live `turbo-fieldfare` `.gturbo` run from branch `feat/medgemma2-4bit-preset`, commit `41f14e7`, `drumih/turbo-fieldfare#205`)
- **Host:** `Apple M5` · `32.0 GiB` unified RAM · `macOS-26.7.3-arm64-arm-64bit-Mach-O` · Swift `6.3.3`
- **Non-Diagnostic Framing:** Synthetic educational prompts only; clinician-in-the-loop verification required.

## Feasibility Matrix

| Runtime | Format / Quant | Peak RAM | Prefill (`tok/s`) | Decode (`tok/s`) | Tool Calling / Server | Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`mlx-lm`** | MLX 4-bit affine (`g64`, 8-bit router) | `14.44 GB` Metal | **`322.45`** | **`45.27`** | CLI / `mlx_lm.server` | **GO** *(32 GB+ speed leader)* |
| **`llama-server`** | GGUF `Q4_K_M` (`16.34 GiB`, `--jinja`) | `17.17 GB` RSS | `287.15` | `31.47` | **PASS** (`10.72s`, 7/7 args) | **GO** *(OpenAI + tools + `mmproj`)* |
| **`turbo-fieldfare`** | `.gturbo` SSD-streaming (`--model medgemma2`, 16 cache slots, prefetch off) | **`2.15 GiB`** footprint (`1.45–1.62 GiB` RSS) | `103 tok` vignette | **`20.00–21.91`** | `TurboFieldfareCLI` / `TurboFieldfareServer` | **GO** *(8–16 GB & low-RAM 26B)* |

## Live `turbo-fieldfare` `.gturbo` Measurements (`feat/medgemma2-4bit-preset` @ `41f14e7`)

- **Source Repo:** `nativ-community/medgemma-2-26B-A4B-it-4bit` (`rev 399439b1`)
- **Index SHA-256:** `2e483aeaacb5f0062a6da90aec0cdfff5eb3cb7631dc78c0d2f2d35b1b422c53`
- **Tensor Key Parity vs. Gemma 4 26B-A4B:** `1,695 / 1,697` keys (`0` extra keys; only `2` vision-projection quant keys kept in `bfloat16`).
- **Verified `.gturbo` Install:** `37` files (`14,291,916,495 B`; `14,291,922,618 B` total with receipt).
- **Raw Prompt (`64` new tok, `temp 0.0`, prefetch off):** **`21.91 tok/s`** decode · **`2.14 GiB`** peak footprint (`1.45 GiB` max RSS).
- **Clinical Vignette (`--chat-prompt`, `103` prefill / `176` new tok, `16` cache slots, prefetch off):** **`20.00 tok/s`** decode · **`2.15 GiB`** peak footprint (`1.62 GiB` max RSS) · clean `endOfTurn`.
