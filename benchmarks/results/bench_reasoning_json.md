# Reasoning-Budget & Structured-JSON Optimization Benchmark (`medgemma-1em`)

- **Timestamp (UTC):** `2026-12-20T02:11:26+00:00`
- **Host:** `Apple M5` · `32.0 GiB` · `macOS-27.3-arm64-arm-64bit-Mach-O`
- **Suite:** `abstention_stress_v1` (6 hard synthetic stress cases)
- **Safety Notice:** HAI-DEF non-diagnostic serving-optimization benchmark over 100% synthetic clinical charts (zero real PHI). Independent clinician verification is mandatory.

## Summary Comparison

| Runtime | Configuration | JSON Parse | Routing Exact | False-READY | Conflicts | Span Grounding | Mean Latency | Mean Out Tok |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **llama-server (26B Q4_K_M)** | `response_format=json_schema + enable_thinking=false (max=2048)` | 100.0% | **6/6** (100.0%) | **0.0%** | 2/2 | 100.0% | `22.68s` | 626.3 |
| **llama-server (26B Q4_K_M)** | `response_format=json_schema (GBNF constrained)` | 66.7% | **4/6** (66.7%) | **0.0%** | 1/2 | 100.0% | `66.31s` | 1936.2 |
| **llama-server (26B Q4_K_M)** | `response_format=json_schema (CoT active, max=3072)` | 66.7% | **4/6** (66.7%) | **0.0%** | 1/2 | 100.0% | `79.53s` | 2294.8 |
| **llama-server (26B Q4_K_M)** | `prompt JSON (unconstrained, CoT active)` | 50.0% | **3/6** (50.0%) | **0.0%** | 0/2 | 100.0% | `135.41s` | 1928.0 |
| **litert-lm 0.21 (E4B GPU)** | `--thinking-budget 512 (512)` | 100.0% | **6/6** (100.0%) | **0.0%** | 2/2 | 100.0% | `35.01s` | — |
| **litert-lm 0.21 (E4B GPU)** | `--thinking-budget 256 (256)` | 100.0% | **5/6** (83.3%) | **0.0%** | 2/2 | 100.0% | `26.92s` | — |
| **litert-lm 0.21 (E4B GPU)** | `--thinking-budget 0 (0)` | 100.0% | **5/6** (83.3%) | **0.0%** | 1/2 | 100.0% | `20.26s` | — |

## Key Engineering Takeaways (`medgemma-1em`)
1. **26B MoE (`llama-server`) Structured-JSON Winner:** Pairing `response_format={"type": "json_schema", ...}` with `chat_template_kwargs={"enable_thinking": False}` jumped Stress v1 exact routing from **`3/6 (50%)` → `6/6 (100%)`** (`2/2` dual-span conflicts, `0%` False-READY, `100%` verbatim span grounding) while slashing output tokens **`3.1×`** (`1,928 → 626`) and mean latency to **`22.68s`**. Using `response_format=json_schema` *alone* (without disabling thinking) still runs `<|channel>thought` before GBNF kicks in (`1,936–2,295` tokens, `2/6` truncating at `finish_reason="length"`).
2. **E4B (`litert-lm 0.21` Metal GPU) Reasoning-Budget Sweet Spot:** Smaller E4B needs brief reasoning to catch subtle contradictions (`--thinking-budget 0` missed LVEF 55% vs 42% at `5/6`, `20.3s`), while `--thinking-budget -1` (unlimited) timed out `>180s` on `stress_trial_01`. **`--thinking-budget 512`** hit **`6/6 (100%)`** (`2/2` conflicts, `0%` False-READY) in `35.0s` with zero runaway risk.
3. **Production Rule of Thumb:** Never leave `<|channel>thought` unbounded on structured extraction endpoints — use `json_schema + enable_thinking=false` on **26B `llama-server`** or **`--thinking-budget 512`** on **E4B `litert-lm 0.21`**.

