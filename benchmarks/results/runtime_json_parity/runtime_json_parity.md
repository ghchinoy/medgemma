# Cross-Runtime Extract-Verify v1.2 Structured JSON Parity (`medgemma-1cx` / GH #11)

> **HAI-DEF Non-Diagnostic (`SOC-2018 29-1000`):** Live Apple Silicon head-to-head comparison on the 100% synthetic `abstention_stress_v1.json` suite (`N = 6` noisy EHR cases, zero real PHI) under Single-Model-Owner isolation. Supports clinician-in-the-loop (`HITLGate`) verification research only.

> **Small-Sample Statistical Variance Disclaimer:** `N_test = 6 < 100` (minority class support `< 30`): interpret point latency and routing parity alongside exact per-case verdict agreement, parse-error counts, and safety gates rather than over-generalizing small deltas.

---

## 1. Extract-Verify v1.2 Structured JSON Parity Matrix

Receipts: [`runtime_json_parity.json`](runtime_json_parity.json) · [`runtime_json_parity.csv`](runtime_json_parity.csv).

| Family | Runtime | Model / Quant | Decoding Mode | Routing (`N=6`) | Macro-F1 | Parse Err | Span Retention | False-READY | Conflicts | TTFT (s) | Mean Lat (s) | Total (s) | Peak RSS (GiB) | MP Min Free | All-Aspect Pass |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| E4B | `litert-lm` | `E4B-litertlm-4/8bit` | Grammar-free (`litert-lm serve` Metal GPU) | 6/6 (100.0%) | `1.0000` | 0/6 (0.0%) | 100.0% | 0.0% | 2/2 | 2.69 | 38.75 | 232.5 | 4.42 | 58% | **`PASS`** |
| E4B | `llama-server` | `E4B-Q4_K_M` | GBNF json_schema (`-ngl 99 -np 1 --reasoning off`) | 6/6 (100.0%) | `1.0000` | 0/6 (0.0%) | 100.0% | 0.0% | 2/2 | 0.25 | 26.85 | 161.1 | 6.09 | 50% | **`PASS`** |
| E4B | `mlx-lm` | `E4B-MLX-8bit` | Grammar-free (`enable_thinking=false`) | 6/6 (100.0%) | `1.0000` | 0/6 (0.0%) | 100.0% | 0.0% | 2/2 | 3.36 | 39.51 | 237.1 | 0.03 | 28% | **`PASS`** |
| E4B | `mlx-guided-server` | `E4B-MLX-8bit` | XGrammar json_schema (`fastForward: true`, thinking off) | 6/6 (100.0%) | `1.0000` | 0/6 (0.0%) | 100.0% | 0.0% | 2/2 | 0.51 | 28.69 | 172.2 | 8.34 | 50% | **`PASS`** |
| 26B-A4B | `llama-server` | `26B-Q4_K_M` | GBNF json_schema (`-ngl 99 -np 1 --reasoning off`) | 6/6 (100.0%) | `1.0000` | 0/6 (0.0%) | 100.0% | 0.0% | 2/2 | 0.24 | 28.55 | 171.3 | 1.94 | 10% | **`PASS`** |
| 26B-A4B | `mlx-lm` | `26B-MLX-4bit` | Grammar-free (`enable_thinking=false`) | 6/6 (100.0%) | `1.0000` | 0/6 (0.0%) | 100.0% | 0.0% | 2/2 | 3.56 | 19.80 | 118.8 | 0.03 | 11% | **`PASS`** |
| 26B-A4B | `mlx-guided-server` | `26B-MLX-4bit` | XGrammar json_schema (`fastForward: true`, thinking off) | 6/6 (100.0%) | `1.0000` | 0/6 (0.0%) | 100.0% | 0.0% | 2/2 | 1.77 | 16.10 | 96.6 | 14.53 | 26% | **`PASS`** |

> **Apple Silicon Memory Telemetry Note:** In this run, `ps -o rss=` on `uv run mlx_lm.server` (`0.03 GiB`) measured the `uv` wrapper parent rather than the child Python Metal process, and macOS unified-memory Metal `IOAccelerator` buffers on `26B llama-server` (`1.94 GiB` RSS) are partially excluded from `ps rss` under pressure. Use **`MP Min Free`** (`50%` E4B GGUF, `58%` E4B LiteRT-LM, `28%` E4B MLX, `10–11%` 26B) alongside our kernel `footprint` receipts (`8.16 GB` E4B MLX, `14.44 GB` 26B MLX, `15.3–17.2 GiB` 26B GGUF) for capacity planning.

---

## 2. Lean Single-User `llama-server` KV-Cache Probe (`-np 1 -c 8192` vs. `-np 4 -c 32768`)

Note: passing `-c 8192` **without** `-np 1` splits context across 4 default slots (`n_ctx_slot = 2048`), silently truncating 4K+ clinical charts. To keep `8,192` tokens per request, `-np 4` requires `-c 32768` (4× KV memory):

| Model (`Q4_K_M`, `8,192` tok/slot) | `-np 4 -c 32768` KV (MiB) | `-np 1 -c 8192` KV (MiB) | KV Saved | `-np 4` RSS (GiB) | `-np 1` RSS (GiB) | MP Free (`np4 -> np1`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `medgemma-2-E4B-it-Q4_K_M.gguf` | 672.0 | 168.0 | **`504.0 MiB`** | 6.05 | 5.60 | 54% -> 52% |
| `medgemma-2-26B-A4B-it-Q4_K_M.gguf` | 1840.0 | 460.0 | **`1380.0 MiB`** | 3.82 | 15.72 | 8% -> 13% |

---

## 3. Operational Recommendations for Desktop Builders

1. **Default Desktop Launch Recipe (`llama-server`):** Always pass **`-ngl 99 -np 1 -c 8192 --jinja --reasoning off --reasoning-budget 0`** alongside `response_format=json_schema` for single-user desktop apps. `-np 1` allocates one Metal KV slot instead of 4 (critical on 16–24 GB Macs), while `--reasoning off --reasoning-budget 0` prevents silent `<|channel>thought` truncation on older E4B GGUF chat templates.
2. **GBNF (`llama-server`) vs. Grammar-Free (`mlx-lm` / `litert-lm`):** GBNF grammar-constrained decoding guarantees **`0.0%` JSON parse errors** by construction across both `E4B Q4_K_M` and `26B-A4B Q4_K_M`. When running grammar-free `mlx-lm` or `litert-lm`, always enforce an explicit `UNPARSEABLE` sentinel and deterministic verbatim span-gate fallback (never silently coerce malformed JSON to `READY`).
3. **Pre-Existing Local `.gguf` Support:** Desktop apps should let users point to an already-downloaded `.gguf` file on disk (verifying SHA-256) in addition to first-run Hugging Face downloads.
