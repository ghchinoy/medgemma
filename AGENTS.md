# MedGemma 2 Workspace Agent Instructions

## 1. Scope & Clinical Safety Guardrails
- **Portable Setup, Builder & Calibration Skills:** Load [`skills/medgemma-setup/SKILL.md`](skills/medgemma-setup/SKILL.md) (and [`references/runtime_recipes.md`](skills/medgemma-setup/references/runtime_recipes.md)) for local serving, [`skills/medgemma-benchmark/SKILL.md`](skills/medgemma-benchmark/SKILL.md) for hardware telemetry, [`skills/medgemma-clinical-builder/SKILL.md`](skills/medgemma-clinical-builder/SKILL.md) for the 7-question Trust-Calibration Interview & declarative checklist authoring, and [`skills/medgemma-eval-calibrator/SKILL.md`](skills/medgemma-eval-calibrator/SKILL.md) for incomplete-chart abstention benchmarking and Adaptation Ladder triage.
- **Clinical AI Only:** Keep this repository strictly scoped to **clinical AI workflows** (SOC-2018 `29-1000` Healthcare Diagnosing or Treating Practitioners). Preclinical cellular perturbation models belong in the sibling [`cellgemma`](https://github.com/ghchinoy/cellgemma) repo (SOC-2018 `19-1000`).
- **Non-Diagnostic Framing & HITL:** Every prototype, benchmark report, and onboarding document must preserve HAI-DEF non-diagnostic framing and explicit clinician-in-the-loop (HITL) verification gates.
- **Zero Real PHI:** Use only synthetic clinical vignettes, synthetic FHIR bundles, or publicly licensed de-identified medical imaging samples. Never store or commit real patient data.

---

## 2. Local Apple Silicon Operations & Runtime Invariants
- **Discover runtimes dynamically (do not hardcode local paths):** Run `uv run python scripts/preflight.py --recommend` to probe unified RAM, `memory_pressure -Q`, and installed runtimes on `PATH` instead of assuming machine-specific checkout directories. Override endpoints via `MEDGEMMA_BASE_URL` / `MEDGEMMA_MODEL`.
- **Supported runtime ecosystem:**
  - `litert-lm` (`>= 0.20.1` required for Gemma 4 Metal GPU; `0.15.0` fails on `STABLEHLO_COMPOSITE` ops) — mixed-precision 4/8-bit E4B (`~3.2 GB` RAM, OpenAI-compatible server on `:9379`).
  - `llama-server` / `llama-cli` — GGUF (`ggml-org/medgemma-2`, `--jinja` for tool calling, `--mmproj` for vision).
  - `mlx_lm` / `mlx_vlm` — Apple Silicon native MLX (`nativ-community/medgemma-2`).
  - [`LocalMgr`](https://github.com/ghchinoy/localmgr) — native macOS orchestrator with OpenAI-compatible reverse proxy (`http://127.0.0.1:4891/v1`) and kernel memory-pressure protection.
  - [`turbo-fieldfare`](https://github.com/drumih/turbo-fieldfare) / [`ghchinoy/turbo-fieldfare`](https://github.com/ghchinoy/turbo-fieldfare) — Swift 6.2 + Metal 4 SSD-streaming runtime for Gemma 4 26B-A4B MoE (`.gturbo`, `~2.1 GiB` RAM on 8–16 GB Macs).
- **Verified MedGemma 2 / Gemma 4 API invariants:**
  - **Reasoning token budget:** Always set `max_tokens >= 1024` for short text, **`2048` recommended for 26B MoE / multi-tool flows**, and **`>= 3072` for multimodal + structured JSON** (Caduceus field tests observed `~2,032` output tokens on a 4.1 MB PA CXR via `litert-lm serve :9379`, truncating at `1536`) so `<|channel>thought` reasoning completes cleanly before emitting final answers or structured tool calls.
  - **Tool-calling Turn 2:** Always include `"name": tool_name` on `role: "tool"` messages and omit `tools` on the synthesis turn to avoid a `litert-lm serve` conversation-cache hang.
  - **Multimodal ordering:** Always place `image_url` content blocks **before** `text` in user messages.
  - **Loopback proxy bypass:** Set `NO_PROXY=127.0.0.1,localhost` when calling local servers (`:9379`, `:8091`, `:4891`) in shells with `HTTP_PROXY` active.
- **Disable Xet for >5 GB HF downloads on macOS:** Set `HF_HUB_DISABLE_XET=1` when downloading weights >5 GB on macOS to prevent signed `hf-xet` URLs from expiring mid-transfer.
- **Scratch model hygiene:** Keep downloaded/converted model weights (`.litertlm`, `.gguf`, `.gturbo`, MLX directories) in Hugging Face cache or scratch directories outside git; never commit weight blobs. Commit only lightweight JSON/CSV/Markdown receipts under `benchmarks/results/`.

---

## 3. Multi-Agent Coordination & Resource Locking
- **Single-model-owner rule on Apple Silicon:** Parallel agents must **not** load models or run benchmarks concurrently on the same Mac (unified RAM and Metal contention invalidates `tok/s` and `memory_pressure` telemetry). Check `memory_pressure -Q` and `pgrep -fl "TurboFieldfare|llama-server|mlx_lm|serve_local_mlx|litert-lm|diffgemma|LocalMgr"` before benchmarking, and always stop temporary servers in a `finally:` block (or route through `LocalMgr`).
- **Beads (`bd`) task ownership:** Claim a distinct issue (`bd update <id> --status in_progress`) before editing. Avoid parallel edits to shared files (`README.md`, `scripts/preflight.py`, `.beads/issues.jsonl`) across concurrent agents.
- **Commit & push boundary:** Keep commits atomic per `bd` issue and leave `git push` to the human operator unless explicitly instructed.

---

## 4. Visual QA & Documentation Sync
- **Visually inspect compiled PDFs and charts:** Whenever compiling Typst PDFs (`docs/onboarding.pdf`) or generating benchmark charts, visually inspect every page/image with `read_file` before committing (check for clipped labels, split tables/code blocks, stretched justification, and Typst `~` non-breaking space traps). Report compiled PDF sizes before committing.
- **Keep Markdown & Typst synchronized:** Keep `docs/onboarding.md`, `docs/onboarding.typ`, and `docs/onboarding.pdf` in sync whenever benchmark telemetry or deployment guidance changes.

---

## 5. Beads (`bd`) & Git Commit Hygiene
- **Orphaned Dolt lock recovery:** If `bd` fails with `database "dolt" is locked`, follow `bd-dolt-troubleshooter`: run `find-dolt-server.sh` to isolate and stop **only** the PID bound to *this* repo's `.beads/dolt` (never `pkill` across other repos), clear stale `.beads/dolt-server.*` runtime files, then run `bd dolt start && bd dolt status`.
- **Export before commit:** After closing or updating `bd` issues, run `bd export -o .beads/issues.jsonl` and verify `git status` before staging/committing so `.beads/issues.jsonl` stays cleanly in sync.

---

## 6. Pre-Commit Audit
Before every commit or push, verify:
1. **Secrets, PHI & local-path hygiene:** Zero leaked tokens (`hf_...`), zero real PHI, and no hardcoded personal home paths (`/Users/...`) in committed docs or code (use `~`, `PATH`, or env vars).
2. **Tests, lint & link integrity:** `uv run pytest -v` passes, `uv run ruff check` passes, all `.json` receipts/fixtures parse cleanly, and all relative Markdown links resolve to existing files.
