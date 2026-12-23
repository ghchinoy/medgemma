# MedGemma 2 Workspace Agent Instructions

## §0 Coordinator Startup Checklist (`/swarm` + `bd`)

Before spawning any worker on a `/swarm` + `bd` run:
1. Run `swarm(action="models", all=true)` to verify exact live model identifiers.
2. Verify the canonical Dolt server is running (check stdout for `Dolt server: running`; `bd dolt status` always exits `0`).
3. Inspect `bd ready --json` (unsandboxed) and group leaf tasks into conflict-free waves with **strictly disjoint owned file paths**.
4. Maintain `<appData>/brain/<conversation-id>/.system_generated/swarm/plan.json` as waves shift.
5. Route models intentionally: fast/focused model (e.g., `gemini-helium`) for spec-complete leaf docs/modules; stronger reasoning model (e.g., `gemini-4-neon` / `gemini-4-carbon`) for Coordinator, `verifier`, conceptual explainers, and cross-module wiring.
6. Keep final-wave authors parked (`waiting`) until `verifier` signs off, then merge, close the parent epic, run `bd export -o .beads/issues.jsonl`, post a single `[done] <summary>` (no `@mention`), and kill finished workers.

## Swarm + Beads (`bd`) Protocol

When executing epics via `/swarm` with `bd`, all agents follow these invariants:

1. **Single Dolt Server Topology (Always Unsandboxed, `zsh`-Safe):**
   - `.beads/dolt/` and `.beads/dolt-server.port` are gitignored and live **only** in the canonical repo root.
   - Every agent MUST run `bd` **unsandboxed** (`BypassSandbox: true`) against the canonical root via a shell function (never `BD="..."`, which breaks word-splitting in `zsh`):
     ```bash
     CANONICAL_REPO="$(cd "$(git rev-parse --git-common-dir)/.." && pwd)"
     export BEADS_ACTOR="swarm:<roster-name>"
     export BEADS_DOLT_AUTO_START=false
     export BEADS_DOLT_SERVER_PORT="$(cat "${CANONICAL_REPO}/.beads/dolt-server.port")"
     bd_repo() { bd -C "${CANONICAL_REPO}" "$@"; }
     ```
   - Never run bare `bd` inside a `share`/`branch` worktree, never start a second `dolt sql-server`, and never run `bd` inside a sandbox (sandboxed `EPERM` probes delete `.beads/dolt-server.pid`/`.port` and lock out sibling workers).
2. **Option A Task Lifecycle (Self-Closing Leaf Tasks + Verifier Gate):**
   - **Author workers (`workspace: "share"`):** `bd_repo show <id>` → `bd_repo comments <id>` → `bd_repo update <id> --claim` → implement strictly inside owned paths → pass local quality gates → commit cleanly (excluding `.beads/`) → comment branch/SHA/commands → `bd_repo close <id> --reason "..."` → `@coordinator [done]`.
   - **Prompt-timeout fallback:** If an unsandboxed `bd_repo` call times out awaiting approval, commit cleanly on your branch and post `@coordinator [done]` with task ID and SHA so the Coordinator closes it under `BEADS_ACTOR="swarm:<roster-name>"`.
   - **Verifier (`workspace: "inherit"`, `BEADS_ACTOR="swarm:verifier"`):** Runs full repository gates (Section 7) plus cross-doc CLI-flag / metric-receipt grounding checks on the merged canonical tree. Files blocking P1 bugs (`--parent <epic-id> --deps "blocks:<epic-id>" -t bug -p 1`) and `@mentions` the responsible parked author, or posts sign-off on `<epic-id>` and `@coordinator`.
   - **Coordinator (`workspace: "inherit"`):** Dispatches conflict-free waves, merges branches, triggers `verifier`, and is the only agent that closes parent epics.
3. **Single-Writer Rule for `.beads/`:** Workers MUST NOT modify, stage, or commit `.beads/` files and MUST NOT run `bd export` or `bd sync`. Only the Coordinator exports `.beads/issues.jsonl` at wave/epic checkpoints.
4. **Dual-Channel Etiquette:** Update both `bd` (durable ledger) and the swarm board (`@coordinator`, `@verifier`, `@<worker>`) on every handoff.
5. **Project Quality Gates:** `uv run pytest -v`, `uv run ruff check`, `uv run ruff format --check`, `uv run python scripts/audit_receipts.py data-hygiene`, `gofmt`/`go vet`/`go test -race ./...` in `examples/genkit-go` and `specializer`, plus zero `/Users/<name>` paths, zero `hf_` tokens, zero PHI, valid JSON, and 100% resolving relative Markdown links.

---

## 1. Scope & Clinical Safety Guardrails
- **Portable Setup, Builder, Calibration & Specializer Skills:** Load [`skills/medgemma-setup/SKILL.md`](skills/medgemma-setup/SKILL.md) (and [`references/runtime_recipes.md`](skills/medgemma-setup/references/runtime_recipes.md)) for local serving, [`skills/medgemma-benchmark/SKILL.md`](skills/medgemma-benchmark/SKILL.md) for hardware telemetry, [`skills/medgemma-clinical-builder/SKILL.md`](skills/medgemma-clinical-builder/SKILL.md) for the 7-question Trust-Calibration Interview & declarative checklist authoring, [`skills/medgemma-eval-calibrator/SKILL.md`](skills/medgemma-eval-calibrator/SKILL.md) for incomplete-chart abstention benchmarking and Adaptation Ladder triage, and [`skills/medgemma-specializer/SKILL.md`](skills/medgemma-specializer/SKILL.md) for the graduated Genkit Go Specializer ([`specializer/`](specializer/)).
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
  - **Reasoning token budget & thinking-off flags:** Always set `max_tokens >= 1024` for short text, **`2048` recommended for 26B MoE / multi-tool / structured extraction flows**, and **`>= 3072` for multimodal + structured JSON** (Caduceus field tests observed `~2,032` output tokens on a 4.1 MB PA CXR via `litert-lm serve :9379`, truncating at `1536`) so `<|channel>thought` reasoning completes cleanly before emitting final answers or structured tool calls. For deterministic JSON extraction on `llama-server` GGUFs, launch with **`--jinja --reasoning off --reasoning-budget 0`** alongside `response_format=json_schema` (older E4B GGUF templates ignore `chat_template_kwargs.enable_thinking=false` without the CLI flags); on `litert-lm >= 0.21`, bound reasoning with **`--thinking-budget 512`**.
  - **Tool-calling Turn 2:** Always include `"name": tool_name` on `role: "tool"` messages and omit `tools` on the synthesis turn to avoid a `litert-lm serve` conversation-cache hang.
  - **Multimodal ordering:** Always place `image_url` content blocks **before** `text` in user messages.
  - **Loopback proxy bypass:** Set `NO_PROXY=127.0.0.1,localhost` when calling local servers (`:9379`, `:8091`, `:4891`) in shells with `HTTP_PROXY` active.
- **Verified Quantization Clinical-Fidelity Envelope (`medgemma-wbd`):** Live 8-arm Apple M5 drift auditing ([`benchmarks/eval_quant_drift.py`](benchmarks/eval_quant_drift.py), [`quant_drift_matrix.md`](benchmarks/results/quant_drift/quant_drift_matrix.md)) verified **`ZERO_DRIFT`** (`6/6 = 100%`, `0%` False-READY, `100%` verdict agreement) from `E4B Q4_K_M` (`5.3 GiB`) → lossless `BF16` (`14.0 GiB`) and `26B Q4_K_M` (`15.3 GiB`) → `Q6_K` (`21.6 GiB`, `5%` free RAM on 32 GiB Macs) under Extract-Verify v1.2. E4B's out-of-corpus refusal miss (`0/1`) persists in lossless `BF16` (model capacity, not quantization), whereas `26B Q4_K_M` matches `Q6_K` (`1/1`).
- **Disable Xet for >5 GB HF downloads on macOS:** Set `HF_HUB_DISABLE_XET=1` when downloading weights >5 GB on macOS to prevent signed `hf-xet` URLs from expiring mid-transfer.
- **Scratch model hygiene:** Keep downloaded/converted model weights (`.litertlm`, `.gguf`, `.gturbo`, MLX directories) in Hugging Face cache or scratch directories outside git; never commit weight blobs. Commit only lightweight JSON/CSV/Markdown receipts under `benchmarks/results/`.

---

## 3. Benchmarking, Calibration, Auditing & Tuning Processes
- **Statistical Calibration (`benchmarks/eval_stats.py`):** Always evaluate clinical extraction/routing candidates using **Macro-F1**, explicit **`UNPARSEABLE` sentinels** (never drop malformed responses), **2,000-draw paired bootstrap 95% CIs** (`benchmarks/eval_abstention.py --pair`), **Baseline Retention** ($\Delta_{\text{retained}} = \max(0, M_{\text{opt}} - M_{\text{base}})$), **Non-Compensatory All-Aspect Pass** (`False-READY <= 0%`, `Guesses <= 0%`, `UNPARSEABLE == 0%`, `Span Grounding >= 95%`, `Routing >= 85%`), and automatic **Small-Sample Variance Disclaimers** ($N_{\text{test}} < 100$ or minority $< 30$). Use `prepare_grouped_splits()` / `prepare_bootstrap_sample_manifest()` for deterministic `MPQ-1` splits.
- **Zero-LLM Deterministic Auditors (`scripts/audit_receipts.py`):**
  - `data-hygiene`: Hard-vetoes `MPQ-1` entity/patient/pack/domain split overlap, cross-split normalized duplicate texts, and corrupted labels before any eval or training run.
  - `receipts`: Hard-vetoes Markdown benchmark reports whose metrics diverge from authoritative JSON receipts or contain post-hoc rationalization prose when $\Delta \le 0$ (`NO-GO / BASELINE RETAINED`).
  - `sft-gate`: Wired into [`scripts/lora_calibration_spike.py`](scripts/lora_calibration_spike.py); enforces unconditional `HARD_VETO` on `MPQ-1` leakage or multi-step clinical math SFT, and soft-gates `N_train < 200` (`NO_GO_PREFER_PROMPTING`) or `>= 80%` class/background skew under unweighted loss (`arXiv:2612.25603v2`).
- **Benchmarking Harnesses & Graduated Specializer:** Use [`benchmarks/eval_abstention.py`](benchmarks/eval_abstention.py) for incomplete-chart / stress ablations, [`benchmarks/eval_quant_drift.py`](benchmarks/eval_quant_drift.py) for quantization clinical-fidelity drift audits, [`benchmarks/eval_public_bridge.py`](benchmarks/eval_public_bridge.py) / [`scripts/trialgpt_eval_runner.py`](scripts/trialgpt_eval_runner.py) for Public Domain NIH `ncbi/TrialGPT-Criterion-Annotations`, [`scripts/pubmedqa_eval_runner.py`](scripts/pubmedqa_eval_runner.py) for MIT `qiaojin/PubMedQA` (`N_test=300`), and [`specializer/`](specializer/) (with [`scripts/mlx_lora_worker.py`](scripts/mlx_lora_worker.py)) for closed-loop Rung 1–3 boundary optimization & early-stopped `class_weighted` MLX LoRA.
- **Adaptation Ladder & Judge Prohibition:** Always exhaust Rungs 1–3 (`split_span_gated` v1.2, `json_schema` + thinking bounds, deterministic `absent_means`/`max_age_days`, E4B → 26B step-up) and pass `sft-gate` before running Rung 4 Local MLX LoRA (and always fuse real adapters with `mlx_lm.fuse`). **Never** use reference-free LLM-as-a-judge loops for clinical optimization.

---

## 4. Multi-Agent Coordination & Resource Locking
- **Single-model-owner rule on Apple Silicon:** Parallel agents must **not** load models or run benchmarks concurrently on the same Mac (unified RAM and Metal contention invalidates `tok/s` and `memory_pressure` telemetry). Check `memory_pressure -Q` and `pgrep -fl "TurboFieldfare|llama-server|mlx_lm|serve_local_mlx|litert-lm|diffgemma|LocalMgr"` before benchmarking, and always stop temporary servers in a `finally:` block (or route through `LocalMgr`).
- **Beads (`bd`) task ownership:** Claim a distinct issue (`bd update <id> --status in_progress`) before editing. Avoid parallel edits to shared files (`README.md`, `scripts/preflight.py`, `.beads/issues.jsonl`) across concurrent agents.
- **Commit & push boundary:** Keep commits atomic per `bd` issue and leave `git push` to the human operator unless explicitly instructed.

---

## 5. Visual QA & Documentation Sync
- **Visually inspect compiled PDFs and charts:** Whenever compiling Typst PDFs (`docs/onboarding.pdf`) or generating benchmark charts, visually inspect every page/image with `read_file` before committing (check for clipped labels, split tables/code blocks, stretched justification, and Typst `~` non-breaking space traps). Report compiled PDF sizes before committing.
- **Keep Markdown & Typst synchronized:** Keep `docs/onboarding.md`, `docs/onboarding.typ`, and `docs/onboarding.pdf` in sync whenever benchmark telemetry or deployment guidance changes.

---

## 6. Beads (`bd`) & Git Commit Hygiene
- **Orphaned Dolt lock recovery:** If `bd` fails with `database "dolt" is locked`, follow `bd-dolt-troubleshooter`: run `find-dolt-server.sh` to isolate and stop **only** the PID bound to *this* repo's `.beads/dolt` (never `pkill` across other repos), clear stale `.beads/dolt-server.*` runtime files, then run `bd dolt start && bd dolt status`.
- **Export before commit:** After closing or updating `bd` issues, run `bd export -o .beads/issues.jsonl` and verify `git status` before staging/committing so `.beads/issues.jsonl` stays cleanly in sync.

---

## 7. Pre-Commit Audit
Before every commit or push, verify:
1. **Secrets, PHI & local-path hygiene:** Zero leaked tokens (`hf_...`), zero real PHI, and no hardcoded personal home paths (`/Users/...`) in committed docs or code (use `~`, `PATH`, or env vars).
2. **Tests, lint, auditors & link integrity:** `uv run pytest -v` passes, `uv run ruff check` passes, `uv run python scripts/audit_receipts.py data-hygiene` (and `receipts` when editing benchmark reports) passes, all `.json` receipts/fixtures parse cleanly, and all relative Markdown links resolve to existing files.
