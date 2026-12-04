# MedGemma 2 Workspace Agent Instructions

## 1. Scope & Clinical Safety Guardrails
- **Portable Setup Skill:** Load [`skills/medgemma-setup/SKILL.md`](skills/medgemma-setup/SKILL.md) (and [`references/runtime_recipes.md`](skills/medgemma-setup/references/runtime_recipes.md)) when setting up or troubleshooting local MedGemma 2 serving.
- **Clinical AI Only:** Keep this repository strictly scoped to **clinical AI workflows** (SOC-2018 `29-1000` Healthcare Diagnosing or Treating Practitioners). Preclinical cellular perturbation models belong in the sibling `cellgemma` repo.
- **Non-Diagnostic Framing & HITL:** Every prototype, benchmark report, and onboarding document must preserve HAI-DEF non-diagnostic framing and explicit clinician-in-the-loop (HITL) verification gates.
- **Zero Real PHI:** Use only synthetic clinical vignettes, synthetic FHIR bundles, or publicly licensed de-identified medical imaging samples. Never store or commit real patient data.

---

## 2. Local Apple Silicon Operations & Guardrails
- **Host pre-flight before benchmarking:** Check `memory_pressure -Q` and verify no competing local model servers (`TurboFieldfare|llama-server|mlx_lm|litert-lm|diffgemma`) are holding unified memory before running latency or memory benchmarks.
- **Disable Xet for >5 GB HF downloads on macOS:** Set `HF_HUB_DISABLE_XET=1` when downloading full-precision or quantized MedGemma 2 weights (>5 GB) on macOS to prevent signed `hf-xet` URLs from expiring mid-transfer.
- **Scratch model hygiene:** Keep downloaded/converted model weights (`.litertlm`, `.gguf`, `.gturbo`, MLX directories) in Hugging Face cache or scratch directories outside git; never commit weight blobs. Commit only lightweight JSON/CSV/Markdown receipts under `benchmarks/results/`.
- **Local runtime inventory:**
  - `litert-lm` (`litert-lm run` / `litert-lm serve`) — mixed-precision 4/8-bit E4B (~4–5 GB RAM, OpenAI-compatible local server).
  - `llama-server` / `llama-cli` — GGUF (`ggml-org/medgemma-2`).
  - `mlx_lm` / `mlx_vlm` — Apple Silicon native MLX (`nativ-community/medgemma-2`).
  - `LocalMgr` (`~/projects/localmgr`) — native macOS orchestrator with OpenAI-compatible gateway at `http://127.0.0.1:4891/v1`.
  - `turbo-fieldfare` (`~/projects/turbo-fieldfare-dgem`) — Swift 6.2 + Metal 4 SSD-streaming runtime for Gemma 4 26B-A4B MoE (`.gturbo`).

---

## 3. Visual QA & Documentation Sync
- **Visually inspect compiled PDFs and charts:** Whenever compiling Typst PDFs (`docs/onboarding.pdf`) or generating benchmark charts, visually inspect every page/image with `read_file` before committing (check for clipped labels, split tables/code blocks, stretched justification, and Typst `~` non-breaking space traps). Report compiled PDF sizes before committing.
- **Keep Markdown & Typst synchronized:** Keep `docs/onboarding.md`, `docs/onboarding.typ`, and `docs/onboarding.pdf` in sync whenever benchmark telemetry or deployment guidance changes.

---

## 4. Beads (`bd`) & Git Commit Hygiene
- **Orphaned Dolt lock recovery:** If `bd` fails with `database "dolt" is locked`, follow `bd-dolt-troubleshooter`: run `find-dolt-server.sh` to isolate and stop **only** the PID bound to *this* repo's `.beads/dolt` (never `pkill` across other repos), clear stale `.beads/dolt-server.*` runtime files, then run `bd dolt start && bd dolt status`.
- **Export before commit:** After closing or updating `bd` issues, run `bd export -o .beads/issues.jsonl` and verify `git status` before staging/committing so `.beads/issues.jsonl` stays cleanly in sync.

---

## 5. Pre-Commit Audit
Before every commit or push, verify:
1. **Secrets, PHI & local-path hygiene:** Zero leaked tokens (`hf_...`), zero real PHI, and no hardcoded personal home paths (`/Users/...`) in committed docs or code (use `~` or env vars).
2. **Schema & link integrity:** All relative Markdown links resolve to existing files, all `.json` receipts parse cleanly, and Python scripts pass `ruff check`.
