# Genkit Go MedGemma 2 Specializer — Architecture, Techniques, Empirical Evidence & Practitioner Guide

> **Graduated Control Plane (`medgemma-czo.4`) — HAI-DEF Non-Diagnostic (`SOC-2018 29-1000`):** This guide documents our graduated **Genkit Go (`v1.15.0`)** adaptation of *Model Specializer* (Gao et al., 2026, [`arXiv:2612.25603v2`](https://arxiv.org/abs/2612.25603)) under top-level [`specializer/`](../specializer/) with portable operator skill [`skills/medgemma-specializer/SKILL.md`](../skills/medgemma-specializer/SKILL.md). All experiments operate exclusively on 100% synthetic or Public Domain / MIT de-identified datasets (zero real PHI), enforce explicit **Clinician-in-the-Loop (`HITLGate`)** sign-off, and back every claim with audited JSON/CSV receipts under [`benchmarks/results/specializer/`](../benchmarks/results/specializer/).

---

## 1. What Our Specializer Variant Is (and How It Adapts *Model Specializer*)

In *Model Specializer* ([`arXiv:2612.25603v2`](https://arxiv.org/abs/2612.25603)), the Google Health / MedGemma team showed that automating LLM fine-tuning safely requires far more than wrapping a training script in an agent loop: **100% of critical methodological failures occurred in EDA and data splitting (`MPQ-1`)**, small-$N$ text SFT (`N_train < 200`) routinely loses to prompting + constrained decoding, severe class/background skew degrades 4B Macro-F1 under unweighted SFT, and **only a decoupled Auditor with hard-veto power** reliably blocks evidence-grounding drift and post-hoc rationalization on $\Delta \le 0$ runs.

Our variant preserves every statistical and methodological invariant of *Model Specializer* while replacing the original ADK + older Gemini + cloud-only stack with a **typed Go control plane** designed for **local Apple Silicon MedGemma 2** workflows (and optional Vertex AI Gemini orchestration):

| Dimension | Original *Model Specializer* (`arXiv:2612.25603v2`) | Our Genkit Go Variant (`specializer/`) |
| :--- | :--- | :--- |
| **Control Plane** | Python ADK multi-agent orchestration | **Genkit Go (`v1.15.0`)** typed `DefineFlow` / `DefineTool` state machine + **Genkit Developer UI** visual trace inspection + append-only JSONL run ledger |
| **Orchestrator & Worker Brains** | Older Gemini models | **Pluggable per role** via env vars: Vertex AI (**`vertexai/gemini-4-neon`** orchestrator + **`vertexai/gemini-helium`** worker), Google AI (`googleai/...`), or **100% local offline MedGemma 2 26B (`compat_oai`)** |
| **Target Model Specialized** | Gemma / MedGemma (4B–27B) | Local **MedGemma 2 E4B** (`Q8_0` GGUF / `MLX 8-bit`) and **26B-A4B MoE** (`Q4_K_M` / `MLX 4-bit`) |
| **Decoupled Auditor** | Independent LLM auditor with hard veto | **Zero-LLM deterministic Go → Python Auditor** wrapping [`scripts/audit_receipts.py`](../scripts/audit_receipts.py) (`data-hygiene`, `sft-gate`, `receipts`) + [`benchmarks/eval_stats.py`](../benchmarks/eval_stats.py) — zero self-grading collusion, zero reference-free LLM judges |
| **Training & Fusion Execution** | Cloud GPU training loops | **Async local Apple Silicon worker** (`scripts/mlx_lora_worker.py` → `mlx_lm.lora` + `mlx_lm.fuse`) guarded by an OS PID **Single-Model-Owner mutex** (`AppleSiliconMutex`), checkpoint crash-recovery, and `memory_pressure -Q` probes *(extensible to Vertex AI Managed Tuning)* |
| **Data & Artifact Hygiene** | Institutional / benchmark datasets | Raw public datasets & scratch weights strictly gitignored in `.run/`; only deterministic SHA-256 split manifests and sanitized JSON/CSV/MD receipts committed under `benchmarks/results/specializer/` |

### Control-Plane Architecture

```text
specializerFlow / rung13ShootoutFlow  (Genkit Go v1.15+ · Dev UI Traceable · JSONL Ledger)
  │
  ├─ Stage 1: auditMPQ1DataHygiene      ──▶ scripts/audit_receipts.py data-hygiene  [HARD_VETO on leakage]
  ├─ Stage 2: evaluateSFTEligibility    ──▶ scripts/audit_receipts.py sft-gate      [HARD_VETO math / NO_GO N<200]
  ├─ Stage 3: Baseline Evaluation       ──▶ locked blind baseline receipt (zero test-set peeking)
  ├─ Stage 4: Closed-Loop Adaptation    ──▶ Rung 1-3: Worker error diagnosis + Orchestrator JSON boundary rules
  │                                                   + Zero-Leakage Prompt Guard + Non-Compensatory Selection
  │                                         Rung 4:   AppleSiliconMutex -> startTrainJob / pollTrainJob
  │                                                   (class_weighted mlx_lm.lora + nan/0-token guard) -> fuseAdapter
  └─ Stage 5: auditBenchmarkReceipts    ──▶ 2,000-draw paired bootstrap 95% CIs + Baseline Retention
                                            + Zero-LLM Receipt-Grounding & Anti-Rationalization HARD VETO -> HITLGate
```

---

## 2. Core Optimization & Auditing Techniques (How Every Guardrail Works)

### A. Strict 3-Way `MPQ-1` Entity-Grouped Splitting (Zero Leakage)
Real clinical datasets frequently repeat the same patient across multiple rows (e.g., in Public Domain NIH `ncbi/TrialGPT-Criterion-Annotations`, **`44/44` upstream test patients overlapped with train**). Our [`scripts/trialgpt_eval_runner.py`](../scripts/trialgpt_eval_runner.py) enforces a deterministic 3-way split keyed on `patient_id` (`seed=42`):
- **`train` (`N=796`)**: Used strictly for Rung 4 SFT when `sft-gate` passes.
- **`val` (`N=36–48`, disjoint patients)**: The *only* split exposed to the Worker/Orchestrator during Rung 1–3 search and LoRA validation-loss checks.
- **`test` (`N=92`, disjoint patients)**: Hermetically sealed until the single final blind evaluation.
- **Zero-Leakage Prompt Guard (`ValidateProposalZeroLeakage` in [`shootout.go`](../specializer/shootout.go)):** Deterministically vetoes any orchestrator prompt that tries to memorize patient IDs, trial IDs (`NCT...`), PubMed IDs (`PMID`/`pubid`), or `annotation_id`s from error slices.

### B. Adaptation Ladder Exhaustion & Deterministic `sft-gate`
The control plane enforces climbing the Adaptation Ladder lowest-cost first:
1. **Rungs 1–3 (Zero Training):** Exhaust `response_format=json_schema`, thinking-budget control (`--reasoning off --reasoning-budget 0` on `llama-server`; `--thinking-budget 512` on `litert-lm >= 0.21`), deterministic rule predicates (`absent_means`, `max_age_days`, dual-span conflict promotion), and automated boundary-rule optimization on disjoint `val`.
2. **Rung 4 Unlock (`sft-gate`):** Local LoRA is permitted **only** when `MPQ-1` passes, `task_type` is not multi-step clinical arithmetic (`HARD_VETO`), `N_train >= 200` (`NO_GO_PREFER_PROMPTING` otherwise), and severe class skew (`>= 80%`) uses weighted/oversampled training rather than unweighted SFT.

### C. Non-Compensatory All-Aspect Pass & Baseline Retention
Raw accuracy hides rare-class collapses and clinical safety regressions. Every candidate must clear **all required gates simultaneously** (`UNPARSEABLE <= 0%`, `Sentence/Span Grounding >= 95%`, `Macro-F1 >= 0.50` / `Routing >= 85%`, `False-Eligible <= 20%` / `False-READY == 0%`).
- **`ShouldRetainCandidate()` ([`shootout.go`](../specializer/shootout.go)):** Never allows a candidate that breaks `All-Aspect Pass` or regresses `UNPARSEABLE` to displace a passing candidate, even if its raw Macro-F1 or accuracy is higher.
- **2,000-Draw Paired Bootstrap (`seed=42`) & Baseline Retention:** Promotion requires $\Delta_{\text{retained}} = \max(0, M_{\text{opt}} - M_{\text{base}}) > 0$ on aligned paired IDs without regressing safety gates. Whenever $\Delta \le 0$, the system emits **`NO-GO / BASELINE RETAINED`** with zero post-hoc rationalization (vetoed deterministically by `scripts/audit_receipts.py receipts`).

### D. Apple Silicon Single-Model-Owner Mutex & Async MLX Worker Hygiene
Running a 5–25 minute `mlx_lm.lora` job synchronously inside an HTTP/Genkit Dev UI call causes timeouts, and loading eval + training models concurrently on a 32 GiB Mac invalidates telemetry or OOMs:
- **[`AppleSiliconMutex`](../specializer/mutex.go):** Atomic `O_EXCL` PID lockfile with automatic dead-PID stale-lock recovery, live `memory_pressure -Q` & `pgrep` host guards, and repo-scoped PID teardown (never kills external user servers).
- **[`AsyncLoRAWorker`](../specializer/worker.go) + [`scripts/mlx_lora_worker.py`](../scripts/mlx_lora_worker.py):** Launches training asynchronously (`startTrainJob` → `pollTrainJob` → `fuseAdapter`), writes atomic `status.json` checkpoints (`--save-every`), detects crashed PIDs as `INTERRUPTED_RESUMABLE` with automatic `last_checkpoint_path` recovery, applies seeded `class_weighted` minority oversampling strictly inside `train.jsonl`, and **hard-fails on `Trained Tokens 0` / `Train loss nan`** (a real silent-exit-0 trap caught during Spike 3 when `--mask-prompt` truncated long prompts at `max_seq_length=1024`).

---

## 3. Empirical Evidence Scorecard Across Spikes 1–4 & Graduation Gates 1–2 (Apple M5, 32 GiB)

Every spike below is backed by committed, sanitized receipts under [`benchmarks/results/specializer/`](../benchmarks/results/specializer/):

| Spike | What Was Tested | Headline Verified Telemetry | Verdict | Receipt |
| :--- | :--- | :--- | :---: | :--- |
| **Spike 1 (`medgemma-ran.1`)** | Genkit Go `v1.15.0` 5-stage control plane, lazy plugins, JSONL ledger & deterministic hard-veto Auditor | `7/7` Go `-race` tests PASS (`100%` veto on `MPQ-1` leak, `clinical_calculation` math SFT, `N<200` Rung 4, tampered/rationalized reports); **`895 ms`** end-to-end CLI pass across `6` rows / `42` cells | **GO** | [`spike1_control_plane_report.md`](../benchmarks/results/specializer/spike1_control_plane_report.md) |
| **Spike 3 (`medgemma-ran.3`)** | `AppleSiliconMutex`, async `startTrainJob`/`pollTrainJob`/`fuseAdapter`, crash recovery & live M5 E4B `class_weighted` train + `mlx_lm.fuse` | `10/10` Go `-race` + `2/2` pytest PASS; live M5 (`seq=1536`): **`18.1s`** train (`12.09 GB` peak RAM, Val `0.740→0.624`) + **`5.91s`** `mlx_lm.fuse`, `ZERO_ORPHAN_MLX_PIDS`; caught & hardened `--mask-prompt` `1024` NaN truncation trap | **GO** | [`spike3_async_lora_worker.md`](../benchmarks/results/specializer/spike3_async_lora_worker.md) |
| **Spike 2 (`medgemma-ran.2`)** | Live 3-iter Rung 1–3 shootout on `ncbi/TrialGPT` targeting local **`E4B Q8_0` (`llama-server` GBNF)** | **`0` parse errors, `0` vetoes** in both arms. Blind `N_test=92` vs. Base (`48.9%` / `0.3770` Macro-F1): **Arm A (`vertexai/gemini-4-neon` + `gemini-helium`)** **`69.6%` (`+20.7pp` sig.) / `0.5514` (`+0.1744` sig.)** with stronger safety (`24.1%` Guesses on Inc., only arm passing `val` All-Aspect Pass at `13.3%` False-Elig); **Arm B (Local `26B Q4_K_M`, 7 clean swaps)** **`79.3%` (`+30.4pp` sig.) / `0.6008` (`+0.2238` sig.)** but inverted Rule 6 safety (`32.4%` False-Elig, `37.9%` Guesses) | **GO** *(safety gate hardened)* | [`spike2_orchestrator_shootout.md`](../benchmarks/results/specializer/spike2_orchestrator_shootout.md) |
| **Spike 4 (`medgemma-ran.4`)** | Scientific lift proof on **`MLX E4B 8-bit`**: Base vs. Rung 3 (`gemini-4-neon`) vs. Rung 4 Fused `class_weighted` LoRA (`N_train=796`, `sft-gate=ELIGIBLE`, 200 iters, `5.5 min`, `10.14 GB`) | Blind `N_test=92`: **Base** `44.6%` / `0.4882` / `23.9%` `UNP`; **Rung 3** `57.6%` (`+13.0pp` sig.) / **`0.6177` (`+0.1295` sig.)** / `21.7%` `UNP`; **Rung 4 Fused LoRA** **`63.0%` (`+18.5pp` sig. vs base)** / **`0.0%` `UNP`** / **3.5× faster (`343s`)** / best **`13.5%` False-Elig**, **`10.3%` Guesses**, **`0.8075` Sent F1**, **but `0.4898` Macro-F1 (`-0.1279` vs Rung 3)** due to `excluded` (`n=8`) collapse (`0.50→0.00`) | **Honest `NO-GO / BASELINE RETAINED` vs Rung 3 on Macro-F1** *(GO for auditing)* | [`spike4_lift_proof.md`](../benchmarks/results/specializer/spike4_lift_proof.md) |
| **Gate 1 (`medgemma-czo.2`)** | Full Non-Compensatory All-Aspect Pass on blind `ncbi/TrialGPT` (`N_test=92`): Pure Rung 3 (`G1-A` Iter 1 GBNF) & Hybrid R3 + Early-Stopped LoRA (`G1-B` `50` iters vs. `G1-C` `100` iters) | **Two full `All-Aspect PASS` winners**: **`G1-A`** (`59.8%` acc `+10.9pp` sig., **`0.5257`** Macro-F1 `+0.1487` sig., `18.9%` False-Elig, `0%` UNP) & **`G1-B`** (**`62.0%`** acc `+17.4pp` sig., `0.5124` Macro-F1, **`13.5%` False-Elig**, **`13.8%` Guesses**, **`0.7811` Sent F1**, **`229s`** `2×–5.3×` faster); `G1-C` (`100` iters) regressed (`0.4218`, `FAIL`) confirming early stopping | **`PASS` (Gate 1 Cleared)** | [`gate1_trialgpt_all_aspect.md`](../benchmarks/results/specializer/gate1_trialgpt_all_aspect.md) |
| **Gate 2 (`medgemma-czo.3`)** | Multi-dataset replication on MIT `qiaojin/PubMedQA` `pqa_labeled` (`MPQ-1` PMID-grouped `600` train / `60` val / **`300` blind test**, `maybe=33 >= 30`, **Small-Sample Disclaimer OFF**) | **`0` parse errors, `0` vetoes, `0.0%` UNP, `100.0%` grounding**. Rung 3 honestly retained Baseline (`59.7%` / `0.5353` Macro-F1); `sft-gate=ELIGIBLE` Rung 4 `class_weighted` 80-iter LoRA (`201s`, `11.42 GB`) yielded non-significant `+1.0pp [-2.3, +4.0]` acc / `+0.0010 [-0.0356, +0.0393]` Macro-F1 (`maybe` F1 `0.21`), proving E4B thinking-off capacity floor & issuing audited **`NO-GO / ESCALATE`** | **`PASS` (Gate 2 Cleared)** *(Honest `NO-GO / ESCALATE` for E4B)* | [`gate2_pubmedqa_replication.md`](../benchmarks/results/specializer/gate2_pubmedqa_replication.md) |

---

## 4. Practitioner Usage Guide: Running the Specializer on Your Own Zero-PHI Baseline

### Step 1 — Verify the Control Plane & Explore Traces in Genkit Dev UI
```bash
cd specializer
go test -v -race ./...

# Launch Genkit Developer UI to visually inspect specializerFlow, rung13ShootoutFlow,
# and all 7 deterministic Auditor + Async LoRA tools
npx genkit-cli start -- go run .
```

### Step 2 — Run a Rung 1–3 Closed-Loop Optimization Shootout (Zero Training)
Choose your orchestrator/worker pair via environment variables (zero code changes):

- **Option A — Vertex AI (`vertexai/gemini-4-neon` + `vertexai/gemini-helium`, recommended for strongest clinical-safety reasoning):**
  ```bash
  # Start local target MedGemma 2 E4B server (:8092, GBNF json_schema, thinking off)
  llama-server -m <path/medgemma-2-E4B-it-Q8_0.gguf> \
    --host 127.0.0.1 --port 8092 -ngl 99 -np 1 -c 8192 --jinja --reasoning off --reasoning-budget 0

  # Run 3 closed-loop validation iterations + 1 blind held-out test pass (-dataset-bench trialgpt|pubmedqa)
  cd specializer
  GOOGLE_CLOUD_PROJECT=<your-gcp-project> GOOGLE_CLOUD_LOCATION=global \
  SPECIALIZER_ORCHESTRATOR=vertexai/gemini-4-neon \
  SPECIALIZER_WORKER=vertexai/gemini-helium \
  NO_PROXY=127.0.0.1,localhost \
  go run . -shootout -dataset-bench trialgpt \
    -arm-name vertexai_neon_helium \
    -iterations 3 -max-val-rows 36 \
    -target-base-url http://127.0.0.1:8092/v1 \
    -target-model medgemma-2-E4B-it-Q8_0.gguf \
    -run-blind-test \
    -shootout-out-dir ../.run/my_shootout
  ```
- **Option B — 100% Local Offline (`medgemma/medgemma-2-26B-A4B-it-Q4_K_M.gguf`):** Point `SPECIALIZER_ORCHESTRATOR` and `SPECIALIZER_WORKER` to local `medgemma/...` (swap models sequentially via a single-model-owner mux on 32 GiB Macs so only one GGUF is resident in Metal RAM at a time).

### Step 3 — Run Rung 4 Fused LoRA Only After Clearing `MPQ-1` & `sft-gate`
```bash
# 1. Verify MPQ-1 split hygiene & sft-gate (N_train >= 200, zero leakage)
uv run python scripts/spike4_trialgpt_lora.py --export-only

# 2. Run Base vs. Rung 3 vs. class_weighted Rung 4 LoRA + mlx_lm.fuse + 2,000-draw paired CIs
HF_HUB_DISABLE_XET=1 NO_PROXY=127.0.0.1,localhost \
  uv run python scripts/spike4_trialgpt_lora.py \
  --iters 100 --num-layers 8 --lr 2e-5 --max-seq-length 1536 --loss-weighting class_weighted
```

---

## 5. Five High-Leverage Optimization Frontiers Uncovered by Our Baseline

Now that we have an audited, non-saturated baseline across Rungs 1, 3, and 4 on `ncbi/TrialGPT`, five concrete optimization experiments stand out immediately for future contributors:

1. **Hybrid Rung 3 + Early-Stopped Rung 4 Fused LoRA (`50–100` iters):** Spike 4 showed Rung 4 LoRA crushed `UNPARSEABLE` (`23.9% → 0.0%`), sped up inference **3.5×**, and delivered the best `False-Eligible` (`13.5%`), `Guesses on Incomplete` (`10.3%`), and `Sentence F1` (`0.8075`), while 200 iters overfit `excluded` (`val_loss → 0.030`). Early stopping at `50–100` iters *plus* appending `gemini-4-neon`'s Rung 3 boundary rules at inference time is the highest-probability path to clearing **full Non-Compensatory All-Aspect Pass** on blind `N_test=92`.
2. **True Token-Level / Focal Class-Weighted Loss for Ultra-Rare Safety Classes (`n < 20`):** Row-level `4×` oversampling (`8 → 32` rows) wasn't enough to prevent `excluded` collapse at 200 iters. Implementing inverse-frequency loss weighting or synthetic minority augmentation (validated strictly against gold definitions on `val`) targets rare safety classes directly.
3. **Grammar-Constrained MLX Serving (Outlines / GBNF-in-MLX) vs. `llama-server`:** Spike 4's Rung 3 MLX arm cleared **every clinical threshold** (`Macro-F1 = 0.6177`, `False-Eligible = 18.9%`, `Grounding = 100%`) and failed *only* `UNPARSEABLE` (`21.7%`) because `mlx_lm.server` lacks GBNF `json_schema`. Adding constrained decoding to MLX serving — or exporting fused MLX LoRA back to GGUF for `llama-server` — immediately closes that gap.
4. **Cross-Dataset Generalization (`PubMedQA` & `NCBI-Disease` / `BC5CDR`):** Test the exact same Genkit Go flows on `PubMedQA` (`pqa_labeled`, MIT, `N_test=200` turning off the Small-Sample Variance Disclaimer) and `NCBI-Disease`/`BC5CDR` (~90% background-token skew) to validate domain generality.
5. **Pluggable Vertex AI Managed Tuning Worker:** Add a cloud training tool implementing the exact same `startTrainJob` / `pollTrainJob` Go interface for `bfloat16` 26B LoRA/full tuning and HIPAA BAA-eligible institutional pipelines.

---

## 6. Evidence-Backed Graduation Status: **`GRADUATED` (`medgemma-czo.4`)**

**Status: `GRADUATED`** — promoted from `examples/genkit-go-specializer/` to top-level, CI-tested **[`specializer/`](../specializer/)** with portable operator skill **[`skills/medgemma-specializer/SKILL.md`](../skills/medgemma-specializer/SKILL.md)** after clearing both empirical graduation criteria:

1. **Gate 1 (`medgemma-czo.2` — `PASS`):** Both **Pure Rung 3 (`G1-A`, `0.5257` Macro-F1 `+0.1487` sig., `18.9%` False-Elig, `0%` `UNPARSEABLE`)** and **Hybrid Rung 3 + Early-Stopped 50-iter Fused MLX LoRA (`G1-B`, `62.0%` acc `+17.4pp` sig., `0.5124` Macro-F1, `13.5%` False-Elig, `0.7811` Sent F1, `229s`)** cleared **full Non-Compensatory All-Aspect Pass** on blind `ncbi/TrialGPT` (`N_test=92`) — [`gate1_trialgpt_all_aspect.md`](../benchmarks/results/specializer/gate1_trialgpt_all_aspect.md).
2. **Gate 2 (`medgemma-czo.3` — `PASS`):** Cleanly replicated the Genkit Go control plane and `scripts/mlx_lora_worker.py` onto a second public clinical dataset — MIT `qiaojin/PubMedQA` `pqa_labeled` (`N_test=300 >= 100`, `maybe=33 >= 30`, **Small-Sample Variance Disclaimer off**) — with zero parse errors, zero vetoes, honest `NO-GO / BASELINE RETAINED` at Rung 3, and an audited **`NO-GO / ESCALATE`** verdict when Rung 4 LoRA-80 confirmed an E4B thinking-off capacity floor — [`gate2_pubmedqa_replication.md`](../benchmarks/results/specializer/gate2_pubmedqa_replication.md).

### References
- Gao, C., et al. (2026). *Model Specializer: An Agentic System to Democratize LLM Fine-Tuning.* Google. [`arXiv:2612.25603v2`](https://arxiv.org/abs/2612.25603).
- Companion guides: [`specializer/README.md`](../specializer/README.md) · [`skills/medgemma-specializer/SKILL.md`](../skills/medgemma-specializer/SKILL.md) · [`docs/CLINICIAN_SCENARIOS.md`](CLINICIAN_SCENARIOS.md) · [`docs/clinical_patterns.md`](clinical_patterns.md) · [`docs/clinician_technologist_skills_guide.md`](clinician_technologist_skills_guide.md).
