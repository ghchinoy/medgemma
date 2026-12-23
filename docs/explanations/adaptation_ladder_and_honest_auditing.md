# The 6-Rung Adaptation Ladder, `MPQ-1` Leakage & Zero-LLM Auditing

> **HAI-DEF Non-Diagnostic Notice (`SOC-2018 29-1000`):** This explainer translates the empirical methodology of *Model Specializer* (Gao et al., 2026, [`arXiv:2612.25603v2`](https://arxiv.org/abs/2612.25603)) and our live Apple Silicon evaluation receipts into practical mental models for clinical AI builders under Google's [HAI-DEF Terms of Use](https://developers.google.com/health-ai-developer-foundations/terms). All benchmarks use synthetic zero-PHI vignettes or de-identified Public Domain / MIT clinical datasets, and all clinical outputs require independent clinician-in-the-loop (HITL) verification.

---

## 1. Why Fine-Tuning Is Rung 4, Not Rung 0

When a clinical prototype misses edge cases, the default engineering reflex is to jump straight to LoRA fine-tuning. Both **Gao et al. (2026), *Model Specializer*** ([`arXiv:2612.25603v2`](https://arxiv.org/abs/2612.25603)) and our own live Apple M5 receipts show why that reflex is usually backwards: fine-tuning carries real data-curation, overfitting, quantization, and lifecycle costs, and **below roughly 200 training examples (`N_train < 200`), structured prompting + constrained decoding + deterministic verification consistently outperform supervised fine-tuning (SFT)**.

Our **6-Rung Adaptation Ladder** ([`docs/clinical_patterns.md`](../clinical_patterns.md), [`docs/genkit_go_specializer.md`](../genkit_go_specializer.md)) forces teams to exhaust low-cost, high-auditability levers before touching model weights:

1. **Rung 0 — Direct End-to-End Prompting (`direct_e2e`):** Diagnostic baseline only; highest incomplete-chart guessing and `False-READY` risk.
2. **Rung 1 — Split Grounded Extraction + Declarative Rules (`split_raw`):** Separates neural chart reading from deterministic JSON policy logic.
3. **Rung 2 — Deterministic Verbatim-Span / Temporal Gates + Constrained Decoding + Model Step-Up:** Zero-LLM span verification, `max_age_days` recency checks, `response_format=json_schema` with bounded thinking, and comparing E4B vs. 26B-A4B MoE before training anything.
4. **Rung 3 — Disjoint-Validation Boundary-Rule Optimization:** Adding explicit clinical boundary definitions (either manually or via our closed-loop Genkit Go Specializer on a disjoint validation split).
5. **Rung 4 — Local LoRA Calibration (`mlx_lm.lora` + `mlx_lm.fuse`):** Permitted *only* after clearing `MPQ-1` split hygiene and deterministic `sft-gate` eligibility (`N_train >= 200`, non-math task, class-weighted or oversampled loss under severe skew).
6. **Rung 5 — Institutional Cloud Fine-Tuning & Shadow Validation (Vertex AI VPC):** Full `bfloat16` tuning and IRB-governed institutional chart validation.

Our own small-$N$ LoRA spike ([`benchmarks/results/adaptation_ladder.md`](../../benchmarks/results/adaptation_ladder.md)) demonstrated this firsthand: training an `E4B 8-bit` MLX LoRA on 28 verbatim-verified examples across 4 disjoint synthetic policies took only `4.3 min` (`11.31 GB` peak RAM) on Apple M5, yet yielded **0% net accuracy lift** (`4/6` on Stress v1, `11/12` on baseline) over base `E4B nothink` — whereas upgrading the deterministic schema to v1.2 dual-span conflict verification lifted the *untrained* base model to `6/6 (100.0%)` (`0%` `False-READY`).

Equally important are the two unconditional `sft-gate` hard vetoes encoded in [`scripts/audit_receipts.py`](../../scripts/audit_receipts.py):

- **Multi-step clinical math is never an SFT target (`HARD_VETO`):** Fine-tuning an LLM to compute `CHA2DS2-VASc`, `CURB-65`, or `CKD-EPI 2021 eGFR` in prose is brittle; extract typed arguments and call deterministic Python/Go calculators instead.
- **Severe class or background skew (`>= 80%`) under unweighted loss:** As shown in `arXiv:2612.25603v2`, unweighted SFT on 4B-class models collapses minority-class Entity Macro-F1; `sft-gate` requires explicit `class_weighted` or oversampled training when skew exceeds `80%`.

---

## 2. How `MPQ-1` Entity Leakage Silently Inflates Clinical Benchmarks

In *Model Specializer* (`arXiv:2612.25603v2`), **100% of critical methodological failures occurred in EDA and data splitting** — specifically entity/patient leakage and cross-split duplicate notes. In clinical datasets, a single patient often generates dozens of rows (multiple eligibility criteria, lab panels, or longitudinal notes). A naive random row split places the same patient in both `train` and `test`, letting a model score artificially high by memorizing patient histories rather than generalizing clinical reasoning.

When we bridged our harness to the Public Domain NIH dataset **`ncbi/TrialGPT-Criterion-Annotations`** ([`benchmarks/results/public_bridge/eval_trialgpt_bridge.md`](../../benchmarks/results/public_bridge/eval_trialgpt_bridge.md)), our deterministic `MPQ-1` auditor caught real upstream leakage immediately: **`44/44` patients in the upstream `training=False` split overlapped with `training=True`**.

Enforcing `MPQ-1` means three strict invariants verified in code (`prepare_grouped_splits()` in [`benchmarks/eval_stats.py`](../../benchmarks/eval_stats.py) and `scripts/audit_receipts.py data-hygiene`):

1. **Entity-grouped 3-way isolation (`train` / `val` / `test`):** Every split is partitioned strictly on the clinical grouping key (`patient_id` for TrialGPT, `PMID` for `qiaojin/PubMedQA`) with `assert train_groups.isdisjoint(test_groups)` and a SHA-256 split manifest.
2. **Normalized cross-split text deduplication:** Identical or whitespace-normalized clinical texts cannot appear across splits even under different IDs.
3. **Zero-leakage prompt guard during Rung 3 search:** In our Genkit Go Specializer ([`specializer/shootout.go`](../../specializer/shootout.go)), `ValidateProposalZeroLeakage` deterministically vetoes any orchestrator-proposed prompt that tries to memorize patient IDs, trial IDs (`NCT...`), PubMed IDs, or `annotation_id`s from validation error slices — keeping `test` hermetically sealed until the single final blind pass.

---

## 3. Why Raw Accuracy Lies: Macro-F1, `UNPARSEABLE`, All-Aspect Pass & Baseline Retention

Headline accuracy is one of the most misleading metrics in clinical AI because rare safety classes (such as an exclusion criterion, an equivocal `maybe`, or an inapplicable rule) carry disproportionate clinical risk while representing a small fraction of rows. Our evaluation stack ([`benchmarks/eval_stats.py`](../../benchmarks/eval_stats.py)) replaces single-number accuracy with four interlocking guardrails:

### A. Macro-F1 & Explicit `UNPARSEABLE` Sentinels
- **Macro-F1** weights every clinical class equally, so collapsing a rare safety class immediately drags down the primary score even if majority-class accuracy climbs. On our zero-shot TrialGPT bridge ([`eval_trialgpt_bridge.md`](../../benchmarks/results/public_bridge/eval_trialgpt_bridge.md)), stepping up from `E4B Q8_0` to `26B Q4_K_M` jumped Exact Accuracy by **`+20.8pp` (`51.4% → 72.2%`, 95% CI `[+6.9, +34.7]`)**, yet 6-class Macro-F1 rose only `+0.0216` (`0.5090 → 0.5306`, CI `[-0.0940, +0.2561]`) because 26B scored **`0.0000` F1 on `not applicable`** (`n=7`) and pushed `False-Eligible` to `30.8%`.
- **`UNPARSEABLE` sentinels** forbid dropping malformed JSON outputs. Every unparseable response counts as a false negative against every class, keeping grammar-free serving failures (`23.9%` on Base MLX and `21.7%` on Rung 3 MLX in [`spike4_lift_proof.md`](../../benchmarks/results/specializer/spike4_lift_proof.md)) completely visible.

### B. Non-Compensatory All-Aspect Pass
Clinical safety is **non-compensatory**: higher accuracy never compensates for unsafe `False-Eligible` rates, `False-READY` approvals, broken JSON, or ungrounded citations. Every candidate must clear *all* required gates simultaneously (`UNPARSEABLE == 0%`, `Grounding >= 95%`, `Macro-F1 >= 0.50` / `Routing >= 85%`, `False-Eligible <= 20%` / `False-READY == 0%`).

Two live receipts from our Genkit Go Specializer proved why this rule is indispensable:

- **Spike 2 — Safety Inversion Caught on `ncbi/TrialGPT` ([`spike2_orchestrator_shootout.md`](../../benchmarks/results/specializer/spike2_orchestrator_shootout.md)):** In a 3-iteration Rung 1–3 shootout targeting local `E4B Q8_0` (`N_test = 92`), the 100% local `26B Q4_K_M` orchestrator beat Vertex AI `gemini-4-neon` on raw blind accuracy (**`79.3%` vs. `69.6%`**, `+9.8pp` sig.) and Macro-F1 (`0.6008` vs. `0.5514`). Inspecting the generated rules revealed *why*: local 26B invented Rule 6 (*"when a hard exclusion is missing, default to `not excluded`"*), which exploited TrialGPT's gold-label skew (`not excluded` F1 `0.5135 → 0.8846`) while **inverting clinical safety risk** (`False-Eligible` worsened `24.3% → 32.4%`, `Guesses on Incomplete` rose `27.6% → 37.9%`). Meanwhile `gemini-4-neon` Iter 1 was the *only* candidate to pass `val` All-Aspect Pass (`13.3%` False-Eligible, `0.6111` Macro-F1). That discovery led us to harden `ShouldRetainCandidate()` in [`specializer/shootout.go`](../../specializer/shootout.go) so **All-Aspect Pass always outranks raw Macro-F1**.
- **Spike 4 — Silent Rare-Class Collapse Caught on 200-Iter LoRA ([`spike4_lift_proof.md`](../../benchmarks/results/specializer/spike4_lift_proof.md)):** On `N_train = 796` (the first dataset to legitimately clear `sft-gate`), a 200-iteration `class_weighted` fused MLX E4B LoRA lifted blind accuracy **`+18.5pp` (`44.6% → 63.0%`)**, crushed `UNPARSEABLE` (`23.9% → 0.0%`), ran **`3.5×` faster (`343.1s`)**, and achieved `13.5%` `False-Eligible` and `0.8075` Sentence F1. Yet it overfit (`final_val_loss = 0.030`) and **collapsed the ultra-rare `excluded` class (`n=8` train rows) from `0.5000 → 0.0000` F1**, dropping Macro-F1 to `0.4898` vs. Rung 3's `0.6177` (`-0.1279 [-0.2654, +0.0342]`). A team watching only accuracy or validation loss would have shipped a broken safety model; our gates issued **`NO-GO / BASELINE RETAINED`**.

### C. Baseline Retention, 2,000-Draw Paired Bootstrap CIs & Small-Sample Disclaimers
Every optimization is scored on aligned paired IDs using **2,000-draw paired bootstrap 95% confidence intervals** (`seed=42`) and **Baseline Retention**:

$$\Delta_{\text{retained}} = \max(0,\, M_{\text{opt}} - M_{\text{base}})$$

Whenever $\Delta \le 0$ or the 95% CI straddles zero on the primary metric, retained gain is `0.0` and the baseline stays locked. Whenever $N_{\text{test}} < 100$ or any minority class has support $< 30$, our harness automatically emits a **Small-Sample Statistical Variance Disclaimer** so pilot point estimates are never mistaken for powered institutional evidence.

---

## 4. What Graduation Gates 1 & 2 Proved in Practice

Putting all of these guardrails together produced two contrasting — and equally valuable — live outcomes on Apple M5:

### Gate 1 (`ncbi/TrialGPT`, Blind `N_test = 92`) — When Rung 3 & Early-Stopped Hybrid LoRA Both Win
In [`benchmarks/results/specializer/gate1_trialgpt_all_aspect.md`](../../benchmarks/results/specializer/gate1_trialgpt_all_aspect.md), simply enforcing our hardened `ShouldRetainCandidate()` policy (preserving `val`-passing Iter 1 rules instead of chasing Iter 2's unsafe Macro-F1 spike) unlocked **two independent full `All-Aspect PASS` winners**:

| Candidate (`N_test = 92` blind) | Exact Acc | 6-Class Macro-F1 | False-Eligible (`<=20%`) | `UNPARSEABLE` | Wall Time | All-Aspect Pass |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`G1-A`:** Pure Rung 3 (`GGUF E4B Q8` + Iter 1 Rules, GBNF) | `59.8%` (`+10.9pp` sig.) | **`0.5257`** (`+0.1487` sig.) | `18.9%` | `0.0%` | `459.1s` | **`PASS`** |
| **`G1-B`:** Hybrid Rung 3 + `50`-iter Fused MLX LoRA | **`62.0%`** (`+17.4pp` sig.) | `0.5124` | **`13.5%`** | `0.0%` | **`229.0s`** (`2.0×–5.3×` faster) | **`PASS`** |
| **`G1-C`:** Hybrid Rung 3 + `100`-iter Fused MLX LoRA | `46.7%` | `0.4218` (`-0.1959` sig. drop vs. R3 MLX) | `10.8%` | `0.0%` | `218.9s` | `FAIL` (`NO-GO`) |

Gate 1 empirically mapped the Rung 4 early-stopping curve: **`50` iterations (`PASS`) beat `100` iterations (`FAIL`) and Spike 4's `200` iterations (`FAIL`)**, showing that early-stopped LoRA + Rung 3 rules can distill JSON format (`0%` `UNPARSEABLE`) and speed (`2.0×–5.3×` faster) without collapsing Macro-F1.

### Gate 2 (MIT `qiaojin/PubMedQA`, Blind `N_test = 300`) — When an Honest `NO-GO / ESCALATE` Saves Weeks
In [`benchmarks/results/specializer/gate2_pubmedqa_replication.md`](../../benchmarks/results/specializer/gate2_pubmedqa_replication.md), we replicated the exact same Genkit Go control plane on a PMID-grouped `PubMedQA` split (`N_train = 600`, `N_val = 60`, **`N_test = 300 >= 100`** with minority **`maybe = 33 >= 30`**) — **disabling the Small-Sample Variance Disclaimer (`small_sample_disclaimer_triggered = false`) for the first time in this repository**.

- **Rung 3 (`gemini-4-neon` + `gemini-helium`):** Across 3 validation iterations, no rule set beat Base `E4B Q8_0` (`Iter 0`: `70.0%` acc / `0.6418` Macro-F1 on `val`). `ShouldRetainCandidate()` honestly retained Baseline (`59.7%` acc / `0.5353` Macro-F1 on blind `test`, `NO-GO / BASELINE RETAINED`).
- **Rung 4 (`80`-iter `class_weighted` Fused MLX LoRA):** Cleared `sft-gate` (`N_train = 600 → 926` oversampled rows) and ran `2.3×` faster (`1,001.2s` vs. `2,316.7s`), but delivered non-significant blind deltas (**`+1.00pp [-2.33, +4.00]`** accuracy, **`+0.0010 [-0.0356, +0.0393]`** Macro-F1, `maybe` F1 stagnant at `0.2087`, `1/300` `0.3%` `UNPARSEABLE`).

With full statistical power, the Specializer issued **`NO-GO / ESCALATE`** — proving that `E4B` with thinking disabled hits a **model-capacity floor** on equivocal biomedical synthesis (`maybe`) and directing the team to step up to thinking-enabled inference (`--thinking-budget 512`) or `26B-A4B MoE` instead of wasting cycles tuning a capped model.

---

## 5. Why Reference-Free LLM Judges Are Prohibited (Zero-LLM Auditing)

In `arXiv:2612.25603v2`, decoupling an independent Auditor with hard-veto power cut evidence-grounding failures by 80% and stopped optimization agents from writing persuasive post-hoc excuses for flat or negative runs. We push that principle one step further: **our Auditor ([`scripts/audit_receipts.py`](../../scripts/audit_receipts.py)) uses zero LLMs.**

Why prohibit reference-free LLM-as-a-judge loops in clinical optimization?

1. **No self-grading collusion:** A judge LLM shares the same clinical blind spots and verbosity biases as the generator LLM; it cannot verify whether a split leaked patients, whether a verbatim span exists in a chart, or whether a Markdown table matches its JSON receipt.
2. **Deterministic hard vetoes:** `data-hygiene` asserts zero entity overlap and zero cross-split duplicates; `sft-gate` enforces `N_train >= 200`, math vetoes, and skew weighting; `receipts` cross-checks every Markdown metric cell against authoritative JSON receipts and **hard-vetoes post-hoc rationalization prose whenever $\Delta \le 0$** (verified at `100%` veto rate across 7 Go `-race` tests in [`spike1_control_plane_report.md`](../../benchmarks/results/specializer/spike1_control_plane_report.md)).
3. **Reproducible institutional provenance:** Hospital AI governance committees and IRBs can inspect deterministic code, SHA-256 split manifests, and signed JSON/CSV receipts without trusting an opaque judge prompt.

---

## Further Reading

- Previous conceptual explainer: [Why Split Neuro-Symbolic Extract-Verify Beats End-to-End Clinical Prompting](why_split_extract_verify.md)
- Governance & scope boundaries: [HAI-DEF Non-Diagnostic Boundaries, `SOC-2018 29-1000` Scope & Local-to-Institutional Trust](hai_def_and_clinical_safety_boundaries.md)
- Graduated Specializer architecture & receipts: [`docs/genkit_go_specializer.md`](../genkit_go_specializer.md)
