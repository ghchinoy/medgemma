---
name: medgemma-eval-calibrator
description: Establishes statistical trust and calibration metrics for MedGemma 2 clinical verification workflows, runs incomplete-chart ablation benchmarks (benchmarks/eval_abstention.py), computes Macro-F1, UNPARSEABLE rates, 2,000-draw paired bootstrap 95% CIs, Small-Sample Variance Disclaimers, and Non-Compensatory All-Aspect Pass gates (benchmarks/eval_stats.py), enforces independent Receipt-Grounding, Anti-Rationalization, MPQ-1 split-hygiene, and SFT Eligibility validators (scripts/audit_receipts.py), replays rule/schema fixes offline via --rescore, and guides decisions along the 6-Rung Adaptation Ladder. Use when evaluating hallucination or abstention rates, comparing models or modes with paired CIs, auditing benchmark reports, or deciding whether fine-tuning is actually justified.
license: Apache-2.0
compatibility: Requires Python >= 3.11, uv, and a local OpenAI-compatible MedGemma 2 server (llama-server, litert-lm serve, LocalMgr) for live runs; --compare, --pair, --rescore, and scripts/audit_receipts.py work 100% offline.
---

# MedGemma 2 Evaluation, Abstention & Trust-Calibration Skill

Use this skill to **measure clinical trust with statistical rigor**, run independent deterministic receipt audits, and prevent premature or rationalized fine-tuning.

---

## 1. Core Calibration & Verification Principles

1. **Never gate trust on raw model-reported confidence or raw accuracy alone.** Live Apple M5 benchmarks (`medgemma-l88.2`) showed MedGemma 2 E4B and 26B emit `1.00` confidence even when routing is wrong (`ECE = 0.083–0.167`). Always evaluate **Macro-F1**, **per-class recall**, **verbatim span grounding**, and an explicit **`UNPARSEABLE` sentinel** (never drop or silently coerce malformed outputs — count them as false negatives).
2. **Enforce a Non-Compensatory All-Aspect Pass gate.** Every required safety and quality threshold (`False-READY <= 0.0%`, `Guesses on Incomplete <= 0.0%`, `UNPARSEABLE == 0.0%`, `Span Grounding >= 95%`, `Routing Accuracy >= 85%`) must pass **simultaneously**. Never average away a clinical safety regression.
3. **Apply Baseline Retention & Anti-Rationalization.** Compare candidate changes via **2,000-draw paired non-parametric bootstrap 95% CIs** (`--pair`). Report $\Delta_{\text{retained}} = \max(0, M_{\text{opt}} - M_{\text{base}})$. Whenever $\Delta \le 0$ or a safety metric regresses, declare **`NO-GO / BASELINE RETAINED`** with zero post-hoc excuses (never blame "noisy labels", "timeouts", or argue to "promote anyway").
4. **Always emit a Small-Sample Statistical Variance Disclaimer** whenever $N_{\text{test}} < 100$ or any minority class has support $< 30$ (computed automatically by [`benchmarks/eval_stats.py`](../../benchmarks/eval_stats.py)).
5. **Audit every report independently with zero-LLM validators.** Run [`scripts/audit_receipts.py`](../../scripts/audit_receipts.py) (`data-hygiene`, `receipts`, `sft-gate`) to hard-veto split leakage (`MPQ-1`), ungrounded metrics, rationalization prose, or premature SFT.
6. **Never use reference-free LLM-as-a-judge for clinical optimization.** Ground evaluation strictly against gold synthetic/de-identified labels, deterministic verbatim-span verification, and deterministic rule/calculator engines.
7. **Always enforce single-model-owner clean-host hygiene** during live runs (`pgrep` zero competing servers, `max_tokens >= 2048`, `NO_PROXY=127.0.0.1,localhost`, zero real PHI).

---

## 2. Step-by-Step Evaluation & Calibration Procedure

### Step 1 — Verify MPQ-1 Data Hygiene Before Evaluating or Splitting
Confirm zero entity/patient/pack/domain overlap, zero cross-split normalized duplicate texts, and zero corrupted labels before touching model weights or comparing suites:

```bash
# Built-in LoRA train vs. held-out eval suites
uv run python scripts/audit_receipts.py data-hygiene

# Custom train/val/test JSON or JSONL splits
uv run python scripts/audit_receipts.py data-hygiene \
  --split train=path/to/train.jsonl \
  --split test=path/to/test.jsonl \
  --group-key patient_id --text-key chart_text --label-key label
```

When preparing new test/benchmark subsets, use `prepare_grouped_splits()` or `prepare_bootstrap_sample_manifest()` in [`benchmarks/eval_stats.py`](../../benchmarks/eval_stats.py) so grouping and SHA-256 manifests are deterministic.

### Step 2 — Run the Incomplete-Chart Ablation Harness
Evaluate Direct End-to-End vs. Split Raw vs. Split + Deterministic Span Gate on the baseline suite (`benchmarks/cases/abstention_eval_v1.json`), noisy EHR stress suite (`benchmarks/cases/abstention_stress_v1.json`), or a custom builder suite:

```bash
# Recommended llama-server structured decoding (launch server with --jinja --reasoning off --reasoning-budget 0
# so older E4B GGUF templates also disable <|channel>thought cleanly)
NO_PROXY=127.0.0.1,localhost uv run python benchmarks/eval_abstention.py \
  --base-url http://127.0.0.1:8091/v1 \
  --model medgemma-2-26B-A4B-it-Q4_K_M.gguf \
  --label 26B-llama-Q4-json-nothink \
  --cases benchmarks/cases/abstention_stress_v1.json \
  --json-schema --no-thinking \
  --max-tokens 2048
```

When comparing models or serving modes, stop the first server cleanly before starting the second, then render the side-by-side matrix (automatically emitting Routing 95% CIs, Macro-F1, `UNPARSEABLE` rate, All-Aspect Pass, and any Small-Sample Variance Disclaimer):

```bash
uv run python benchmarks/eval_abstention.py \
  --compare benchmarks/results/eval_abstention_BASE.json benchmarks/results/eval_abstention_CAND.json
```

### Step 3 — Run 2,000-Draw Paired Bootstrap Comparison & Baseline Retention
Always compare a candidate against its baseline on paired `case_id`s before claiming an improvement:

```bash
uv run python benchmarks/eval_abstention.py \
  --pair benchmarks/results/eval_abstention_BASE.json benchmarks/results/eval_abstention_CAND.json \
  --paired-mode split_span_gated \
  --bootstrap-draws 2000 --bootstrap-seed 42 \
  --out-json benchmarks/results/paired_comparison.json \
  --out-md benchmarks/results/paired_comparison.md
```

Grade the output against [`references/calibration_rubric.md`](references/calibration_rubric.md):
- Check **Non-Compensatory All-Aspect Pass** (`PASS` only if every safety/quality aspect passes simultaneously).
- Check **Baseline Retention**: if `baseline_retained == true` ($\Delta \le 0$ or any safety regression), halt promotion and report **`NO-GO / BASELINE RETAINED`**.

### Step 4 — Run the Independent Receipt-Grounding & Anti-Rationalization Auditor
Before sharing or committing any Markdown benchmark report, run the deterministic hard-veto auditor against the authoritative JSON receipts:

```bash
# Audit an Architectural Ladder summary Markdown report
uv run python scripts/audit_receipts.py receipts \
  --report benchmarks/results/eval_abstention.md \
  --receipts benchmarks/results/eval_abstention_BASE.json benchmarks/results/eval_abstention_CAND.json

# Audit a paired bootstrap Markdown report (includes Anti-Rationalization check)
uv run python scripts/audit_receipts.py receipts \
  --report benchmarks/results/paired_comparison.md \
  --receipts benchmarks/results/eval_abstention_BASE.json benchmarks/results/eval_abstention_CAND.json \
  --paired-json benchmarks/results/paired_comparison.json
```

A non-zero exit code (`VERDICT: VETO`) blocks the report until every cited count, percentage, Macro-F1, ECE, latency, All-Aspect Pass verdict, and Baseline Retention statement matches the JSON receipts verbatim.

### Step 5 — Forensically Classify Failures & Replay Deterministic Fixes Offline (`--rescore`)
Inspect every failing case's `criterion_audits` and bucket misses lowest-cost first:

| Root Cause Bucket | Diagnostic Signature in Receipt | Right Fix (Lowest-Cost First) |
| :--- | :--- | :--- |
| **A. Deterministic Rule / Schema Mismatch** | `span_check.grounded == True`, faithful quote, but `absent_explicit`, conflict promotion, or `max_age_days` routed incorrectly | Update `RuleSpec` (`absent_means`, `max_age_days`) or span/conflict verifier, then verify offline in `<1s` via `--compare ... --rescore` (or `--pair ... --rescore`). |
| **B. Reasoning Budget Truncation / Runaway** | `unparseable_count > 0`, `parse_error != null`, `finish_reason == "length"`, or `>120s` latency | Never leave `<|channel>thought` unbounded on structured extraction (`medgemma-1em`/`wbd`): on **`llama-server`**, launch with `--reasoning off --reasoning-budget 0` and pass `--json-schema --no-thinking` (`22.7s`, `6/6`, `3.1×` fewer tokens on 26B; prevents older E4B GGUFs from ignoring `enable_thinking=false`); on **E4B `litert-lm 0.21`**, use `--thinking-budget 512` (`35.0s`, `6/6`; avoid `-1` unlimited or `0` on conflict-heavy charts). |
| **C. Prompt / Epistemic Ambiguity** | Stale dates or hedged phrases misclassified despite clear chart wording | Clarify `extraction_question` / time window in the JSON rule pack or add 1–2 synthetic few-shot examples. |
| **D. True Model Hallucination / Edge Calibration Gap** | `span_check.grounded == False` or persistent invented facts after Rungs 1–3 | Step up to **26B MoE** first (`llama-server` / `mlx-lm` / `turbo-fieldfare`). To distinguish quantization drift from model capacity, run [`benchmarks/eval_quant_drift.py`](../../benchmarks/eval_quant_drift.py) (`medgemma-wbd` verified `ZERO_DRIFT` for `E4B Q4_K_M` → `BF16` and `26B Q4_K_M` → `Q6_K` under v1.2, while proving E4B's out-of-corpus refusal miss `0/1` persists in lossless `BF16`). Only if hard-constrained to E4B and **SFT Eligibility passes**, climb to Rung 4 Local MLX LoRA. |

### Step 6 — Run the SFT Eligibility Gate Before Climbing to LoRA
Never launch local LoRA fine-tuning without passing the deterministic SFT Eligibility Gate:

```bash
uv run python scripts/audit_receipts.py sft-gate --dataset benchmarks/cases/lora_train_disjoint_v1.json
```

Key empirical thresholds (`arXiv:2612.25603v2` + M5 LoRA spike):
- **`N_train < 200` on text tasks → `NO_GO_PREFER_PROMPTING`:** Exhaust Rungs 1–3 (`json_schema`, prompting, deterministic span/conflict/staleness gates) or expand to $\ge 200$ diverse policy examples. Our 28-example M5 LoRA spike confirmed `0%` net lift over base `nothink` (`BASELINE RETAINED`).
- **Multi-step math / clinical calculations → `HARD_VETO`:** Never SFT for risk scores or unit math — delegate to deterministic tools (`workflows/clinical_calc.py`).
- **Severe class / background skew ($\ge 80\%$ majority or ~90% background tokens) under unweighted SFT:** Unweighted SFT on 4B models degrades minority-class / Entity Macro-F1; require span- or class-weighted loss alongside constrained decoding (`json_schema` / GBNF).
- **MPQ-1 leakage → `HARD_VETO`:** Zero domain/patient/pack/text overlap across splits is non-negotiable.

### Step 7 — Deliver an Auditor-Verified Adaptation Ladder Verdict Memo
Every calibration memo must include:
- Current rung on the **Adaptation Ladder** (`docs/clinical_patterns.md` §5)
- Audited summary & 2,000-draw paired bootstrap 95% CIs (`scripts/audit_receipts.py receipts` = `PASS`)
- Explicit **Non-Compensatory All-Aspect Pass** status and **Small-Sample Variance Disclaimer** (when triggered)
- Honest **Baseline Retention / Fine-Tuning Go/No-Go** verdict (`NO-GO / BASELINE RETAINED` whenever $\Delta \le 0$)
- Zero-PHI & local-path hygiene check (`grep -rn "/Users/\|hf_" benchmarks/results/`).
