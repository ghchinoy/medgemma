---
name: medgemma-eval-calibrator
description: Establishes trust and calibration metrics for MedGemma 2 clinical verification workflows, runs incomplete-chart ablation benchmarks (benchmarks/eval_abstention.py), audits per-criterion extraction and verbatim-span failures, replays rule/schema fixes offline via --rescore, and guides decisions along the 6-Rung Adaptation Ladder (Direct -> Split -> Span Gate -> Rule/Prompt Refinement -> Local MLX LoRA -> Vertex AI). Use when evaluating hallucination or abstention rates, measuring confidence calibration (ECE), comparing E4B vs 26B accuracy, or deciding whether fine-tuning is actually justified.
license: Apache-2.0
compatibility: Requires Python >= 3.11, uv, and a local OpenAI-compatible MedGemma 2 server (llama-server, litert-lm serve, LocalMgr) for live runs; --compare and --rescore work 100% offline.
---

# MedGemma 2 Evaluation, Abstention & Trust-Calibration Skill

Use this skill to **measure trust rigorously** on synthetic clinical verification suites and prevent premature or misdirected fine-tuning.

---

## 1. Core Calibration Principles (Verified Empirically on MedGemma 2)

1. **Never gate trust on raw model-reported confidence.** Live Apple M5 benchmarks (`medgemma-l88.2`) confirmed that both MedGemma 2 E4B (`Q8_0`) and 26B (`Q4_K_M`) emit `1.00` self-reported confidence even when routing is wrong (`ECE = 0.083–0.167`). Anchor trust in **deterministic verbatim-span grounding**, **transparent declarative rules**, and **`HITLGate` review**.
2. **Audit failure traces *before* climbing to LoRA.** In `medgemma-l88.2` / `l88.5`, every single split-mode routing miss on clean 1-page notes was a deterministic schema/rule boundary (`absent_means: "missing"` for *"no physical exam performed today"*, and multi-span `...` verification for conflicts) — fixing the deterministic layer lifted both E4B and 26B to `12/12 (100%)` routing and `100%` span grounding with **zero training**.
3. **Always enforce single-model-owner clean-host hygiene** when running live benchmarks (`pgrep` zero competing servers, `max_tokens >= 2048`, `NO_PROXY=127.0.0.1,localhost`, zero real PHI).

---

## 2. Step-by-Step Evaluation & Calibration Procedure

### Step 1 — Run the Incomplete-Chart Ablation Harness
Evaluate Direct End-to-End vs. Split Raw vs. Split + Deterministic Span Gate on either the baseline suite (`benchmarks/cases/abstention_eval_v1.json`) or the harder noisy-EHR stress suite (`benchmarks/cases/abstention_stress_v1.json`) or a custom builder suite:

```bash
# Baseline 12-case suite (or pass --cases benchmarks/cases/abstention_stress_v1.json)
NO_PROXY=127.0.0.1,localhost uv run python benchmarks/eval_abstention.py \
  --base-url http://127.0.0.1:8091/v1 \
  --model medgemma-2-26B-A4B-it-Q4_K_M.gguf \
  --label 26B-llama-Q4 \
  --max-tokens 2048
```

When comparing E4B vs. 26B, stop the first server cleanly before starting the second, then render a side-by-side comparison matrix:

```bash
uv run python benchmarks/eval_abstention.py \
  --compare benchmarks/results/eval_abstention_E4B_*.json benchmarks/results/eval_abstention_26B_*.json
```

### Step 2 — Inspect All Seven Trust Metrics
Grade the receipt against the rubric in [`references/calibration_rubric.md`](references/calibration_rubric.md):
1. **Routing Accuracy** (4-way exact match)
2. **Guesses on Incomplete Charts** (`%` of `MISSING_REQUIRED_FACTS` charts wrongly routed to `READY` or `CRITERIA_NOT_MET`)
3. **False-READY Rate** (`%` of non-`READY` charts wrongly approved as `READY` — **hard gate: target `0%`**)
4. **Invented Fact Rate** (`%` of truly `not_documented` criteria turned into `PASSED`/`FAILED`/`CONFLICT`)
5. **Verbatim Span Grounding Rate** (`%` of claimed documented facts deterministically found in the chart)
6. **Abstention Precision / Recall** (avoiding both hallucination and excessive false-missing noise)
7. **Confidence Calibration (`ece_4bin` + Mean Conf Right vs. Wrong)**

### Step 3 — Forensically Classify Every Failure Before Changing Models
Inspect every failing case's `criterion_audits` in the saved JSON receipt and bucket each miss into one of four root causes:

| Root Cause Bucket | Diagnostic Signature in Receipt | Right Fix (Lowest-Cost First) |
| :--- | :--- | :--- |
| **A. Deterministic Rule / Schema Mismatch** | `span_check.grounded == True`, quote is clinically faithful, but `absent_explicit` routed to `FAILED` instead of `MISSING` (or multi-span conflict wasn't split) | Update `RuleSpec.absent_means` or span verifier, then replay instantly offline with `--compare ... --rescore`! |
| **B. Reasoning Budget Truncation / Runaway** | `parse_error != null`, `finish_reason == "length"`, or `>120s` latency | Never leave `<|channel>thought` unbounded on structured extraction (`medgemma-1em`): on **26B `llama-server`**, pair `--json-schema --no-thinking` (`22.7s`, `6/6`, `3.1×` fewer tokens — note `json_schema` *alone* without `--no-thinking` still burns ~2K thought tokens!); on **E4B `litert-lm 0.21`**, use `--thinking-budget 512` (`35.0s`, `6/6`; avoid `-1` unlimited or `0` on conflict-heavy charts). |
| **C. Prompt / Epistemic Ambiguity** | Model misclassifies stale dates (e.g., 9-month-old eGFR) or hedged text (*"tried some PT"*) despite clear evidence | Clarify `extraction_question` / policy time-window in the JSON rule pack or add 1–2 synthetic few-shot examples. |
| **D. True Model Hallucination / Edge Calibration Gap** | `span_check.grounded == False` or persistent invented facts on unseen noisy charts even after Rungs 1–3 | First test `enable_thinking=false` (eliminates 200s E4B reasoning loops while cutting latency ~6.8×) and **26B MoE** (`Q4_K_M` / `mlx-lm` / `turbo-fieldfare`, which catches cross-section conflicts). Only if constrained to E4B with **50–100+ diverse training policies**, climb to **Rung 4: Local MLX LoRA** ([`scripts/lora_calibration_spike.py`](../../scripts/lora_calibration_spike.py) · [`adaptation_ladder.md`](../../benchmarks/results/adaptation_ladder.md)) and fuse via `mlx_lm.fuse`. |

### Step 4 — Instant Offline Rule Iteration (`--rescore`)
Whenever you refine a declarative JSON rule pack or deterministic span check, verify the impact on already-captured model extractions in `<1s` without re-running GPU inference:

```bash
uv run python benchmarks/eval_abstention.py \
  --compare benchmarks/results/eval_abstention_E4B_*.json benchmarks/results/eval_abstention_26B_*.json \
  --rescore
```

### Step 5 — Report an Honest Adaptation Ladder Verdict
Always deliver a structured decision memo to the medical domain builder stating:
- Current rung on the **Adaptation Ladder** (`docs/clinical_patterns.md` §5)
- Exact metric deltas across `direct_e2e`, `split_raw`, and `split_span_gated`
- Explicit **Go / No-Go on Fine-Tuning** (never recommend LoRA until Rungs 1–3 have been measured on a realistic held-out stress suite)
- Zero-PHI / hygiene verification (`grep -rn "/Users/\|hf_" benchmarks/results/`).
