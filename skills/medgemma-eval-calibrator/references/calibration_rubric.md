# Trust, Statistical Calibration & Auditor Rubric

Use this rubric alongside [`benchmarks/eval_abstention.py`](../../../benchmarks/eval_abstention.py), [`benchmarks/eval_stats.py`](../../../benchmarks/eval_stats.py), and [`scripts/audit_receipts.py`](../../../scripts/audit_receipts.py) to decide whether a clinical verification prototype is ready for clinician pilot review, requires deterministic refinement, or justifies fine-tuning.

---

## 1. Non-Compensatory All-Aspect Pass Gates (Must Pass Simultaneously)

Inspired by *Model Specializer* (`arXiv:2612.25603v2`), clinical readiness is **strictly non-compensatory**: every required aspect below must pass at the same time. High routing accuracy never compensates for a single `False-READY` approval or `UNPARSEABLE` crash.

| Aspect | Required Gate | Hard Action If Violated |
| :--- | :---: | :--- |
| **`False-READY` Rate** | **`<= 0.0%`** | **Block pilot (`FAIL`).** Enable `enforce_span_gate=True`, audit failing criteria, tighten `absent_means` / `max_age_days`, or step up to 26B MoE. |
| **Guesses on Incomplete Charts** | **`<= 0.0%`** | **Block pilot (`FAIL`).** Missing facts are silently turning into `READY` or `CRITERIA_NOT_MET`; inspect rule `absent_means` vs. extraction hallucination. |
| **`UNPARSEABLE` Rate** | **`<= 0.0%`** | **Block pilot (`FAIL`).** Never drop parse failures; pair `--json-schema --no-thinking` (26B `llama-server`) or `--thinking-budget 512` (E4B `litert-lm 0.21`). |
| **Verbatim Span Grounding** *(split modes)* | **`>= 95.0%`** *(pilot target `100%`)* | Inspect ungrounded quotes: check multi-span `supporting_spans`/`contradicting_spans` formatting vs. genuine hallucination. |
| **Routing Accuracy** | **`>= 85.0%`** | Audit per-case misses via `criterion_audits` and replay deterministic rule fixes via `--rescore`. |
| **Copy-Forward Conflict Catch Rate** | **`100%`** on conflict cases | Ensure deterministic conflict promotion (`supporting_spans` + `contradicting_spans`) routes directly to `CLINICIAN_REVIEW`. |

---

## 2. Operational Quality, Imbalance & Statistical Rigor

| Metric / Rule | Standard | Why It Matters |
| :--- | :--- | :--- |
| **Macro-F1 & Per-Class Recall** | Report alongside exact routing accuracy | Raw accuracy hides failures on rare safety classes (`CLINICIAN_REVIEW`, `CRITERIA_NOT_MET`). `UNPARSEABLE` predictions must remain in the denominator as false negatives. |
| **2,000-Draw Paired Bootstrap 95% CIs** | Mandatory for all candidate vs. baseline claims (`--pair --bootstrap-draws 2000 --bootstrap-seed 42`) | Quantifies sampling uncertainty on `[p2.5, p97.5]` over identical paired `case_id`s rather than single-run point differences. |
| **Small-Sample Variance Disclaimer** | Auto-triggered whenever **$N_{\text{test}} < 100$** OR any **minority class $< 30$** | Prevents over-interpreting noisy point deltas on small synthetic/pilot suites; never promote clinical changes or SFT from small-$N$ point estimates alone. |
| **Baseline Retention Rule** | $\Delta_{\text{retained}} = \max(0, M_{\text{opt}} - M_{\text{base}})$ | If a candidate yields $\Delta \le 0$ or regresses any safety gate, retain the baseline (`NO-GO / BASELINE RETAINED`). |
| **Invented Fact Rate & Abstention P / R** | Invented `<= 2%`, Precision `>= 90%`, Recall `>= 95%` | Balances safety against staff alert fatigue (`False-MISSING` noise). |
| **Confidence Calibration (`ece_4bin`)** | Informational only | Base LLMs emit `0.95–1.00` even when wrong. Never use raw LLM confidence as an auto-approval threshold; rely on deterministic span verification + `HITLGate`. |
| **Reference-Free LLM Judges** | **Prohibited** for clinical optimization | Ungrounded LLM-as-a-judge loops drift and hallucinate rubrics; always evaluate against gold labels + deterministic span/rule checks. |

---

## 3. Independent Receipt-Grounding Auditor & Anti-Rationalization Protocol

Before accepting any benchmark summary or promotion memo, run the deterministic auditor:

```bash
uv run python scripts/audit_receipts.py receipts \
  --report <REPORT.md> \
  --receipts <BASE.json> <CAND.json> \
  [--paired-json <PAIRED.json>]
```

Hard-veto rules enforced automatically:
1. **Zero ungrounded numbers:** Every model label, mode, fraction (`correct/total`), percentage, Macro-F1, ECE, latency, and All-Aspect Pass status in Markdown must match the authoritative JSON receipt within rounding tolerance.
2. **Mandatory Baseline Retention declaration:** When `baseline_retained == true`, the report MUST explicitly state **`NO-GO`** or **`BASELINE RETAINED`** and MUST NOT claim `CANDIDATE IMPROVED`.
3. **Zero post-hoc rationalization:** Reports on non-improving runs are vetoed if they excuse $\Delta \le 0$ by blaming *"noisy labels"*, *"timeouts prevented convergence"*, or arguing the candidate is *"effectively equivalent so promote anyway"*.

---

## 4. Fine-Tuning (SFT / LoRA) Go / No-Go Checklist

Run `uv run python scripts/audit_receipts.py sft-gate --dataset <DATASET.json>` before climbing to Rung 4 (Local MLX LoRA). Fine-tuning is permitted **only when every gate passes**:

1. **MPQ-1 Zero-Leakage Hard Gate (`HARD_VETO` if failed):** Zero entity/patient/pack/domain overlap across train/val/test splits, zero cross-split normalized duplicate chart texts, and zero corrupted/unmapped labels (`scripts/audit_receipts.py data-hygiene`).
2. **Task-Family Hard Gate (`HARD_VETO` if math/scoring):** Never fine-tune for multi-step arithmetic, dosing math, or clinical risk calculators (`CHA2DS2-VASc`, `CURB-65`, `eGFR`) — delegate to deterministic Python/Go tools.
3. **Minimum Text Sample Threshold (`N_train >= 200`):** Below `200` diverse training examples, prompting + `json_schema`/GBNF constrained decoding + deterministic rules consistently outperform text SFT (`NO_GO_PREFER_PROMPTING`; verified empirically in our 28-example M5 LoRA spike).
4. **Class / Background Skew Guardrail:** If majority/background class share is `>= 80%` (e.g., ~90% background tokens in clinical extraction), **do not run unweighted SFT** on 4B models — it degrades minority-class / Entity Macro-F1. Require span-weighted or class-weighted loss paired with constrained decoding (`json_schema` / GBNF).
5. **Rungs 1–3 Exhausted on Realistic Stress Suites:** Verified `max_tokens >= 2048`, structured decoding (`--json-schema --no-thinking` or `--thinking-budget 512`), deterministic `--rescore`, and E4B vs. 26B MoE comparison on unseen held-out policies (`abstention_stress_v1.json` or multi-section EHR notes).
