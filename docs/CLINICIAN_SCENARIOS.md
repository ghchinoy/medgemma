# Clinician Scenario Viability Triage Guide

> **HAI-DEF Non-Diagnostic Research Intake (`SOC-2018 29-1000`):** Use this guide to propose, stress-test, and publish audited viability scorecards for real-world clinical documentation and readiness workflows on **Google MedGemma 2** (`E4B` / `26B-A4B`) — using **100% synthetic (zero-PHI)** vignettes or Public Domain clinical benchmarks before investing months into custom software or fine-tuning.

---

## 1. How to Submit a Clinical Scenario

Have a repetitive chart-readiness, prior-authorization, pre-procedural clearance, trial-screening, referral-intake, discharge-safety, or registry-abstraction workflow you want to evaluate on local MedGemma 2?

1. Open a [**Clinician Scenario Viability Request**](https://github.com/ghchinoy/medgemma/issues/new?template=clinical-scenario.yml) (powered by [`.github/ISSUE_TEMPLATE/clinical-scenario.yml`](../.github/ISSUE_TEMPLATE/clinical-scenario.yml)).
2. Keep every vignette **100% fictional / synthetic (zero real PHI)** and framed strictly around **Clinician Sign-Off** support (never autonomous diagnosis, clinical orders, or coverage decisions).
3. Include your error-cost asymmetry (`False-READY` vs. `False-MISSING`), required exclusions (`must_be_absent`), lab freshness windows (`max_age_days`), and EHR copy-forward traps.

---

## 2. The 3-Stage Viability Triage Protocol

Every accepted scenario moves through three transparent, auditor-verified stages:

```text
Stage A: Clinician Intake & Zero-PHI Formalization  (skills/medgemma-clinical-builder)
  • 7-Question Trust-Calibration Interview + MPQ-1 grouping key
  • Declarative JSON checklist pack validated by workflows/fixtures/checklist_pack.schema.json
  • 5-variant zero-PHI synthetic suite + 3 Adversarial Personas (Novice, Skeptical, Confused)
          │
          ▼
Stage B: Automated Adaptation Ladder Triage         (specializer/ + skills/medgemma-specializer)
  • Stage 1: MPQ-1 zero-leakage split audit (HARD_VETO on patient/entity overlap)
  • Stage 2: sft-gate (HARD_VETO on clinical math; NO_GO_PREFER_PROMPTING when N_train < 200)
  • Rung 1–3: Split Extract-Verify v1.2 + GBNF json_schema + closed-loop boundary-rule search
              (vertexai/gemini-4-neon + gemini-helium OR 100% local MedGemma 2 26B)
  • Rung 4 (only if N_train >= 200 and Rung 3 plateaus): class_weighted mlx_lm.lora + mlx_lm.fuse
          │
          ▼
Stage C: Honest Audited Viability Memo              (scripts/audit_receipts.py + eval_stats.py)
  • 2,000-draw paired bootstrap 95% CIs, Macro-F1, UNPARSEABLE, False-READY, Grounding
  • Non-Compensatory All-Aspect Pass + Baseline Retention (zero rationalization on delta <= 0)
  • Verdict: VIABLE AT RUNG 2-3  |  VIABLE WITH RUNG 4 LORA  |  NO-GO / ESCALATE
```

### Interpreting the Three Viability Verdicts

| Verdict | What It Means for a Clinician-Builder Team | Recommended Next Action |
| :--- | :--- | :--- |
| **`VIABLE AT RUNG 2–3`** *(No Fine-Tuning Needed)* | Declarative JSON rules + verbatim span verification + GBNF `json_schema` hit **`All-Aspect PASS`** (`0%` False-READY, `0%` UNPARSEABLE, `100%` span grounding) on local `E4B` or `26B`. | Ship the versioned JSON checklist pack inside a local macOS/desktop prototype (zero training debt; instant policy edits). |
| **`VIABLE WITH RUNG 4 LORA`** *(Curated `N >= 200` Justified)* | Rungs 1–3 plateaued despite clean rules, `sft-gate` passed (`N_train >= 200`, `MPQ-1 PASS`), and fused LoRA delivered a statistically significant retained Macro-F1 lift + `All-Aspect PASS`. | Curate a balanced, entity-grouped dataset (`>= 200` diverse examples across all rare safety classes) and deploy fused adapters (`mlx_lm.fuse`). |
| **`NO-GO / ESCALATE`** | Either local E4B hit a model-capacity limit (e.g., out-of-corpus refusal), rare safety classes collapsed, or clinical risk requires institutional VPC/HIPAA BAA & uncompressed `bfloat16`. | Step up to local **26B MoE** (`Q4_K_M`, `15.3 GiB`) or escalate to **Vertex AI Model Garden** (`bfloat16` + institutional BAA) before building UI/workflows. |

---

## 3. Audited Scenario Viability Ledger

| Scenario / Workflow | Dataset / Proxy | Model & Serving Tier | Highest Rung Needed | Audited Outcome & Key Receipt |
| :--- | :--- | :--- | :---: | :--- |
| **Prior Auth · Pre-Op IV Contrast · HFpEF Trial Stress** | Synthetic zero-PHI (`12` baseline + `6` noisy EHR stress, `abstention_stress_v1.json`) | `E4B Q4_K_M` (`5.3 GiB`) & `26B Q4_K_M` (`15.3 GiB`), `llama-server` GBNF `--reasoning off` | **Rung 2–3** *(Zero fine-tuning)* | **`VIABLE AT RUNG 2–3`** — `6/6 (100%)` routing, `0%` False-READY, `2/2` copy-forward conflicts, `ZERO_DRIFT` vs `BF16`/`Q6_K` ([`quant_drift_matrix.md`](../benchmarks/results/quant_drift/quant_drift_matrix.md)) |
| **Out-of-Corpus Guideline Refusal Safety** | Synthetic 9-case clinical parity (`eval_clinical_parity.py`) | `E4B BF16/Q8_0/Q4_K_M` vs. `26B Q4_K_M/Q6_K` | **Model Step-Up (26B)** | **`ESCALATE TO 26B`** — E4B scored `0/1` refusal even in lossless `BF16` (model capacity); `26B Q4_K_M` matched `Q6_K` (`1/1` refusal) ([`quant_drift_matrix.md`](../benchmarks/results/quant_drift/quant_drift_matrix.md)) |
| **Clinical Trial Criterion Prescreening (6-Class)** | Public Domain NIH `ncbi/TrialGPT-Criterion-Annotations` (`MPQ-1` 3-way: `796` train / `48` val / `92` blind test) | `E4B Q8_0` (`llama-server` GBNF) & `MLX E4B 8-bit` (Hybrid `R3 + LoRA-50`) | **Rung 3 (`G1-A`) or Hybrid R3+R4 (`G1-B`)** | **`VIABLE AT RUNG 3` & `VIABLE WITH HYBRID R3+R4`** — Gate 1 **`PASS`**: **Pure Rung 3 (`G1-A`)** cleared full All-Aspect Pass (`59.8%` acc `+10.9pp` sig., `0.5257` Macro-F1 `+0.1487` sig., `18.9%` False-Elig, `0%` UNP); **Hybrid LoRA-50 (`G1-B`)** also cleared full All-Aspect Pass (`62.0%` acc `+17.4pp` sig., `0.5124` Macro-F1, `13.5%` False-Elig, `0.7811` Sent F1, `2×–5.3×` faster at `229s`) ([`gate1`](../benchmarks/results/specializer/gate1_trialgpt_all_aspect.md) · [`spike2`](../benchmarks/results/specializer/spike2_orchestrator_shootout.md) · [`spike4`](../benchmarks/results/specializer/spike4_lift_proof.md)) |
| **Biomedical Literature Evidence Synthesis (3-Class `yes`/`no`/`maybe`)** | MIT `qiaojin/PubMedQA` `pqa_labeled` (`MPQ-1` PMID-grouped: `600` train / `60` val / **`300` blind test**, `maybe=33`, Small-Sample Disclaimer OFF) | `E4B Q8_0` (GBNF, thinking off) & `MLX E4B 8-bit` (`Rung 4 LoRA-80`) | **Escalate to Thinking-On or 26B** *(E4B R1–R4 plateaued)* | **`NO-GO / ESCALATE` on `E4B` (Thinking Off)** — Gate 2 Replication **`PASS`**: Rung 3 (`gemini-4-neon`) honestly retained Baseline (`59.7%` acc / `0.5353` Macro-F1, `0%` UNP, `100%` grounding); Rung 4 `class_weighted` 80-iter LoRA (`201s`, `11.4 GB`) yielded non-significant `+1.0pp [-2.3, +4.0]` acc / `+0.0010 [-0.0356, +0.0393]` Macro-F1 (`maybe` F1 `0.21`), proving E4B capacity floor and recommending thinking-on or 26B step-up ([`gate2`](../benchmarks/results/specializer/gate2_pubmedqa_replication.md)) |

---

## 4. Related Documentation
- **Genkit Go Specializer Architecture & Operator Guide:** [`docs/genkit_go_specializer.md`](genkit_go_specializer.md)
- **7 HAI-DEF Safe Clinical Workflow Families & Trust-Calibration Interview:** [`docs/clinical_patterns.md`](clinical_patterns.md)
- **Hardware Telemetry Submissions:** [`docs/COMMUNITY_BENCHMARKS.md`](COMMUNITY_BENCHMARKS.md)
