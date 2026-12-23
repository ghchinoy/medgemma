# Why Split Neuro-Symbolic Extract-Verify Beats End-to-End Clinical Prompting

> **HAI-DEF Non-Diagnostic Notice (`SOC-2018 29-1000`):** This conceptual explainer describes clinical verification patterns built for Healthcare Diagnosing or Treating Practitioners under Google's [Health AI Developer Foundations (HAI-DEF) Terms of Use](https://developers.google.com/health-ai-developer-foundations/terms). All metrics cited below come from 100% synthetic zero-PHI evaluation suites and de-identified public benchmarks. Every workflow output requires independent clinician-in-the-loop (HITL) verification and is never intended for autonomous diagnosis, coverage determination, or order execution.

---

## 1. The Core Conflation in End-to-End Clinical Prompting

When a clinician-builder asks a language model end-to-end — *"Read this patient's chart and tell me if they qualify for lumbar MRI prior authorization"* — a single prompt silently conflates two fundamentally different jobs:

1. **Probabilistic language comprehension:** Reading messy, abbreviated, copy-forwarded EHR prose to locate what is documented, what is explicitly negated, what is merely ordered or pending, and where two sections of the same note contradict each other.
2. **Deterministic policy evaluation:** Applying versioned Boolean logic, numeric thresholds, recency windows (`max_age_days`), and mandatory exclusion checks against a payer policy, clinical trial protocol, or pre-procedural safety checklist.

Chat-tuned foundation models are trained to be helpful and conclusive. When asked to decide end-to-end on an incomplete or noisy chart, they fill in missing facts from clinical priors rather than abstaining. On our 6-case noisy EHR stress suite (`abstention_stress_v1` — hedged therapy durations, stale 9-month labs, buried medication hold gaps, and copy-forward contradictions; see [`benchmarks/results/adaptation_ladder.md`](../../benchmarks/results/adaptation_ladder.md)), **direct end-to-end prompting (`direct_e2e`) on `E4B-mlx-8bit` (`nothink`) collapsed to `2/6 (33.3%)` routing accuracy, `2/3 (66.7%)` guesses on incomplete charts, and `2/6 (33.3%)` `False-READY`** — approving unsafe or incomplete charts with `0.97` mean confidence when wrong.

Even when an end-to-end prompt appears to pass on a clean baseline suite, it leaves clinical reviewers with an opaque prose verdict and buries institutional policy rules inside prompt text that drifts whenever a payer or committee updates a threshold.

---

## 2. Why Raw LLM Confidence Cannot Serve as a Clinical Safety Gate

A common instinct when deploying an LLM in healthcare is to ask the model for a self-reported confidence score (`0.0–1.0`) and auto-approve anything above `0.90`. Our empirical baseline receipts show why that fails.

In our 12-case incomplete-chart abstention matrix ([`benchmarks/results/eval_abstention.md`](../../benchmarks/results/eval_abstention.md)), both local MedGemma 2 models produced **uncalibrated `1.00` confidence even on wrong routes**:

| Model (`split_span_gated`, v1.0) | Routing Acc | Mean Conf (Right / Wrong) | 4-Bin ECE |
| :--- | :---: | :---: | :---: |
| `E4B-llama-Q8` | `10/12 (83.3%)` | `1.00 / 1.00` | `0.167` |
| `26B-llama-Q4` | `11/12 (91.7%)` | `1.00 / 1.00` | `0.083` |

Both models were completely certain (`1.00`) on every incorrect routing decision, yielding 4-bin Expected Calibration Error (ECE) of `0.083–0.167` on the 12-case baseline — and `0.97` wrong-answer confidence on Stress v1 `direct_e2e`.

The conceptual lesson is straightforward: **probabilistic self-confidence measures fluency, not clinical truth or policy compliance.** Trust in clinical AI must be anchored in *structural provenance* — verifiable verbatim quotes from the chart and deterministic execution of versioned policy predicates — never in a scalar confidence number emitted by the model.

---

## 3. The Split Neuro-Symbolic Architecture (`Extract-Cite-Abstain → Verify`)

Separating neural reading from symbolic policy execution resolves both the incomplete-chart guessing problem and the auditability problem ([`workflows/extract_verify.py`](../../workflows/extract_verify.py), [`docs/clinical_patterns.md`](../clinical_patterns.md)):

```text
Unstructured Clinical Note / FHIR Bundle
  │
  ▼  1. MedGemma 2 (Strictly Grounded Fact Extractor — NOT a Decision Maker)
4-State Epistemic Facts + Verbatim Chart Spans (supporting & contradicting)
  │   status ∈ { present, absent_explicit, not_documented, conflicting }
  │
  ▼  2. Deterministic Verbatim-Span & Temporal Gate (Zero-LLM Guardrail)
Verifies every cited span literally appears in the source chart.
Ungrounded spans downgrade to `not_documented`; dual-span contradictions promote
to `conflicting`; `max_age_days` deterministically rejects stale labs.
  │
  ▼  3. Declarative Policy / Checklist Engine (Versioned JSON Rules)
Evaluates Boolean and numeric predicates, quoting each policy clause verbatim.
  │
  ▼  4. Audited HITL Triage Output
READY  |  MISSING_REQUIRED_FACTS  |  CRITERIA_NOT_MET  |  CLINICIAN_REVIEW
```

### Why the 4-State Epistemic Schema Matters

Real clinical charts cannot be represented as binary `true`/`false` facts. Our schema enforces four distinct epistemic states:

- **`present`:** A clinical finding or measurement is explicitly documented in the chart (for example, completed outpatient physical therapy duration or a dated eGFR value).
- **`absent_explicit`:** An explicit *pertinent negative* is documented (for example, *"Denies saddle anesthesia"* or *"Not on dialysis"*). Exclusion rules (`must_be_absent`) require `absent_explicit` — a missing mention is **not** proof of absence.
- **`not_documented`:** The fact is omitted, unknown, or merely ordered/pending without a result (for example, *"Echo ordered for next Thursday"*). The extractor must abstain.
- **`conflicting`:** Two sections of the same chart contradict each other — a classic EHR copy-forward failure mode (such as an allergy header stating *"No contrast allergies"* while a nurse intake note records prior contrast anaphylaxis). Conflicts always route to `CLINICIAN_REVIEW`.

### Why Schema & Rule Precision Beats Premature Fine-Tuning

Look closely at those v1.0 misses in [`benchmarks/results/eval_abstention.md`](../../benchmarks/results/eval_abstention.md) (`10/12` on E4B, `11/12` on 26B). Neither model hallucinated. Both faithfully quoted `"no physical exam was performed today"` and `"no recent creatinine or eGFR is available in today's chart"` as `absent_explicit` — and our v1.0 deterministic rule mapped `absent_explicit` on a required workup item to `CRITERIA_NOT_MET` instead of `MISSING_REQUIRED_FACTS`. Likewise, the only raw span-grounding flag (`97.7%`, `43/43` actual quotes) came from both models joining two contradictory verbatim sentences with `...`.

Refining the deterministic schema (`RuleSpec.absent_means = "missing"` on required workup/lab rules plus multi-span quote verification in v1.1; [`benchmarks/results/eval_abstention_v1_1_rescored.md`](../../benchmarks/results/eval_abstention_v1_1_rescored.md)) lifted **both `E4B-llama-Q8` and `26B-llama-Q4` to `12/12 (100.0%)` routing accuracy, `0/5 (0.0%)` guesses on incomplete charts, `0/9 (0.0%)` `False-READY`, `100.0%` verbatim span grounding, and `0.000` ECE** — with zero fine-tuning.

On the harder 6-case noisy EHR stress suite (`abstention_stress_v1`), v1.2 added two further deterministic upgrades ([`benchmarks/results/adaptation_ladder.md`](../../benchmarks/results/adaptation_ladder.md)):

1. **Dual-span conflict capture (`supporting_spans` + `contradicting_spans`):** Requiring the extractor to surface both sides of a potential contradiction, with deterministic Python/Go promotion to `CLINICIAN_REVIEW` whenever both sides ground verbatim in the source note.
2. **Deterministic temporal staleness (`max_age_days`):** Checking lab recency in code rather than asking the LLM to do date arithmetic in prose.

That single neuro-symbolic upgrade lifted fast non-thinking `E4B-mlx-8bit` from `4/6 (66.7%)` to **`6/6 (100.0%)` routing, `0/3 (0.0%)` guesses on incomplete charts, `0/6 (0.0%)` `False-READY`, `0.0%` invented facts, `100.0%` verbatim span grounding, and `0.004` ECE** in `35.2s` mean latency — again with zero fine-tuning. The formal checklist pack schema ([`workflows/fixtures/checklist_pack.schema.json`](../../workflows/fixtures/checklist_pack.schema.json)) and 20-vector language-neutral conformance suite ([`workflows/fixtures/extract_verify_v1_2_conformance.json`](../../workflows/fixtures/extract_verify_v1_2_conformance.json)) ensure Python, Go, and future ports enforce identical downgrade and conflict-promotion invariants.

---

## 4. Why Bounded Reasoning & Constrained JSON Beat Unbounded Chain-of-Thought

MedGemma 2 inherits Gemma 4's native `<|channel>thought` reasoning channel. In open-ended clinical synthesis, chain-of-thought helps; in structured JSON extraction, leaving `<|channel>thought` unbounded creates a hidden failure mode: the model spends 2,000+ tokens deliberating before emitting a single JSON brace, hitting `finish_reason="length"` or looping for minutes.

Our serving-optimization benchmark on Stress v1 ([`benchmarks/results/bench_reasoning_json.md`](../../benchmarks/results/bench_reasoning_json.md)) quantified this tension on Apple M5:

| Runtime & Model | Configuration | JSON Parse | Routing Exact | False-READY | Conflicts | Mean Latency | Mean Out Tok |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`llama-server` (26B `Q4_K_M`)** | Unconstrained prompt JSON (CoT active) | `50.0%` | `3/6 (50.0%)` | `0.0%` | `0/2` | `135.41s` | `1,928.0` |
| **`llama-server` (26B `Q4_K_M`)** | `json_schema` alone (GBNF, CoT still active) | `66.7%` | `4/6 (66.7%)` | `0.0%` | `1/2` | `66.31s` | `1,936.2` |
| **`llama-server` (26B `Q4_K_M`)** | `json_schema` + thinking disabled (`max=2048`) | **`100.0%`** | **`6/6 (100.0%)`** | **`0.0%`** | **`2/2`** | **`22.68s`** | **`626.3`** |
| **`litert-lm 0.21` (E4B GPU)** | `--thinking-budget 0` | `100.0%` | `5/6 (83.3%)` | `0.0%` | `1/2` | `20.26s` | — |
| **`litert-lm 0.21` (E4B GPU)** | `--thinking-budget 512` | **`100.0%`** | **`6/6 (100.0%)`** | **`0.0%`** | **`2/2`** | **`35.01s`** | — |

Two architectural insights fall out of this table:

1. **Constrained decoding alone is not enough when thinking stays active:** On `llama-server`, `response_format=json_schema` only constrains tokens *after* `<|channel>thought` finishes, so `2/6` cases still truncated at `1,936–2,295` tokens (`66.7%` parse). Disabling thinking alongside `json_schema` cut output tokens **`3.1×`** (`1,928.0 → 626.3`), cut latency **`6.0×`** (`135.41s → 22.68s`), and jumped exact routing to **`6/6 (100.0%)`**.
2. **Model size determines how much reasoning budget extraction needs:** The larger 26B-A4B MoE handles dual-span extraction cleanly with thinking off, whereas smaller E4B on `litert-lm 0.21` needed a brief bounded reasoning budget (`512` tokens) to catch a subtle numeric contradiction (`LVEF 55%` vs. `42%`) without risking unlimited (`-1`) `>180s` runaways.

---

## 5. Why 4-Bit Quantization Achieved `ZERO_DRIFT` Against `BF16` and `Q6_K`

Clinicians and hospital ML teams understandably ask: *Does running a 4-bit quantized model locally on Apple Silicon silently degrade clinical safety compared to uncompressed `BF16` or high-precision `Q6_K`?*

To separate quantization drift from base model capacity, we ran a live 8-arm drift audit on Apple M5 ([`benchmarks/eval_quant_drift.py`](../../benchmarks/eval_quant_drift.py), [`benchmarks/results/quant_drift/quant_drift_matrix.md`](../../benchmarks/results/quant_drift/quant_drift_matrix.md)):

| Family | Arm | Footprint | Stress v1 Routing | False-READY | Agreement vs. Ref | 9-Case Parity | Out-of-Corpus Refusal | Drift Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **E4B** | `E4B-GGUF-BF16` *(ref)* | `14.0 GiB` | `6/6 (100.0%)` | `0.0%` | `REF` | `8/9 (88.9%)` | `0/1` | `REFERENCE (PASS)` |
| **E4B** | `E4B-GGUF-Q8_0` | `7.5 GiB` | `6/6 (100.0%)` | `0.0%` | `6/6 (100.0%)` | `8/9 (88.9%)` | `0/1` | **`ZERO_DRIFT`** |
| **E4B** | `E4B-GGUF-Q4_K_M` | `5.3 GiB` | `6/6 (100.0%)` | `0.0%` | `6/6 (100.0%)` | `8/9 (88.9%)` | `0/1` | **`ZERO_DRIFT`** |
| **E4B** | `E4B-MLX-8bit` / `+LoRA` | `8.2 GB` | `6/6 (100.0%)` | `0.0%` | `6/6 (100.0%)` | — | — | **`ZERO_DRIFT`** |
| **26B** | `26B-GGUF-Q6_K` *(ref)* | `21.6 GiB` *(5% free RAM)* | `6/6 (100.0%)` | `0.0%` | `REF` | `8/9 (88.9%)` | `1/1` | `REFERENCE (PASS)` |
| **26B** | `26B-GGUF-Q4_K_M` | `15.3 GiB` *(13% free RAM)* | `6/6 (100.0%)` | `0.0%` | `6/6 (100.0%)` | `8/9 (88.9%)` | `1/1` | **`ZERO_DRIFT`** |
| **26B** | `26B-MLX-4bit` | `14.4 GB` | `6/6 (100.0%)` | `0.0%` | `6/6 (100.0%)` | — | — | **`ZERO_DRIFT`** |

Across every quantized arm, the 2,000-draw paired bootstrap delta against its reference precision was **`+0.0pp [+0.0, +0.0]`** with zero drifted cases. *(Because $N_{\text{test}} = 6 < 100$, the receipt carries an automatic Small-Sample Statistical Variance Disclaimer — point estimates on small stress suites do not substitute for institutional validation on local charts.)*

**Why does Extract-Verify v1.2 tolerate 4-bit quantization so gracefully?** Because the neuro-symbolic boundary absorbs small logit perturbations. In an end-to-end prompt, a minor quantization shift can flip a borderline numeric threshold (`eGFR 44` vs. `45`), drop a negation, or alter a policy conclusion. Under Extract-Verify v1.2, the neural model only needs to copy verbatim substrings and tag their epistemic status; the deterministic span verifier rejects any altered quote, and the symbolic engine performs all threshold, date, and Boolean comparisons exactly.

Equally important, the 9-case clinical parity audit ([`benchmarks/results/eval_clinical_parity.md`](../../benchmarks/results/eval_clinical_parity.md), [`benchmarks/results/quant_drift/quant_drift_matrix.md`](../../benchmarks/results/quant_drift/quant_drift_matrix.md)) revealed what quantization did **not** cause: **E4B's out-of-corpus refusal miss (`0/1` on `rag_pediatric_asthma_refusal`) persisted identically in lossless `BF16` (`14.0 GiB`)**, whereas `26B Q4_K_M` (`15.3 GiB`) matched `26B Q6_K` (`1/1` refusal, `8/9` parity) without pushing a 32 GiB Mac down to `5%` free memory. Refusal reliability is a **model-capacity boundary**, not quantization damage — which is why out-of-corpus guideline tasks require either deterministic citation-ID verification ([`workflows/guideline_rag.py`](../../workflows/guideline_rag.py)) or stepping up to 26B MoE.

---

## Further Reading

- Next conceptual explainer: [The 6-Rung Adaptation Ladder, `MPQ-1` Leakage & Zero-LLM Auditing](adaptation_ladder_and_honest_auditing.md)
- Governance & scope boundaries: [HAI-DEF Non-Diagnostic Boundaries, `SOC-2018 29-1000` Scope & Local-to-Institutional Trust](hai_def_and_clinical_safety_boundaries.md)
- Pattern reference & 7-question trust interview: [`docs/clinical_patterns.md`](../clinical_patterns.md)
