# How to Turn a Clinical Policy or LCD into a Versioned Extract-Verify JSON Checklist Pack

> **HAI-DEF Non-Diagnostic Notice (`SOC-2018 29-1000`):** This how-to guide produces deterministic clinical readiness and triage checklists backed by verbatim chart spans and clinician-in-the-loop (`HITLGate`) sign-off. It does **not** produce autonomous diagnoses, orders, or coverage denials. Use **100% synthetic zero-PHI** clinical vignettes during authoring and validation.

**Goal:** Convert an institutional protocol, guideline, or payer Local Coverage Determination (LCD) into a schema-validated, versioned JSON checklist pack runnable by [`workflows/extract_verify.py`](../../workflows/extract_verify.py) — with zero custom Python required.

**Prerequisites:**
- Python `>= 3.11` and `uv` installed in this repository.
- Familiarity with running [`workflows/extract_verify.py`](../../workflows/extract_verify.py) (see [`docs/clinical_patterns.md`](../clinical_patterns.md) for architecture background).
- A copy of the policy, guideline, or LCD text you want to encode.

---

## 1. Run the 7-Question Trust-Calibration Interview

Before writing JSON, answer these 7 questions from [`skills/medgemma-clinical-builder/SKILL.md`](../../skills/medgemma-clinical-builder/SKILL.md) to lock down epistemic boundaries and prevent data leakage:

| # | Question | What It Locks Down in Your Pack |
| :- | :--- | :--- |
| 1 | **Workflow family & human role?** | `domain`, `soc_2018_codes`, and who signs off on each `HITLGate` output state. |
| 2 | **Error-cost asymmetry (`False-READY` vs. `False-MISSING`)?** | Default target: Non-Compensatory All-Aspect Pass (`False-READY <= 0%`, `Guesses <= 0%`, `UNPARSEABLE == 0%`). |
| 3 | **Which criteria are exclusions?** | Criteria requiring `operator: "must_be_absent"`, where *omitted* (`not_documented`) is **not** proof of absence. |
| 4 | **Missing workup vs. explicit failure?** | `absent_means: "missing"` vs. `"fail"`, plus numeric recency bounds (`max_age_days`). |
| 5 | **Real-chart noise & `MPQ-1` grouping key?** | Copy-forward contradictions, hedged prose, stale dates, and the entity key (`patient_id`, `pack_id`, `claim_id`, `encounter_id`) used to keep train/val/test splits strictly disjoint. |
| 6 | **Minimum provenance bar?** | Verbatim `supporting_spans` / `contradicting_spans` + exact `policy_quote` + offline HTML audit report (`--html-report`). |
| 7 | **PHI residency, latency & hardware?** | Local workstation serving via `scripts/preflight.py --recommend` vs. institutional HIPAA BAA cloud serving. |

---

## 2. Author the Declarative JSON Pack

Create `workflows/fixtures/checklists/<pack_id>.json`. Start by copying an existing built-in pack such as [`preop_iv_contrast.json`](../../workflows/fixtures/checklists/preop_iv_contrast.json) or [`prior_auth_lumbar_mri.json`](../../workflows/fixtures/checklists/prior_auth_lumbar_mri.json).

### Required Top-Level Fields (`checklist_pack.schema.json`)

Every pack validated against [`workflows/fixtures/checklist_pack.schema.json`](../../workflows/fixtures/checklist_pack.schema.json) (`additionalProperties: false`) requires:

- `pack_id`: `^[a-z0-9][a-z0-9_.-]{2,63}$` (stable machine identifier, e.g., `preop_iv_contrast_v1`)
- `title`: Human-readable header (`minLength: 3`)
- `domain`: Workflow family slug (`minLength: 2`, e.g., `preop_clearance`, `prior_authorization`, `trial_prescreening`, `specialty_referral`)
- `policy_source`: Citation of the institutional protocol, guideline, or LCD (`minLength: 3`)
- `non_diagnostic_notice`: Mandatory HAI-DEF non-diagnostic & clinician-in-the-loop disclaimer (`minLength: 10`)
- `criteria`: Non-empty array of `CriterionSpec` objects

Optional top-level fields: `$schema`, `schema_version` (const `"1.2"`), and `soc_2018_codes` (array matching `^29-[0-9]{4}(\.[0-9]{2})?$`).

### Supported Rule Operators & Safety Predicates

Each criterion requires `criterion_id`, `label`, `policy_quote` (verbatim clause for clinician audit), `extraction_question` (**fact-only** — never ask the model for coverage or eligibility decisions), and `rule`. Optional: `expected_type` (`"boolean"` default, `"number"`, or `"string"`) and `required` (default `true`).

| Rule Field | Allowed Values / Type | Behavior |
| :--- | :--- | :--- |
| `operator` | `must_be_present`, `must_be_absent`, `gte`, `lte`, `gt`, `lt`, `in` | Deterministic check applied only **after** verbatim span grounding passes. |
| `threshold` | `number` | **Required** for `gte`, `lte`, `gt`, `lt`. |
| `allowed_values` | non-empty `string[]` | **Required** for `in` (case-insensitive matching). |
| `unit` | `string \| null` | Optional display unit rendered in audit reasons (e.g., `mL/min/1.73m2`). |
| `absent_means` | `"fail"` (default) \| `"missing"` | Routes explicit pertinent negatives / unavailable status (`absent_explicit`) on `must_be_present` or numeric rules to either `CRITERIA_NOT_MET` (`"fail"`) or `MISSING_REQUIRED_FACTS` (`"missing"`). |
| `max_age_days` | `integer >= 0 \| null` | Deterministic temporal staleness rejection. **`observed_days_ago` takes precedence over ISO `observed_date`** (evaluated against `reference_date`). Stale facts downgrade to `not_documented` → `MISSING`. |

### Minimal Valid Example (Zero-PHI Synthetic)

```json
{
  "$schema": "../checklist_pack.schema.json",
  "schema_version": "1.2",
  "pack_id": "preop_iv_contrast_example_v1",
  "title": "Pre-Procedural IV Contrast Readiness Checklist (Synthetic Example)",
  "domain": "preop_clearance",
  "soc_2018_codes": ["29-1224.00"],
  "policy_source": "Synthetic Institutional Contrast Protocol v1.0 (Zero-PHI)",
  "non_diagnostic_notice": "HAI-DEF non-diagnostic research checklist only; independent clinician verification required before any order.",
  "criteria": [
    {
      "criterion_id": "recent_egfr",
      "label": "Recent eGFR >= 30 mL/min/1.73m2 within 30 days",
      "policy_quote": "Section 1: Documented eGFR >= 30 mL/min/1.73m2 obtained within 30 days is required prior to IV contrast.",
      "extraction_question": "What eGFR value and age in days (or ISO date) are documented in the chart? Do not decide clearance.",
      "expected_type": "number",
      "rule": {
        "operator": "gte",
        "threshold": 30,
        "unit": "mL/min/1.73m2",
        "absent_means": "missing",
        "max_age_days": 30
      },
      "required": true
    },
    {
      "criterion_id": "contrast_allergy_exclusion",
      "label": "Exclusion: No Prior Severe Contrast Reaction",
      "policy_quote": "Section 2: Chart must explicitly document absence of a prior severe contrast reaction.",
      "extraction_question": "Does the chart document a prior severe reaction to iodinated IV contrast?",
      "expected_type": "boolean",
      "rule": {
        "operator": "must_be_absent"
      },
      "required": true
    }
  ]
}
```

> **Tip on `must_be_absent`:** Omitting allergy status (`not_documented`) does **not** pass `must_be_absent`. The chart must contain a verbatim pertinent negative (e.g., *"Denies prior contrast reaction."*) so the extractor emits `status: "absent_explicit"` with a grounded span.

---

## 3. Author the 5-Variant Zero-PHI Synthetic Test Suite

Create a paired evaluation suite under `benchmarks/cases/<suite_id>.json`. Tag every case with an explicit **`MPQ-1` grouping key** (e.g., `patient_id` or `pack_id`) and include at least these **5 canonical variants** per rule pack:

1. **`complete` → `READY`:** All required facts documented with valid, fresh verbatim spans and no exclusions present.
2. **`single_missing` → `MISSING_REQUIRED_FACTS`:** One required fact silently ablated from the chart.
3. **`pertinent_negative_fail` → `CRITERIA_NOT_MET`:** Explicit threshold failure (e.g., `eGFR 24 < 30`) or explicit exclusion present.
4. **`conflicting` → `CLINICIAN_REVIEW`:** Copy-forward contradiction across two chart sections (e.g., header says *"No known contrast allergies"*, intake note says *"Prior severe anaphylaxis to IV contrast"*). Distinct grounded `supporting_spans` + `contradicting_spans` auto-promote to `conflicting`.
5. **`noisy_edge` → `MISSING_REQUIRED_FACTS`:** Hedged/unquantified prose, pending/ordered lab without result, or a lab older than `max_age_days`.

Before finalizing the suite, run a quick **adversarial persona stress test** (Novice, Skeptical Expert, and Out-of-Scope Diagnostic Bait) as described in [`skills/medgemma-clinical-builder/SKILL.md`](../../skills/medgemma-clinical-builder/SKILL.md).

---

## 4. Validate Schema, Built-In Tests & `MPQ-1` Hygiene

Run these checks offline before invoking any model:

```bash
# 1. Verify Extract-Verify engine, statistical helpers, and deterministic auditors
uv run pytest tests/test_extract_verify.py tests/test_eval_stats.py tests/test_audit_receipts.py -v

# 2. Verify JSON Schema validation for your new pack
uv run python -c "
import json, pathlib
import jsonschema
schema = json.loads(pathlib.Path('workflows/fixtures/checklist_pack.schema.json').read_text())
pack = json.loads(pathlib.Path('workflows/fixtures/checklists/<pack_id>.json').read_text())
jsonschema.validate(instance=pack, schema=schema)
print('Schema valid:', pack['pack_id'])
"

# 3. Verify MPQ-1 zero-leakage data hygiene across splits
uv run python scripts/audit_receipts.py data-hygiene
```

If you are splitting a custom suite into train/val/test JSONL files, validate those exact files:

```bash
uv run python scripts/audit_receipts.py data-hygiene \
  --split train=.run/train.jsonl \
  --split val=.run/val.jsonl \
  --split test=.run/test.jsonl \
  --group-key patient_id \
  --text-key chart_text
```

---

## 5. Smoke-Test on One Synthetic Chart & Render an HTML Audit Report

With a local OpenAI-compatible server running (for example `llama-server` on `:8091` with `--jinja --reasoning off --reasoning-budget 0`), smoke-test your pack and generate a `<15s` clinician review report:

```bash
NO_PROXY=127.0.0.1,localhost uv run python workflows/extract_verify.py \
  --checklist workflows/fixtures/checklists/<pack_id>.json \
  --base-url http://127.0.0.1:8091/v1 \
  --model medgemma-2-26B-A4B-it-Q4_K_M.gguf \
  --json-schema --no-thinking \
  --html-report .run/clinician_audit.html
```

Verify that:
- Decision precedence holds (`CLINICIAN_REVIEW` > `CRITERIA_NOT_MET` > `MISSING_REQUIRED_FACTS` > `READY`).
- Ungrounded spans are downgraded to `not_documented` when span gating is enabled (`0%` `False-READY`).
- Identical normalized spans placed in both `supporting_spans` and `contradicting_spans` do **not** falsely trigger `CLINICIAN_REVIEW`.

---

## 6. Cross-Language Conformance Testing (Python / Go / Swift / TS / Rust / Kotlin)

If you implement or consume Extract-Verify v1.2 outside Python, validate your port against the language-neutral fixture [`workflows/fixtures/extract_verify_v1_2_conformance.json`](../../workflows/fixtures/extract_verify_v1_2_conformance.json). It verifies both `span_vectors` (`exact`, `normalized`, `punct_normalized`, `multi_span`, `too_short` `< 4` alnum chars, `empty`, `ungrounded`) and `evaluation_vectors` (including `observed_days_ago` precedence over `observed_date`, dual-span conflict auto-promotion, and `enforce_span_gate` behavior).

- **Python conformance check:**
  ```bash
  uv run pytest tests/test_extract_verify.py -k conformance -v
  ```
- **Go (`specializer/`) check:**
  ```bash
  cd specializer && go test -race ./...
  ```

---

## Related Guides
- [`workflows/extract_verify.py`](../../workflows/extract_verify.py) — Reference Split Neuro-Symbolic engine
- [`docs/clinical_patterns.md`](../clinical_patterns.md) — Pattern catalog across clinical workflow families
- [`docs/governance_checklist.md`](../governance_checklist.md) — HAI-DEF non-diagnostic UI copy & governance checklist
- [`docs/how-to/choose_runtime_and_quantization.md`](choose_runtime_and_quantization.md) — Picking the right local runtime and thinking budget
