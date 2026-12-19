# Trust-Calibration Interview Template (Medical Domain Builders)

Use this checklist during discovery with a clinician, coordinator, or clinical informaticist before writing prompts, rules, or training scripts.

## Section A — Scope & Governance
- **Workflow Name & Family:** *(e.g., Prior Auth Readiness, Trial Pre-Screening, Pre-Op Clearance, Referral Intake, Discharge Audit, Quality Abstraction, CDI)*
- **SOC-2018 `29-1000` Occupation(s):** *(e.g., `29-1215` Family Medicine, `29-1216` Internal Medicine, `29-1224` Radiology)*
- **Human Reviewer per Output State:**
  - `READY` → Who performs final sign-off before action?
  - `MISSING_REQUIRED_FACTS` → Who chases the missing documentation/workup?
  - `CRITERIA_NOT_MET` → Who reviews alternatives or clinical escalation?
  - `CLINICIAN_REVIEW` → Who adjudicates conflicting or ambiguous chart records?

## Section B — Failure-Mode Asymmetry & Acceptance Gates
- **Max Tolerated `False-READY` Rate:** *(Default: `0.0%`)*
- **Max Tolerated `Guesses on Incomplete Charts` Rate:** *(Default: `0.0%`)*
- **Minimum `Verbatim Span Grounding` Rate:** *(Default: `100.0%` for non-`not_documented` claims)*
- **Acceptable `False-MISSING` Rate (Staff Review Noise):** *(e.g., `< 10%`)*
- **Latency Budget per Chart:** *(e.g., `< 30s` interactive clinic workstation vs. batch overnight)*

## Section C — Criterion Epistemic Matrix
Complete one row per policy criterion before writing JSON:

| `criterion_id` | Verbatim Policy Quote | Type (`bool/num/str`) | Deterministic Predicate | Is Exclusion (`must_be_absent`)? | If Chart Says "Not Performed / Unavailable" (`absent_means`) | Known EHR Noise / Copy-Forward Trap |
| :--- | :--- | :---: | :--- | :---: | :---: | :--- |
| *example_egfr* | *Clause 1.1: eGFR >= 30 within 30 days* | `number` | `gte 30` | No | `missing` | *Stale eGFR from 9 months ago* |
| *example_allergy* | *Clause 1.2: No prior severe contrast allergy* | `boolean` | `must_be_absent` | Yes | `fail` | *Copy-forward header vs. nurse intake* |

## Section D — Zero-PHI Synthetic Validation Plan
Confirm at least 5 synthetic chart variants will be created with **zero real PHI**:
- [ ] Complete chart (`READY`)
- [ ] Single silently omitted fact (`MISSING_REQUIRED_FACTS`)
- [ ] Explicit threshold failure or exclusion (`CRITERIA_NOT_MET`)
- [ ] Copy-forward contradiction across two sections (`CLINICIAN_REVIEW`)
- [ ] Realistic EHR ambiguity (hedged duration, stale lab date, or ordered/pending test → `MISSING_REQUIRED_FACTS`)
