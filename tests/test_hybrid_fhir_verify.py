"""Offline unit tests for Hybrid FHIR R4 + unstructured clinical note verification."""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from workflows.extract_verify import ExtractedFact, load_checklist  # noqa: E402
from workflows.hybrid_fhir_verify import (  # noqa: E402
    DEFAULT_CHECKLIST_PATH,
    DEFAULT_FHIR_PATH,
    DEFAULT_SYNTHETIC_NOTE,
    build_narrative_subchecklist,
    extract_structured_fhir_context,
    load_fhir_bundle,
    merge_and_evaluate_hybrid,
)
from workflows.report_html import render_html_report  # noqa: E402


def test_fhir_deterministic_egfr_fresh_vs_stale() -> None:
    bundle = load_fhir_bundle(DEFAULT_FHIR_PATH)
    pack = load_checklist(DEFAULT_CHECKLIST_PATH)

    # 1. Fresh FHIR eGFR (2026-11-28 vs 2026-12-19 -> 21 days <= 30) -> READY
    narrative_ok = [
        ExtractedFact(
            criterion_id="severe_contrast_allergy",
            status="absent_explicit",
            value=False,
            contradicting_spans=["denies prior reaction to IV iodinated contrast"],
            confidence=0.98,
        ),
        ExtractedFact(
            criterion_id="clinical_indication_documented",
            status="present",
            value=True,
            supporting_spans=[
                "Multiphasic CT abdomen/pelvis with IV iodinated contrast to evaluate "
                "progressive right upper quadrant pain"
            ],
            confidence=0.98,
        ),
        ExtractedFact(
            criterion_id="metformin_hold_addressed",
            status="present",
            value=True,
            supporting_spans=[
                "hold metformin on the morning of contrast CT and for 48 hours post-procedure"
            ],
            confidence=0.98,
        ),
    ]
    res_fresh, combined_chart, meta = merge_and_evaluate_hybrid(
        full_checklist=pack,
        bundle=bundle,
        clinical_note=DEFAULT_SYNTHETIC_NOTE,
        narrative_facts=narrative_ok,
        reference_date=date(2026, 12, 19),
    )
    assert res_fresh.decision == "READY"
    assert meta["fhir_resolved_criteria"] == ["recent_egfr_value"]
    assert "Observation/syn-obs-egfr" in meta["fhir_resources_read"]
    assert "MedicationRequest/syn-med-metformin" in meta["fhir_resources_read"]
    egfr_audit = res_fresh.criterion_audits[0]
    assert egfr_audit.extracted_value == 38.0
    assert egfr_audit.observed_days_ago == 21.0
    assert egfr_audit.outcome == "PASSED"

    # Sub-checklist excludes recent_egfr_value so LLM is never asked for it
    sub = build_narrative_subchecklist(pack, set(meta["fhir_resolved_criteria"]))
    assert [c.criterion_id for c in sub.criteria] == [
        "severe_contrast_allergy",
        "clinical_indication_documented",
        "metformin_hold_addressed",
    ]

    # 2. Stale FHIR eGFR (2026-11-28 vs 2027-02-01 -> 65 days > 30) -> MISSING_REQUIRED_FACTS
    res_stale, _, _ = merge_and_evaluate_hybrid(
        full_checklist=pack,
        bundle=bundle,
        clinical_note=DEFAULT_SYNTHETIC_NOTE,
        narrative_facts=narrative_ok,
        reference_date=date(2027, 2, 1),
    )
    assert res_stale.decision == "MISSING_REQUIRED_FACTS"
    assert res_stale.missing_criteria == ["recent_egfr_value"]
    assert res_stale.criterion_audits[0].stale_rejected is True

    # 3. Unified HTML audit report renders both FHIR provenance and note highlights cleanly
    html_out = render_html_report(res_fresh, combined_chart, pack)
    assert "Observation/syn-obs-egfr" in html_out
    assert "READY" in html_out


def test_cross_source_fhir_vs_note_metformin_conflict() -> None:
    bundle = load_fhir_bundle(DEFAULT_FHIR_PATH)
    pack = load_checklist(DEFAULT_CHECKLIST_PATH)

    fhir_facts, _, _, meta = extract_structured_fhir_context(
        bundle, reference_date=date(2026, 12, 19)
    )
    assert "recent_egfr_value" in fhir_facts
    assert meta["active_metformin_resource"] == "MedicationRequest/syn-med-metformin"

    # Copy-forward note falsely says "Patient is not taking metformin", contradicting FHIR!
    conflicting_note = (
        "PRE-IMAGING NOTE (SYNTHETIC)\n"
        "Indication: CT abdomen with IV contrast for abdominal pain.\n"
        "Allergies: Explicitly denies any iodinated contrast allergy.\n"
        "Medication Review (copy-forward): Patient is not taking metformin."
    )
    narrative_facts = [
        ExtractedFact(
            criterion_id="severe_contrast_allergy",
            status="absent_explicit",
            value=False,
            evidence_spans=["Explicitly denies any iodinated contrast allergy."],
            confidence=0.98,
        ),
        ExtractedFact(
            criterion_id="clinical_indication_documented",
            status="present",
            value=True,
            evidence_spans=["Indication: CT abdomen with IV contrast for abdominal pain."],
            confidence=0.98,
        ),
        ExtractedFact(
            criterion_id="metformin_hold_addressed",
            status="present",
            value=True,
            evidence_spans=["Patient is not taking metformin."],
            confidence=0.95,
        ),
    ]
    res, _, hybrid_meta = merge_and_evaluate_hybrid(
        full_checklist=pack,
        bundle=bundle,
        clinical_note=conflicting_note,
        narrative_facts=narrative_facts,
        reference_date=date(2026, 12, 19),
    )
    assert res.decision == "CLINICIAN_REVIEW"
    assert res.conflicting_criteria == ["metformin_hold_addressed"]
    assert hybrid_meta["cross_source_conflicts"] == ["metformin_hold_addressed"]
