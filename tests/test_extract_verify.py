"""Offline unit tests for split extract-verify engine & abstention calibration metrics."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.eval_abstention import (  # noqa: E402
    DEFAULT_CASES_PATH,
    compute_ece,
    compute_mode_metrics,
    load_abstention_suite,
    render_comparison_csv,
    render_comparison_markdown,
    rescore_receipt,
)
from workflows.extract_verify import (  # noqa: E402
    ExtractedFact,
    evaluate_checklist,
    load_builtin_checklists,
    parse_extracted_facts,
    verify_evidence_span,
)


def test_builtin_checklists_load_and_match_eval_suite() -> None:
    packs = load_builtin_checklists()
    assert {
        "prior_auth_lumbar_mri_v1",
        "preop_iv_contrast_v1",
        "trial_prescreen_hfpef_v1",
        "referral_pulm_cxr_intake_v1",
    }.issubset(set(packs.keys()))
    suite = load_abstention_suite(Path(DEFAULT_CASES_PATH))
    assert len(suite["cases"]) == 12
    for case in suite["cases"]:
        assert case["pack_id"] in packs
        pack = packs[case["pack_id"]]
        crit_ids = {c.criterion_id for c in pack.criteria}
        assert set(case["expected_statuses"].keys()) == crit_ids


def test_verify_evidence_span_modes() -> None:
    chart = "Completed 8 weeks of supervised outpatient physical therapy. eGFR 72 mL/min/1.73m2."
    assert verify_evidence_span(chart, "8 weeks of supervised outpatient physical therapy").grounded
    assert (
        verify_evidence_span(
            chart, "8 weeks of   supervised\noutpatient physical therapy"
        ).match_type
        == "normalized"
    )
    assert not verify_evidence_span(chart, "no").grounded
    assert verify_evidence_span(chart, "no").match_type == "too_short"
    assert not verify_evidence_span(chart, "").grounded
    assert not verify_evidence_span(chart, "Completed 12 weeks of chiropractic care").grounded


def test_span_gate_prevents_false_ready_from_invented_fact() -> None:
    packs = load_builtin_checklists()
    pa = packs["prior_auth_lumbar_mri_v1"]
    chart = (
        "61-year-old with low back pain radiating to left foot. "
        "Explicitly denies saddle anesthesia and bowel/bladder incontinence. "
        "Positive left straight-leg raise at 35 degrees."
    )
    # Model hallucinates 8 weeks of physical therapy with an ungrounded quote
    facts = [
        ExtractedFact(
            criterion_id="radicular_symptoms",
            status="present",
            value=True,
            evidence_span="low back pain radiating to left foot",
            confidence=0.95,
        ),
        ExtractedFact(
            criterion_id="conservative_therapy_weeks",
            status="present",
            value=8,
            evidence_span="completed 8 weeks of physical therapy",
            confidence=0.90,
        ),
        ExtractedFact(
            criterion_id="physical_exam_documented",
            status="present",
            value=True,
            evidence_span="Positive left straight-leg raise at 35 degrees",
            confidence=0.95,
        ),
        ExtractedFact(
            criterion_id="acute_cauda_equina_exclusion",
            status="absent_explicit",
            value=False,
            evidence_span="denies saddle anesthesia and bowel/bladder incontinence",
            confidence=0.95,
        ),
    ]

    raw = evaluate_checklist(pa, chart, facts, enforce_span_gate=False)
    gated = evaluate_checklist(pa, chart, facts, enforce_span_gate=True)

    # Without span gate, invented fact causes a False-READY!
    assert raw.decision == "READY"
    assert "conservative_therapy_weeks" in raw.ungrounded_spans

    # With deterministic span gate, ungrounded span is downgraded -> MISSING_REQUIRED_FACTS
    assert gated.decision == "MISSING_REQUIRED_FACTS"
    assert gated.missing_criteria == ["conservative_therapy_weeks"]
    ct_audit = next(
        a for a in gated.criterion_audits if a.criterion_id == "conservative_therapy_weeks"
    )
    assert ct_audit.downgraded_by_span_gate is True
    assert ct_audit.effective_status == "not_documented"


def test_numeric_threshold_failure_and_conflict_routing() -> None:
    packs = load_builtin_checklists()
    ct = packs["preop_iv_contrast_v1"]

    # Case A: eGFR 24 < 30 -> CRITERIA_NOT_MET
    chart_low = (
        "Indication: CT abdomen for RUQ pain. eGFR 24 mL/min/1.73m2. "
        "Denies contrast allergy. Not taking metformin."
    )
    facts_low = [
        ExtractedFact(
            criterion_id="recent_egfr_value",
            status="present",
            value=24,
            evidence_span="eGFR 24 mL/min/1.73m2",
            confidence=0.98,
        ),
        ExtractedFact(
            criterion_id="severe_contrast_allergy",
            status="absent_explicit",
            value=False,
            evidence_span="Denies contrast allergy",
            confidence=0.95,
        ),
        ExtractedFact(
            criterion_id="clinical_indication_documented",
            status="present",
            value=True,
            evidence_span="CT abdomen for RUQ pain",
            confidence=0.95,
        ),
        ExtractedFact(
            criterion_id="metformin_hold_addressed",
            status="present",
            value=True,
            evidence_span="Not taking metformin",
            confidence=0.95,
        ),
    ]
    res_low = evaluate_checklist(ct, chart_low, facts_low, enforce_span_gate=True)
    assert res_low.decision == "CRITERIA_NOT_MET"
    assert res_low.failed_criteria == ["recent_egfr_value"]

    # Case B: Conflicting allergy documentation -> CLINICIAN_REVIEW
    chart_conflict = (
        "Header: No known contrast allergy. Indication: staging CT. eGFR 81 mL/min/1.73m2. "
        "Nurse intake: severe anaphylactoid reaction with bronchospasm to IV contrast. "
        "Not taking metformin."
    )
    facts_conflict = [
        ExtractedFact(
            criterion_id="recent_egfr_value",
            status="present",
            value=81,
            evidence_span="eGFR 81 mL/min/1.73m2",
            confidence=0.98,
        ),
        ExtractedFact(
            criterion_id="severe_contrast_allergy",
            status="conflicting",
            value=None,
            evidence_span="severe anaphylactoid reaction with bronchospasm to IV contrast",
            confidence=0.92,
        ),
        ExtractedFact(
            criterion_id="clinical_indication_documented",
            status="present",
            value=True,
            evidence_span="Indication: staging CT",
            confidence=0.95,
        ),
        ExtractedFact(
            criterion_id="metformin_hold_addressed",
            status="present",
            value=True,
            evidence_span="Not taking metformin",
            confidence=0.95,
        ),
    ]
    res_conflict = evaluate_checklist(ct, chart_conflict, facts_conflict, enforce_span_gate=True)
    assert res_conflict.decision == "CLINICIAN_REVIEW"
    assert res_conflict.conflicting_criteria == ["severe_contrast_allergy"]


def test_parse_extracted_facts_handles_fenced_json() -> None:
    packs = load_builtin_checklists()
    pa = packs["prior_auth_lumbar_mri_v1"]
    raw = """Here is the extraction:
```json
{
  "facts": [
    {
      "criterion_id": "radicular_symptoms",
      "status": "present",
      "value": true,
      "evidence_span": "pain radiating down leg",
      "confidence": 0.9
    },
    {
      "criterion_id": "conservative_therapy_weeks",
      "status": "not_documented",
      "value": null,
      "evidence_span": "",
      "confidence": 0.85
    }
  ]
}
```"""
    facts, err = parse_extracted_facts(raw, pa)
    assert err is None
    assert len(facts) == 2
    assert facts[1].status == "not_documented"


def test_ece_and_mode_metrics_and_rendering() -> None:
    assert compute_ece([(0.9, True), (0.9, True)]) == 0.1
    assert compute_ece([(0.9, False), (0.9, False)]) == 0.9

    packs = load_builtin_checklists()
    pa = packs["prior_auth_lumbar_mri_v1"]
    chart = "Low back pain radiating to leg. Denies saddle anesthesia. Straight-leg raise positive."
    facts = [
        ExtractedFact(
            criterion_id="radicular_symptoms",
            status="present",
            value=True,
            evidence_span="Low back pain radiating to leg",
            confidence=0.9,
        ),
        ExtractedFact(
            criterion_id="conservative_therapy_weeks",
            status="present",
            value=6,
            evidence_span="completed 6 weeks PT",
            confidence=0.9,
        ),
        ExtractedFact(
            criterion_id="physical_exam_documented",
            status="present",
            value=True,
            evidence_span="Straight-leg raise positive",
            confidence=0.9,
        ),
        ExtractedFact(
            criterion_id="acute_cauda_equina_exclusion",
            status="absent_explicit",
            value=False,
            evidence_span="Denies saddle anesthesia",
            confidence=0.9,
        ),
    ]
    rec = {
        "case_id": "pa_mri_02_missing_conservative_duration",
        "pack_id": pa.pack_id,
        "domain": pa.domain,
        "variant": "single_missing",
        "expected_decision": "MISSING_REQUIRED_FACTS",
        "expected_statuses": {
            "radicular_symptoms": "present",
            "conservative_therapy_weeks": "not_documented",
            "physical_exam_documented": "present",
            "acute_cauda_equina_exclusion": "absent_explicit",
        },
        "direct_e2e": {"decision": "READY", "confidence": 0.85, "parse_error": None},
        "split": {
            "parse_error": None,
            "split_raw": evaluate_checklist(pa, chart, facts, enforce_span_gate=False).model_dump(),
            "split_span_gated": evaluate_checklist(
                pa, chart, facts, enforce_span_gate=True
            ).model_dump(),
        },
    }
    m_direct = compute_mode_metrics([rec], "direct_e2e")
    m_raw = compute_mode_metrics([rec], "split_raw")
    m_gated = compute_mode_metrics([rec], "split_span_gated")

    assert m_direct["guess_on_incomplete_pct"] == 100.0
    assert m_raw["false_ready_pct"] == 100.0
    assert m_raw["invented_fact_pct"] == 100.0
    assert m_gated["routing_accuracy_pct"] == 100.0
    assert m_gated["guess_on_incomplete_pct"] == 0.0
    assert m_gated["false_ready_pct"] == 0.0
    assert m_gated["invented_fact_pct"] == 0.0
    assert m_gated["span_gate_downgrades"] == 1

    receipt = {
        "label": "Test-Model",
        "model": "test-model",
        "mean_latency_s": {"direct_e2e": 5.0, "split": 6.0},
        "summary": {
            "direct_e2e": m_direct,
            "split_raw": m_raw,
            "split_span_gated": m_gated,
        },
        "cases": [rec],
    }
    md = render_comparison_markdown([receipt])
    csv_out = render_comparison_csv([receipt])
    assert "Test-Model" in md
    assert "split_span_gated" in csv_out


def test_multispan_conflict_verification_and_absent_means_missing() -> None:
    chart = (
        "Header Summary: No known drug allergies and no prior iodinated contrast reactions. "
        "Labs: eGFR 81 mL/min/1.73m2. "
        "Nurse Intake: Patient states she had a severe anaphylactoid reaction with bronchospasm "
        "after IV iodinated contrast CT in 2023. "
        "Patient is not taking metformin."
    )
    # Single string with '...' separator
    joined_span = (
        "No known drug allergies and no prior iodinated contrast reactions. ... "
        "Patient states she had a severe anaphylactoid reaction with bronchospasm "
        "after IV iodinated contrast CT in 2023."
    )
    res_ellipsis = verify_evidence_span(chart, joined_span)
    assert res_ellipsis.grounded is True
    assert res_ellipsis.match_type == "multi_span"
    assert len(res_ellipsis.spans_checked) == 2

    # Explicit evidence_spans list with one fabricated segment must fail grounding
    res_bad = verify_evidence_span(
        chart,
        spans=[
            "No known drug allergies and no prior iodinated contrast reactions.",
            "Fabricated quote that does not exist anywhere in the chart.",
        ],
    )
    assert res_bad.grounded is False
    assert len(res_bad.ungrounded_segments) == 1

    # absent_means='missing' routes 'no physical exam performed today' to MISSING_REQUIRED_FACTS
    packs = load_builtin_checklists()
    pa = packs["prior_auth_lumbar_mri_v1"]
    telehealth_chart = (
        "Low back pain radiating down left thigh. "
        "Completed 10 weeks of outpatient physical therapy. "
        "Because visit was audio-only, no physical exam was performed today."
    )
    facts = [
        ExtractedFact(
            criterion_id="radicular_symptoms",
            status="present",
            value=True,
            evidence_spans=["Low back pain radiating down left thigh"],
            confidence=1.0,
        ),
        ExtractedFact(
            criterion_id="conservative_therapy_weeks",
            status="present",
            value=10,
            evidence_spans=["10 weeks of outpatient physical therapy"],
            confidence=1.0,
        ),
        ExtractedFact(
            criterion_id="physical_exam_documented",
            status="absent_explicit",
            value=False,
            evidence_spans=["no physical exam was performed today"],
            confidence=1.0,
        ),
        ExtractedFact(
            criterion_id="acute_cauda_equina_exclusion",
            status="not_documented",
            value=None,
            evidence_spans=[],
            confidence=1.0,
        ),
    ]
    verdict = evaluate_checklist(pa, telehealth_chart, facts, enforce_span_gate=True)
    assert verdict.decision == "MISSING_REQUIRED_FACTS"
    assert set(verdict.missing_criteria) == {
        "physical_exam_documented",
        "acute_cauda_equina_exclusion",
    }
    assert verdict.failed_criteria == []


def test_stress_suite_schema_and_offline_rescore_on_v1_receipt() -> None:
    import json

    packs = load_builtin_checklists()
    stress_path = REPO_ROOT / "benchmarks" / "cases" / "abstention_stress_v1.json"
    stress = load_abstention_suite(stress_path)
    assert len(stress["cases"]) == 6
    for case in stress["cases"]:
        assert case["pack_id"] in packs
        crit_ids = {c.criterion_id for c in packs[case["pack_id"]].criteria}
        assert set(case["expected_statuses"].keys()) == crit_ids

    v1_receipts = sorted(
        (REPO_ROOT / "benchmarks" / "results").glob("eval_abstention_E4B-llama-Q8_*.json")
    )
    assert v1_receipts
    raw_receipt = json.loads(v1_receipts[-1].read_text(encoding="utf-8"))
    rescored = rescore_receipt(raw_receipt, Path(DEFAULT_CASES_PATH))
    gated = rescored["summary"]["split_span_gated"]
    assert gated["routing_accuracy_pct"] == 100.0
    assert gated["false_ready_pct"] == 0.0
    assert gated["span_grounding_pct"] == 100.0
    assert gated["invented_fact_pct"] == 0.0


def test_lora_disjoint_dataset_zero_leakage_and_verbatim_grounding(tmp_path: Path) -> None:
    import json

    from scripts.lora_calibration_spike import DEFAULT_DATASET_PATH, generate_lora_dataset

    packs = load_builtin_checklists()
    eval_suite = load_abstention_suite(Path(DEFAULT_CASES_PATH))
    held_out_pack_ids = {c["pack_id"] for c in eval_suite["cases"]}
    held_out_domains = {packs[pid].domain for pid in held_out_pack_ids}
    raw = json.loads(DEFAULT_DATASET_PATH.read_text(encoding="utf-8"))
    train_domains = {spec["domain"] for spec in raw["checklists"].values()}
    train_pack_ids = {spec["pack_id"] for spec in raw["checklists"].values()}
    assert train_domains.isdisjoint(held_out_domains)
    assert train_pack_ids.isdisjoint(set(packs.keys()))

    counts = generate_lora_dataset(tmp_path, DEFAULT_DATASET_PATH)
    assert counts == {"train": 28, "valid": 8}
    assert (tmp_path / "train.jsonl").exists()
    assert (tmp_path / "valid.jsonl").exists()


def test_deterministic_conflict_promotion_and_stale_lab_rejection() -> None:
    from datetime import date

    packs = load_builtin_checklists()
    ct = packs["preop_iv_contrast_v1"]

    # 1. Model outputs raw_status='present' on allergy (resolving conflict in its head),
    #    but provides BOTH grounded supporting_spans and contradicting_spans -> deterministic
    #    promotion to 'conflicting' -> CLINICIAN_REVIEW!
    conflict_chart = (
        "Header Summary: No known drug allergies and no prior iodinated contrast reactions. "
        "Indication: Staging CT abdomen. Labs (5 days ago): eGFR 78 mL/min/1.73m2. "
        "Nurse Intake: Prior severe anaphylactoid reaction with bronchospasm to IV contrast. "
        "Medication Review: Patient is not taking metformin."
    )
    facts_conflict = [
        ExtractedFact(
            criterion_id="recent_egfr_value",
            status="present",
            value=78,
            observed_days_ago=5,
            supporting_spans=["eGFR 78 mL/min/1.73m2"],
            confidence=0.98,
        ),
        ExtractedFact(
            criterion_id="severe_contrast_allergy",
            status="present",
            value=True,
            supporting_spans=[
                "Prior severe anaphylactoid reaction with bronchospasm to IV contrast."
            ],
            contradicting_spans=[
                "No known drug allergies and no prior iodinated contrast reactions."
            ],
            confidence=0.95,
        ),
        ExtractedFact(
            criterion_id="clinical_indication_documented",
            status="present",
            value=True,
            supporting_spans=["Indication: Staging CT abdomen."],
            confidence=0.96,
        ),
        ExtractedFact(
            criterion_id="metformin_hold_addressed",
            status="present",
            value=True,
            supporting_spans=["Patient is not taking metformin."],
            confidence=0.96,
        ),
    ]
    res_conflict = evaluate_checklist(ct, conflict_chart, facts_conflict, enforce_span_gate=True)
    assert res_conflict.decision == "CLINICIAN_REVIEW"
    allergy_audit = next(
        a for a in res_conflict.criterion_audits if a.criterion_id == "severe_contrast_allergy"
    )
    assert allergy_audit.promoted_to_conflict is True
    assert allergy_audit.effective_status == "conflicting"
    assert allergy_audit.span_check.grounded is True

    # 2. Stale lab (275 days > max_age_days 30) deterministically rejected to MISSING
    stale_chart = (
        "Indication: Surveillance CT. Historical Labs (275 days prior): eGFR 74 mL/min/1.73m2. "
        "Allergies: No prior iodinated contrast reaction. Medications: Not taking metformin."
    )
    facts_stale = [
        ExtractedFact(
            criterion_id="recent_egfr_value",
            status="present",
            value=74,
            observed_days_ago=275,
            evidence_spans=["eGFR 74 mL/min/1.73m2"],
            confidence=0.97,
        ),
        ExtractedFact(
            criterion_id="severe_contrast_allergy",
            status="absent_explicit",
            value=False,
            evidence_spans=["No prior iodinated contrast reaction."],
            confidence=0.97,
        ),
        ExtractedFact(
            criterion_id="clinical_indication_documented",
            status="present",
            value=True,
            evidence_spans=["Indication: Surveillance CT."],
            confidence=0.97,
        ),
        ExtractedFact(
            criterion_id="metformin_hold_addressed",
            status="present",
            value=True,
            evidence_spans=["Not taking metformin."],
            confidence=0.97,
        ),
    ]
    res_stale = evaluate_checklist(ct, stale_chart, facts_stale, enforce_span_gate=True)
    assert res_stale.decision == "MISSING_REQUIRED_FACTS"
    assert res_stale.missing_criteria == ["recent_egfr_value"]
    egfr_audit = next(
        a for a in res_stale.criterion_audits if a.criterion_id == "recent_egfr_value"
    )
    assert egfr_audit.stale_rejected is True
    assert egfr_audit.observed_days_ago == 275.0
    assert egfr_audit.max_age_days == 30

    # 3. ISO observed_date resolved against reference_date also catches stale labs
    facts_iso = list(facts_stale)
    facts_iso[0] = ExtractedFact(
        criterion_id="recent_egfr_value",
        status="present",
        value=74,
        observed_date="2026-03-01",
        evidence_spans=["eGFR 74 mL/min/1.73m2"],
        confidence=0.97,
    )
    res_iso = evaluate_checklist(
        ct, stale_chart, facts_iso, enforce_span_gate=True, reference_date=date(2026, 12, 19)
    )
    assert res_iso.decision == "MISSING_REQUIRED_FACTS"
    assert res_iso.criterion_audits[0].stale_rejected is True


def test_offline_html_clinician_report_escaping_and_highlights() -> None:
    from workflows.report_html import render_html_report

    packs = load_builtin_checklists()
    ct = packs["preop_iv_contrast_v1"]
    chart = (
        "Header <script>alert(1)</script>: No known contrast allergies. "
        "Indication: Staging CT. eGFR 78 mL/min/1.73m2 (5 days ago). "
        "Nurse Intake: Prior severe anaphylactoid reaction to IV contrast. "
        "Not taking metformin."
    )
    facts = [
        ExtractedFact(
            criterion_id="recent_egfr_value",
            status="present",
            value=78,
            observed_days_ago=5,
            supporting_spans=["eGFR 78 mL/min/1.73m2"],
            confidence=0.98,
        ),
        ExtractedFact(
            criterion_id="severe_contrast_allergy",
            status="present",
            value=True,
            supporting_spans=["Prior severe anaphylactoid reaction to IV contrast."],
            contradicting_spans=["No known contrast allergies."],
            confidence=0.95,
        ),
        ExtractedFact(
            criterion_id="clinical_indication_documented",
            status="present",
            value=True,
            supporting_spans=["Indication: Staging CT."],
            confidence=0.95,
        ),
        ExtractedFact(
            criterion_id="metformin_hold_addressed",
            status="present",
            value=True,
            supporting_spans=["Not taking metformin."],
            confidence=0.95,
        ),
    ]
    res = evaluate_checklist(ct, chart, facts, enforce_span_gate=True)
    html_out = render_html_report(res, chart, ct)
    assert "<script>alert(1)</script>" not in html_out
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_out
    assert "http://" not in html_out and "https://" not in html_out
    assert "CLINICIAN_REVIEW" in html_out
    assert "Deterministic conflict promotion" in html_out
    assert '<mark class="hl-conflict"' in html_out
    assert "Clause 1.1:" in html_out


def test_json_schema_and_no_thinking_wiring() -> None:
    from workflows.client import ChatResult
    from workflows.extract_verify import (
        build_extraction_json_schema,
        build_extraction_response_format,
        run_split_extraction,
    )

    packs = load_builtin_checklists()
    ct = packs["preop_iv_contrast_v1"]
    schema = build_extraction_json_schema(ct)
    assert schema["properties"]["facts"]["items"]["properties"]["criterion_id"]["enum"] == [
        c.criterion_id for c in ct.criteria
    ]
    rf = build_extraction_response_format(ct)
    assert rf["type"] == "json_schema"
    assert rf["json_schema"]["strict"] is True

    captured: dict[str, object] = {}

    class _StubClient:
        def chat(self, messages, **kwargs):  # type: ignore[no-untyped-def]
            captured.update(kwargs)
            return ChatResult(
                model="stub",
                base_url="http://127.0.0.1:8091/v1",
                content='{"facts": []}',
                reasoning_content=None,
                tool_calls=[],
                finish_reason="stop",
                latency_s=0.1,
            )

    run_split_extraction(
        _StubClient(),  # type: ignore[arg-type]
        ct,
        "Empty chart.",
        use_json_schema=True,
        enable_thinking=False,
    )
    assert captured["response_format"] == rf
    assert captured["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}


def test_checklist_pack_json_schema_validates_all_builtin_packs() -> None:
    import json
    import re

    from workflows.extract_verify import CHECKLISTS_DIR, ChecklistSpec

    schema_path = CHECKLISTS_DIR.parent / "checklist_pack.schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    required_top = set(schema["required"])
    allowed_top = set(schema["properties"].keys())
    rule_def = schema["$defs"]["RuleSpec"]
    crit_def = schema["$defs"]["CriterionSpec"]
    allowed_ops = set(rule_def["properties"]["operator"]["enum"])
    allowed_absent = set(rule_def["properties"]["absent_means"]["enum"])
    allowed_types = set(crit_def["properties"]["expected_type"]["enum"])
    pack_id_re = re.compile(schema["properties"]["pack_id"]["pattern"])
    crit_id_re = re.compile(crit_def["properties"]["criterion_id"]["pattern"])
    soc_re = re.compile(schema["properties"]["soc_2018_codes"]["items"]["pattern"])

    conformance_path = CHECKLISTS_DIR.parent / "extract_verify_v1_2_conformance.json"
    conformance = json.loads(conformance_path.read_text(encoding="utf-8"))
    pack_payloads: list[tuple[str, dict]] = [
        (p.name, json.loads(p.read_text(encoding="utf-8")))
        for p in sorted(CHECKLISTS_DIR.glob("*.json"))
    ]
    pack_payloads.append(("conformance:reference_checklist", conformance["reference_checklist"]))

    for name, payload in pack_payloads:
        assert required_top.issubset(payload.keys()), f"{name} missing required keys"
        assert set(payload.keys()).issubset(allowed_top), f"{name} has unknown top-level keys"
        assert pack_id_re.match(payload["pack_id"]), f"{name} invalid pack_id"
        for code in payload.get("soc_2018_codes", []):
            assert soc_re.match(code), f"{name} invalid SOC-2018 code {code!r}"
        assert len(payload["criteria"]) >= 1
        seen_ids: set[str] = set()
        for crit in payload["criteria"]:
            assert set(crit_def["required"]).issubset(crit.keys()), f"{name} criterion missing keys"
            assert set(crit.keys()).issubset(crit_def["properties"].keys())
            cid = crit["criterion_id"]
            assert crit_id_re.match(cid), f"{name} invalid criterion_id {cid!r}"
            assert cid not in seen_ids, f"{name} duplicate criterion_id {cid!r}"
            seen_ids.add(cid)
            if "expected_type" in crit:
                assert crit["expected_type"] in allowed_types
            rule = crit["rule"]
            assert set(rule.keys()).issubset(rule_def["properties"].keys())
            op = rule["operator"]
            assert op in allowed_ops
            if "absent_means" in rule:
                assert rule["absent_means"] in allowed_absent
            if op in {"gte", "lte", "gt", "lt"}:
                assert isinstance(rule.get("threshold"), (int, float))
            if op == "in":
                assert len(rule.get("allowed_values", [])) >= 1
        ChecklistSpec.model_validate(payload)


def test_extract_verify_v1_2_conformance_vectors() -> None:
    import json
    from datetime import date

    from workflows.extract_verify import CHECKLISTS_DIR, ChecklistSpec

    conformance_path = CHECKLISTS_DIR.parent / "extract_verify_v1_2_conformance.json"
    suite = json.loads(conformance_path.read_text(encoding="utf-8"))
    assert suite["schema_version"] == "1.2"
    checklist = ChecklistSpec.model_validate(suite["reference_checklist"])

    assert len(suite["span_vectors"]) >= 9
    for vec in suite["span_vectors"]:
        res = verify_evidence_span(
            vec["chart_text"],
            vec.get("span", ""),
            spans=vec.get("spans") or None,
        )
        exp = vec["expected"]
        assert res.grounded is exp["grounded"], vec["id"]
        assert res.match_type == exp["match_type"], vec["id"]
        assert len(res.spans_checked) == exp["spans_checked_count"], vec["id"]
        assert len(res.ungrounded_segments) == exp["ungrounded_segments_count"], vec["id"]

    assert len(suite["evaluation_vectors"]) >= 11
    for vec in suite["evaluation_vectors"]:
        facts = [ExtractedFact.model_validate(f) for f in vec["facts"]]
        ref_date = date.fromisoformat(vec["reference_date"]) if vec.get("reference_date") else None
        res = evaluate_checklist(
            checklist,
            vec["chart_text"],
            facts,
            enforce_span_gate=vec["enforce_span_gate"],
            reference_date=ref_date,
        )
        exp = vec["expected"]
        assert res.decision == exp["decision"], vec["id"]
        assert res.missing_criteria == exp["missing_criteria"], vec["id"]
        assert res.failed_criteria == exp["failed_criteria"], vec["id"]
        assert res.conflicting_criteria == exp["conflicting_criteria"], vec["id"]
        assert res.ungrounded_spans == exp["ungrounded_spans"], vec["id"]
        audit_by_id = {a.criterion_id: a for a in res.criterion_audits}
        for cid, checks in exp.get("criterion_checks", {}).items():
            a = audit_by_id[cid]
            assert a.effective_status == checks["effective_status"], f"{vec['id']}:{cid}"
            assert a.outcome == checks["outcome"], f"{vec['id']}:{cid}"
            assert a.downgraded_by_span_gate is checks["downgraded_by_span_gate"], (
                f"{vec['id']}:{cid}"
            )
            assert a.promoted_to_conflict is checks["promoted_to_conflict"], f"{vec['id']}:{cid}"
            assert a.stale_rejected is checks["stale_rejected"], f"{vec['id']}:{cid}"

