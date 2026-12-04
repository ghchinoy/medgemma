"""Unit tests for deterministic clinical tools, citation gate, and synthetic FHIR readers."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from workflows.clinical_calc import (  # noqa: E402
    calculate_cha2ds2_vasc,
    calculate_ckd_epi_egfr,
    calculate_curb65,
)
from workflows.ehr_summary import (  # noqa: E402
    get_patient_demographics,
    get_recent_labs,
    list_active_conditions,
    list_medications,
)
from workflows.guideline_rag import (  # noqa: E402
    search_clinical_guidelines,
    verify_citations,
)


def test_calculate_cha2ds2_vasc() -> None:
    res = calculate_cha2ds2_vasc(
        age=76,
        sex="female",
        chf=False,
        hypertension=True,
        diabetes=True,
        stroke_tia_te=False,
        vascular_disease=False,
    )
    assert res["score"] == 5


def test_calculate_curb65() -> None:
    res = calculate_curb65(
        confusion=False,
        bun_mg_dl=24.0,
        respiratory_rate=32,
        sbp_mmhg=110,
        dbp_mmhg=68,
        age=72,
    )
    assert res["score"] == 3
    assert "severe" in res["severity_tier"]


def test_calculate_ckd_epi_egfr() -> None:
    res = calculate_ckd_epi_egfr(serum_creatinine_mg_dl=1.48, age=76, sex="female")
    assert 34.0 <= res["egfr_ml_min_1_73m2"] <= 40.0


def test_guideline_search_and_citation_gate() -> None:
    docs = search_clinical_guidelines("metformin chronic kidney disease eGFR")
    assert docs and docs[0]["source_id"] == "KDIGO-CKD-2024-METFORMIN"

    ok = verify_citations(
        "Reduce dose by 50% [Source: KDIGO-CKD-2024-METFORMIN].",
        {"KDIGO-CKD-2024-METFORMIN"},
    )
    assert ok["citation_gate_passed"] is True

    bad = verify_citations(
        "See [Source: FAKE-GUIDELINE-999].",
        {"KDIGO-CKD-2024-METFORMIN"},
    )
    assert bad["citation_gate_passed"] is False
    assert bad["ungrounded_ids"] == ["FAKE-GUIDELINE-999"]


def test_synthetic_fhir_readers() -> None:
    pat = get_patient_demographics()
    assert pat["id"] == "syn-pat-001"
    assert len(list_active_conditions()) == 4
    assert len(list_medications()) == 3
    labs = get_recent_labs()
    egfr = next(lab for lab in labs if "eGFR" in lab["test"])
    assert egfr["value"] == 38
