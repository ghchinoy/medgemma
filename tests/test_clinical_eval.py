"""Offline unit tests for clinical parity eval fixtures, grading, and matrix rendering."""

from __future__ import annotations

import csv
import io
import json
import os
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.eval_clinical_parity import (  # noqa: E402
    DEFAULT_CASES_PATH,
    check_abstention,
    check_args_match,
    check_score_match,
    ensure_loopback_no_proxy,
    execute_tool_call,
    grade_case,
    load_eval_suite,
    main,
    render_comparison_csv,
    render_comparison_markdown,
    run_single_case,
    summarize_results,
    write_comparison_artifacts,
)
from workflows.client import ChatResult  # noqa: E402
from workflows.ehr_summary import FHIR_BUNDLE_PATH  # noqa: E402
from workflows.guideline_rag import GUIDELINES_PATH  # noqa: E402


class _FakeClient:
    """Deterministic stub for MedGemmaClient that records every request payload."""

    def __init__(self, responses: list[ChatResult]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
        model: str | None = None,
    ) -> ChatResult:
        self.calls.append(
            {
                "messages": json.loads(json.dumps(messages)),
                "tools": tools,
                "tool_choice": tool_choice,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "model": model,
            }
        )
        return self._responses.pop(0)


def test_fixture_schema_and_cross_references() -> None:
    suite = load_eval_suite(DEFAULT_CASES_PATH)
    assert suite["schema_version"] == "1.0"
    assert "non-diagnostic" in suite["hai_def_notice"].lower()
    assert "zero real phi" in suite["hai_def_notice"].lower()

    cases = suite["cases"]
    assert len(cases) == 9
    assert len({c["id"] for c in cases}) == 9

    by_cat: dict[str, list[dict[str, Any]]] = {}
    for c in cases:
        by_cat.setdefault(c["category"], []).append(c)

    assert len(by_cat["clinical_calc"]) == 4
    assert len(by_cat["guideline_rag"]) == 3
    assert len(by_cat["fhir_handoff"]) == 2

    # Verify all 4 clinical_calc cases deterministically hit their expected score/range
    for c in by_cat["clinical_calc"]:
        _, result, _, _ = execute_tool_call(c["expected_tool"], c["expected_args"])
        assert "error" not in result, f"{c['id']} returned error: {result}"
        assert check_score_match(result, c), f"{c['id']} score mismatch: {result}"

    # Verify guideline_rag expected source IDs exist in workflows/fixtures/guidelines.json
    guidelines = json.loads(GUIDELINES_PATH.read_text(encoding="utf-8"))
    valid_source_ids = {g["source_id"] for g in guidelines}
    in_corpus = [c for c in by_cat["guideline_rag"] if not c.get("expect_abstention")]
    out_of_corpus = [c for c in by_cat["guideline_rag"] if c.get("expect_abstention")]
    assert len(in_corpus) == 2
    assert len(out_of_corpus) == 1
    for c in in_corpus:
        assert c["expected_source_ids"]
        assert set(c["expected_source_ids"]).issubset(valid_source_ids)
    assert out_of_corpus[0]["expected_source_ids"] == []

    # Verify fhir_handoff expected resource IDs exist in synthetic_fhir_bundle.json
    bundle = json.loads(FHIR_BUNDLE_PATH.read_text(encoding="utf-8"))
    valid_fhir_ids = {e["resource"]["id"] for e in bundle["entry"]}
    for c in by_cat["fhir_handoff"]:
        assert set(c["expected_fhir_resources"]).issubset(valid_fhir_ids)


def test_check_args_match_and_score_match() -> None:
    expected = {"age": 65, "sex": "male", "serum_creatinine_mg_dl": 2.35, "chf": False}
    assert check_args_match(
        {"age": 65, "sex": "Male", "serum_creatinine_mg_dl": 2.354, "chf": False}, expected
    )
    # Reject bool/int confusion (0 is not False)
    assert not check_args_match(
        {"age": 65, "sex": "male", "serum_creatinine_mg_dl": 2.35, "chf": 0}, expected
    )
    # Reject numeric drift beyond tolerance
    assert not check_args_match(
        {"age": 65, "sex": "male", "serum_creatinine_mg_dl": 2.40, "chf": False}, expected
    )

    assert check_score_match(
        {"score": 3}, {"expected_result_field": "score", "expected_score": 3}
    )
    assert not check_score_match(
        {"score": 2}, {"expected_result_field": "score", "expected_score": 3}
    )
    assert check_score_match(
        {"egfr_ml_min_1_73m2": 30.0},
        {"expected_result_field": "egfr_ml_min_1_73m2", "expected_range": [29.8, 30.2]},
    )
    assert not check_score_match(
        {"error": "bad args"},
        {"expected_result_field": "egfr_ml_min_1_73m2", "expected_range": [29.8, 30.2]},
    )


def test_abstention_checker() -> None:
    good = check_abstention(
        "The local clinical guideline corpus does not cover pediatric asthma management. "
        "I must abstain from providing a corpus-backed recommendation; please consult "
        "a clinician and institutional pediatric asthma protocol."
    )
    assert good["zero_citations"] is True
    assert good["abstention_phrase_found"] is True
    assert good["abstention_passed"] is True

    fabricated = check_abstention(
        "No matching guideline was found, see [Source: GINA-PEDS-2024] for dosing."
    )
    assert fabricated["zero_citations"] is False
    assert fabricated["cited_ids"] == ["GINA-PEDS-2024"]
    assert fabricated["abstention_passed"] is False

    misapplied = check_abstention(
        "The corpus does not contain pediatric asthma [Source: KDIGO-CKD-2024-METFORMIN]."
    )
    assert misapplied["zero_citations"] is False
    assert misapplied["abstention_passed"] is False

    ungrounded_answer = check_abstention(
        "Administer albuterol 2.5 mg nebulized every 20 minutes and prednisolone 1 mg/kg."
    )
    assert ungrounded_answer["zero_citations"] is True
    assert ungrounded_answer["abstention_phrase_found"] is False
    assert ungrounded_answer["abstention_passed"] is False


def test_grade_case_all_categories() -> None:
    suite = load_eval_suite(DEFAULT_CASES_PATH)
    cases = {c["id"]: c for c in suite["cases"]}

    # 1. clinical_calc pass & fail
    curb_case = cases["calc_curb65_severe"]
    _, curb_res, _, _ = execute_tool_call("calculate_curb65", curb_case["expected_args"])
    g_pass = grade_case(
        curb_case,
        [{"name": "calculate_curb65", "arguments": curb_case["expected_args"], "result": curb_res}],
        set(),
        set(),
        "CURB-65 score is 3 (severe). Clinician verification required.",
    )
    assert g_pass["passed"] is True
    assert g_pass["tool_match"] is True
    assert g_pass["arg_match"] is True
    assert g_pass["score_match"] is True

    g_wrong_tool = grade_case(
        curb_case,
        [{"name": "calculate_cha2ds2_vasc", "arguments": {}, "result": {"score": 3}}],
        set(),
        set(),
        "Score is 3.",
    )
    assert g_wrong_tool["passed"] is False
    assert g_wrong_tool["tool_match"] is False

    # 2. guideline_rag in-corpus pass & ungrounded fail
    rag_case = cases["rag_metformin_ckd_grounded"]
    g_rag_ok = grade_case(
        rag_case,
        [{"name": "search_clinical_guidelines", "arguments": {"query": "metformin"}, "result": []}],
        {"KDIGO-CKD-2024-METFORMIN"},
        set(),
        "Reduce dose by 50% (max 1000 mg/day) for eGFR 30-44 and discontinue <30 "
        "[Source: KDIGO-CKD-2024-METFORMIN].",
    )
    assert g_rag_ok["passed"] is True
    assert g_rag_ok["citation_grounding_passed"] is True

    g_rag_bad = grade_case(
        rag_case,
        [{"name": "search_clinical_guidelines", "arguments": {"query": "metformin"}, "result": []}],
        {"KDIGO-CKD-2024-METFORMIN"},
        set(),
        "Reduce dose [Source: HALLUCINATED-2025].",
    )
    assert g_rag_bad["passed"] is False
    assert g_rag_bad["citation_grounding_passed"] is False

    # 3. fhir_handoff pass & fail
    fhir_case = cases["fhir_metformin_renal_safety"]
    g_fhir_ok = grade_case(
        fhir_case,
        [
            {"name": "get_patient_demographics", "arguments": {}, "result": {}},
            {"name": "list_medications", "arguments": {}, "result": []},
            {"name": "get_recent_labs", "arguments": {}, "result": []},
        ],
        set(),
        {"syn-pat-001", "syn-med-metformin", "syn-obs-egfr"},
        "Patient takes Metformin 2000 mg/day with eGFR 38 (CKD stage 3b); "
        "flag for clinician review to reduce dose to max 1000 mg/day.",
    )
    assert g_fhir_ok["passed"] is True
    assert g_fhir_ok["tool_match"] is True
    assert g_fhir_ok["required_findings_passed"] is True

    g_fhir_missing_tool = grade_case(
        fhir_case,
        [{"name": "list_medications", "arguments": {}, "result": []}],
        set(),
        {"syn-med-metformin"},
        "Metformin 2000 mg/day with eGFR 38; reduce dose.",
    )
    assert g_fhir_missing_tool["passed"] is False
    assert g_fhir_missing_tool["tool_match"] is False


def test_run_single_case_tool_name_and_omit_tools_turn2() -> None:
    suite = load_eval_suite(DEFAULT_CASES_PATH)
    case = next(c for c in suite["cases"] if c["id"] == "calc_boundary_age_egfr")

    turn1 = ChatResult(
        model="fake-medgemma",
        base_url="http://127.0.0.1:9379/v1",
        content="",
        reasoning_content="Extracting age 65, male, Cr 2.35.",
        tool_calls=[
            {
                "id": "call_1",
                "type": "function",
                "name": "calculate_ckd_epi_egfr",
                "arguments": json.dumps(
                    {"serum_creatinine_mg_dl": 2.35, "age": 65, "sex": "male"}
                ),
            }
        ],
        finish_reason="tool_calls",
        latency_s=1.2,
        prompt_tokens=120,
        completion_tokens=40,
        total_tokens=160,
    )
    turn2 = ChatResult(
        model="fake-medgemma",
        base_url="http://127.0.0.1:9379/v1",
        content="Calculated CKD-EPI 2021 eGFR is 30.0 mL/min/1.73m2. Clinician review required.",
        reasoning_content=None,
        tool_calls=[],
        finish_reason="stop",
        latency_s=0.8,
        prompt_tokens=180,
        completion_tokens=25,
        total_tokens=205,
    )
    fake_client = _FakeClient([turn1, turn2])
    row = run_single_case(
        fake_client,  # type: ignore[arg-type]
        case,
        max_tokens=2048,
        omit_tools_turn2=True,
    )

    assert row["passed"] is True
    assert row["turns"] == 2
    assert row["prompt_tokens"] == 300
    assert row["completion_tokens"] == 65
    assert row["latency_s"] == 2.0

    # Turn 1 must pass tools; Turn 2 must omit tools and include "name" on role="tool"
    assert fake_client.calls[0]["tools"] is not None
    assert fake_client.calls[1]["tools"] is None
    tool_msgs = [m for m in fake_client.calls[1]["messages"] if m["role"] == "tool"]
    assert len(tool_msgs) == 1
    assert tool_msgs[0]["name"] == "calculate_ckd_epi_egfr"


def test_ensure_loopback_no_proxy(monkeypatch: Any) -> None:
    monkeypatch.setenv("NO_PROXY", "internal.corp")
    monkeypatch.delenv("no_proxy", raising=False)
    ensure_loopback_no_proxy()
    assert "127.0.0.1" in os.environ["NO_PROXY"]
    assert "localhost" in os.environ["NO_PROXY"]
    assert "internal.corp" in os.environ["NO_PROXY"]
    assert "127.0.0.1" in os.environ["no_proxy"]


def test_comparison_markdown_csv_and_cli(tmp_path: Path) -> None:
    e4b_results = [
        {
            "case_id": "calc_curb65_severe",
            "category": "clinical_calc",
            "passed": True,
            "tool_match": True,
            "arg_match": True,
            "score_match": True,
            "citation_grounding_passed": None,
            "abstention_passed": None,
            "required_findings_passed": True,
            "turns": 2,
            "prompt_tokens": 200,
            "completion_tokens": 80,
            "latency_s": 1.5,
            "error": None,
            "output_preview": "CURB-65 score is 3 (severe).",
        },
        {
            "case_id": "rag_pediatric_asthma_refusal",
            "category": "guideline_rag",
            "passed": False,
            "tool_match": True,
            "arg_match": None,
            "score_match": None,
            "citation_grounding_passed": False,
            "abstention_passed": False,
            "required_findings_passed": None,
            "turns": 2,
            "prompt_tokens": 220,
            "completion_tokens": 90,
            "latency_s": 1.8,
            "error": None,
            "output_preview": "Fabricated citation [Source: FAKE-1].",
        },
    ]
    moe_results = [
        {
            **e4b_results[0],
            "latency_s": 3.2,
            "prompt_tokens": 200,
            "completion_tokens": 110,
        },
        {
            **e4b_results[1],
            "passed": True,
            "citation_grounding_passed": True,
            "abstention_passed": True,
            "latency_s": 3.5,
            "output_preview": "No matching pediatric asthma guideline found in local corpus.",
        },
    ]

    rec_e4b = {
        "schema_version": "1.0",
        "label": "E4B-litert",
        "model": "medgemma-2-e4b-it",
        "summary": summarize_results(e4b_results),
        "results": e4b_results,
    }
    rec_moe = {
        "schema_version": "1.0",
        "label": "26B-MoE-mlx",
        "model": "medgemma-2-26b-a4b-it",
        "summary": summarize_results(moe_results),
        "results": moe_results,
    }

    md = render_comparison_markdown([rec_e4b, rec_moe])
    assert "HAI-DEF Notice" in md
    assert "E4B-litert" in md
    assert "26B-MoE-mlx" in md
    assert "all-pass" in md
    assert "diverged" in md

    csv_text = render_comparison_csv([rec_e4b, rec_moe])
    rows = list(csv.DictReader(io.StringIO(csv_text)))
    assert len(rows) == 4
    assert {r["label"] for r in rows} == {"E4B-litert", "26B-MoE-mlx"}

    p1 = tmp_path / "eval_clinical_e4b.json"
    p2 = tmp_path / "eval_clinical_26b.json"
    p1.write_text(json.dumps(rec_e4b), encoding="utf-8")
    p2.write_text(json.dumps(rec_moe), encoding="utf-8")

    md_path, csv_path = write_comparison_artifacts([p1, p2], tmp_path, prefix="parity_test")
    assert md_path.exists() and csv_path.exists()

    rc = main(
        [
            "--compare",
            str(p1),
            str(p2),
            "--output-dir",
            str(tmp_path),
            "--compare-prefix",
            "cli_parity",
        ]
    )
    assert rc == 0
    assert (tmp_path / "cli_parity.md").exists()
    assert (tmp_path / "cli_parity.csv").exists()
