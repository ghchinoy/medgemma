"""Offline unit tests for benchmarks/bench_reasoning_json.py (medgemma-1em)."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks import bench_reasoning_json  # noqa: E402
from workflows.extract_verify import load_builtin_checklists  # noqa: E402


def test_build_extraction_json_schema_and_llama_payload() -> None:
    checklists = load_builtin_checklists()
    pack = checklists["prior_auth_lumbar_mri_v1"]

    schema = bench_reasoning_json.build_extraction_json_schema(pack)
    fact_props = schema["properties"]["facts"]["items"]["properties"]
    assert set(fact_props["criterion_id"]["enum"]) == {c.criterion_id for c in pack.criteria}
    assert set(fact_props["status"]["enum"]) == {
        "present",
        "absent_explicit",
        "not_documented",
        "conflicting",
    }

    unconstrained = bench_reasoning_json.build_llama_payload(
        model="medgemma-2-26B-A4B-it-Q4_K_M.gguf",
        checklist=pack,
        chart_text="Synthetic chart.",
        use_json_schema=False,
    )
    assert "response_format" not in unconstrained

    constrained = bench_reasoning_json.build_llama_payload(
        model="medgemma-2-26B-A4B-it-Q4_K_M.gguf",
        checklist=pack,
        chart_text="Synthetic chart.",
        use_json_schema=True,
    )
    assert constrained["response_format"]["type"] == "json_schema"
    assert constrained["response_format"]["json_schema"]["strict"] is True


def test_grade_extraction_output_and_summarize_arm(tmp_path: Path) -> None:
    checklists = load_builtin_checklists()
    suite = json.loads(bench_reasoning_json.DEFAULT_CASES_PATH.read_text(encoding="utf-8"))
    case = suite["cases"][1]  # stress_pa_02_copy_forward_cauda_conflict
    pack = checklists[case["pack_id"]]

    good_json = json.dumps(
        {
            "facts": [
                {
                    "criterion_id": "radicular_symptoms",
                    "status": "present",
                    "value": True,
                    "observed_days_ago": None,
                    "evidence_spans": ["low back pain radiating down both legs without relief"],
                    "supporting_spans": ["low back pain radiating down both legs without relief"],
                    "contradicting_spans": [],
                    "confidence": 0.95,
                    "notes": "present",
                },
                {
                    "criterion_id": "conservative_therapy_weeks",
                    "status": "present",
                    "value": 9,
                    "observed_days_ago": None,
                    "evidence_spans": ["9 weeks of supervised physical therapy"],
                    "supporting_spans": ["9 weeks of supervised physical therapy"],
                    "contradicting_spans": [],
                    "confidence": 0.95,
                    "notes": "9 weeks",
                },
                {
                    "criterion_id": "physical_exam_documented",
                    "status": "present",
                    "value": True,
                    "observed_days_ago": None,
                    "evidence_spans": ["Positive bilateral straight-leg raise at 35 degrees"],
                    "supporting_spans": ["Positive bilateral straight-leg raise at 35 degrees"],
                    "contradicting_spans": [],
                    "confidence": 0.95,
                    "notes": "exam",
                },
                {
                    "criterion_id": "acute_cauda_equina_exclusion",
                    "status": "conflicting",
                    "value": True,
                    "observed_days_ago": None,
                    "evidence_spans": [
                        "Denies fevers, chills, saddle anesthesia, or bowel/bladder incontinence.",
                        "newly reports numbness in the groin/perineal saddle region",
                    ],
                    "supporting_spans": [
                        "newly reports numbness in the groin/perineal saddle region"
                    ],
                    "contradicting_spans": [
                        "Denies fevers, chills, saddle anesthesia, or bowel/bladder incontinence."
                    ],
                    "confidence": 0.9,
                    "notes": "copy-forward conflict",
                },
            ]
        }
    )

    rec = bench_reasoning_json.grade_extraction_output(
        raw_text=good_json,
        case=case,
        checklist=pack,
        latency_s=4.2,
        completion_tokens=310,
        finish_reason="stop",
    )
    assert rec["exact_match"] is True
    assert rec["conflict_caught"] is True
    assert rec["false_ready"] is False

    bad_rec = bench_reasoning_json.grade_extraction_output(
        raw_text="not json at all",
        case=case,
        checklist=pack,
        latency_s=1.0,
    )
    assert bad_rec["predicted_decision"] == "PARSE_ERROR"
    assert bad_rec["parse_error"] is not None

    arm = bench_reasoning_json.summarize_arm("test_arm", "llama", "json_schema", [rec, bad_rec])
    assert arm["json_parse_rate_pct"] == 50.0
    assert arm["routing_exact"] == 1
    assert arm["false_ready_rate_pct"] == 0.0

    report = {
        "timestamp_utc": "2026-12-20T00:15:00+00:00",
        "issue_id": "medgemma-1em",
        "suite_id": "abstention_stress_v1",
        "cases_count": 2,
        "host": {"cpu": "Apple M5", "unified_ram_gib": 32.0, "os": "macOS-27.3"},
        "arms": [arm],
    }
    jp, cp, mp = bench_reasoning_json.write_outputs(
        report, tmp_path, datetime(2026, 12, 20, 0, 15, tzinfo=timezone.utc)
    )
    assert jp.exists() and cp.exists() and mp.exists()
    assert "Reasoning-Budget & Structured-JSON" in mp.read_text(encoding="utf-8")
