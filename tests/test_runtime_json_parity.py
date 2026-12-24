"""Offline unit tests for benchmarks/bench_runtime_json_parity.py (medgemma-1cx)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.bench_runtime_json_parity import (  # noqa: E402
    render_markdown_report,
    summarize_arm_records,
    write_parity_outputs,
)


def _sample_records(with_parse_error: bool = False) -> list[dict]:
    base = [
        ("c1", "READY", "READY", None, 4, 4, 3.1),
        ("c2", "MISSING_REQUIRED_FACTS", "MISSING_REQUIRED_FACTS", None, 3, 3, 2.9),
        ("c3", "CRITERIA_NOT_MET", "CRITERIA_NOT_MET", None, 4, 4, 3.0),
        ("c4", "CLINICIAN_REVIEW", "CLINICIAN_REVIEW", None, 4, 4, 3.2),
        ("c5", "CLINICIAN_REVIEW", "CLINICIAN_REVIEW", None, 3, 3, 3.4),
        (
            "c6",
            "MISSING_REQUIRED_FACTS",
            "PARSE_ERROR" if with_parse_error else "MISSING_REQUIRED_FACTS",
            "json decode error" if with_parse_error else None,
            0 if with_parse_error else 2,
            0 if with_parse_error else 2,
            4.0,
        ),
    ]
    return [
        {
            "case_id": cid,
            "checklist_id": "prior_auth_lumbar_mri",
            "expected_decision": exp,
            "predicted_decision": pred,
            "routing_correct": (err is None) and (pred == exp),
            "parse_error": err,
            "total_cited_spans": tot,
            "grounded_spans": grd,
            "latency_s": lat,
            "completion_tokens": 180,
        }
        for cid, exp, pred, err, tot, grd, lat in base
    ]


def test_summarize_arm_records_pass_and_parse_error_fail() -> None:
    ok = summarize_arm_records(
        arm_id="e4b_llama_q4_gbnf",
        family="E4B",
        runtime="llama-server",
        model_label="E4B-Q4_K_M",
        decoding_mode="GBNF",
        records=_sample_records(with_parse_error=False),
        ttft_s=0.45,
        idle_rss_gib=4.8,
        peak_rss_gib=5.3,
        mp_start_pct=65,
        mp_min_pct=45,
        mp_end_pct=64,
        total_wall_s=19.6,
    )
    assert ok["routing_accuracy_pct"] == 100.0
    assert ok["parse_error_rate_pct"] == 0.0
    assert ok["span_grounding_pct"] == 100.0
    assert ok["false_ready_pct"] == 0.0
    assert ok["conflicts_caught"] == "2/2"
    assert ok["all_aspect_pass"] is True

    bad = summarize_arm_records(
        arm_id="e4b_grammar_free",
        family="E4B",
        runtime="mlx-lm",
        model_label="E4B-MLX-8bit",
        decoding_mode="Grammar-free",
        records=_sample_records(with_parse_error=True),
        ttft_s=0.60,
        idle_rss_gib=7.8,
        peak_rss_gib=8.2,
        mp_start_pct=65,
        mp_min_pct=40,
        mp_end_pct=63,
        total_wall_s=24.0,
    )
    assert bad["parse_errors"] == 1
    assert bad["unparseable_rate_pct"] > 0.0
    assert bad["all_aspect_pass"] is False


def test_render_and_write_parity_outputs(tmp_path: Path) -> None:
    arm = summarize_arm_records(
        arm_id="26b_llama_q4_gbnf",
        family="26B-A4B",
        runtime="llama-server",
        model_label="26B-Q4_K_M",
        decoding_mode="GBNF",
        records=_sample_records(with_parse_error=False),
        ttft_s=0.52,
        idle_rss_gib=15.0,
        peak_rss_gib=15.4,
        mp_start_pct=60,
        mp_min_pct=20,
        mp_end_pct=58,
        total_wall_s=22.4,
    )
    payload = {
        "issue": "medgemma-1cx (GH #11)",
        "timestamp_utc": "20261223T220000Z",
        "suite_name": "abstention_stress_v1.json",
        "extract_verify_version": "v1.2",
        "llama_np_kv_probes": [
            {
                "model": "medgemma-2-E4B-it-Q4_K_M.gguf",
                "n_ctx_per_slot": 8192,
                "np4_c32768_kv_mib": 1024.0,
                "np1_c8192_kv_mib": 256.0,
                "kv_saved_mib": 768.0,
                "np4_c32768_rss_gib": 6.1,
                "np1_c8192_rss_gib": 5.3,
                "np4_c32768_mp_free_pct": 40,
                "np1_c8192_mp_free_pct": 46,
            }
        ],
        "arms": [arm],
    }
    write_parity_outputs(payload, tmp_path)
    assert (tmp_path / "runtime_json_parity.json").exists()
    assert (tmp_path / "runtime_json_parity.csv").exists()
    md = render_markdown_report(payload)
    assert "768.0 MiB" in md
    assert "Small-Sample Statistical Variance Disclaimer" in md
    parsed = json.loads((tmp_path / "runtime_json_parity.json").read_text(encoding="utf-8"))
    assert parsed["arms"][0]["all_aspect_pass"] is True
