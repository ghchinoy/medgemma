"""Offline unit tests for the TrialGPT public clinical benchmark bridge (medgemma-ale.4)."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.eval_public_bridge import (  # noqa: E402
    TRIALGPT_LABELS,
    audit_bridge_markdown_against_receipts,
    audit_upstream_trialgpt_leakage,
    build_trialgpt_json_schema,
    compare_bridge_receipts_paired,
    compute_bridge_metrics,
    compute_sentence_overlap_f1,
    extract_valid_sentence_indices,
    parse_expert_sentences,
    parse_trialgpt_response,
    prepare_patient_grouped_trialgpt_test,
    render_bridge_csv,
    render_bridge_markdown,
)
from benchmarks.eval_stats import UNPARSEABLE_LABEL  # noqa: E402


def _make_synthetic_trialgpt_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    idx = 0
    for pt in range(10):
        for crit_i, (ctype, lbl) in enumerate(
            [
                ("inclusion", "included"),
                ("inclusion", "not enough information"),
                ("exclusion", "not excluded"),
                ("exclusion", "excluded"),
                ("inclusion", "not included"),
                ("exclusion", "not applicable"),
            ]
        ):
            rows.append(
                {
                    "annotation_id": idx,
                    "patient_id": f"sigir-{pt:02d}",
                    "note": f"0. Patient {pt} has chest pain.\n1. Normal ECG.\n2. No allergies.",
                    "trial_id": f"NCT0000{pt:02d}",
                    "trial_title": "Synthetic Trial",
                    "criterion_type": ctype,
                    "criterion_text": f"Criterion {crit_i} text for patient {pt}",
                    "expert_sentences": "[0, 1]",
                    "expert_eligibility": lbl,
                    "training": crit_i < 5,  # Intentionally leaks all 10 patients into test!
                }
            )
            idx += 1
    return rows


def test_patient_grouped_split_eliminates_upstream_leakage() -> None:
    rows = _make_synthetic_trialgpt_rows()
    upstream = audit_upstream_trialgpt_leakage(rows)
    assert upstream["upstream_leaks_patients"] is True
    assert upstream["upstream_overlapping_patients"] == 10

    bundle = prepare_patient_grouped_trialgpt_test(rows, test_fraction=0.20, seed=42)
    assert bundle["mpq1_hygiene"]["passed"] is True
    assert bundle["n_test"] > 0
    assert bundle["small_sample_disclaimer"]["triggered"] is True

    # Determinism check.
    bundle2 = prepare_patient_grouped_trialgpt_test(rows, test_fraction=0.20, seed=42)
    assert bundle["manifest_sha256"] == bundle2["manifest_sha256"]


def test_response_parser_json_schema_and_sentence_grounding() -> None:
    inc_schema = build_trialgpt_json_schema("inclusion")
    assert set(inc_schema["properties"]["eligibility"]["enum"]) == {
        "included",
        "not included",
        "not enough information",
        "not applicable",
    }
    exc_schema = build_trialgpt_json_schema("exclusion")
    assert set(exc_schema["properties"]["eligibility"]["enum"]) == {
        "excluded",
        "not excluded",
        "not enough information",
        "not applicable",
    }

    lbl, sents, brief, err = parse_trialgpt_response(
        '```json\n{"eligibility": "not enough information", "evidence_sentences": [0, 2], '
        '"reasoning_brief": "Missing scan."}\n```'
    )
    assert err is None
    assert lbl == "not enough information"
    assert sents == [0, 2]
    assert brief == "Missing scan."

    bad_lbl, _, _, bad_err = parse_trialgpt_response('{"eligibility": "maybe_ok"}')
    assert bad_lbl == UNPARSEABLE_LABEL
    assert bad_err is not None

    empty_lbl, _, _, empty_err = parse_trialgpt_response("")
    assert empty_lbl == UNPARSEABLE_LABEL
    assert empty_err == "empty_response"

    valid = extract_valid_sentence_indices("0. First.\n1. Second.\n2. Third.")
    assert valid == {0, 1, 2}
    assert parse_expert_sentences("[0, 2]") == [0, 2]
    assert compute_sentence_overlap_f1([0, 2], [0, 1]) == 0.5
    assert compute_sentence_overlap_f1([], []) == 1.0


def test_bridge_metrics_paired_bootstrap_and_receipt_audit() -> None:
    base_records = []
    cand_records = []
    for i, gold in enumerate(TRIALGPT_LABELS * 3):
        base_pred = gold if i % 2 == 0 else "not excluded"
        cand_pred = gold
        base_records.append(
            {
                "annotation_id": i,
                "patient_id": f"pt-{i % 4}",
                "trial_id": "NCT1",
                "criterion_type": "inclusion",
                "expert_eligibility": gold,
                "predicted_eligibility": base_pred,
                "expert_sentences": [0],
                "predicted_sentences": [0],
                "sentences_in_bounds": True,
                "sentence_overlap_f1": 1.0,
                "latency_s": 1.5,
            }
        )
        cand_records.append(
            {
                "annotation_id": i,
                "patient_id": f"pt-{i % 4}",
                "trial_id": "NCT1",
                "criterion_type": "inclusion",
                "expert_eligibility": gold,
                "predicted_eligibility": cand_pred,
                "expert_sentences": [0],
                "predicted_sentences": [0],
                "sentences_in_bounds": True,
                "sentence_overlap_f1": 1.0,
                "latency_s": 2.0,
            }
        )

    r_base = {
        "label": "E4B-base",
        "model": "e4b",
        "summary": compute_bridge_metrics(base_records, bootstrap_draws=500, bootstrap_seed=42),
        "records": base_records,
    }
    r_cand = {
        "label": "26B-cand",
        "model": "26b",
        "summary": compute_bridge_metrics(cand_records, bootstrap_draws=500, bootstrap_seed=42),
        "records": cand_records,
    }
    assert r_cand["summary"]["macro_f1"] == 1.0
    assert r_cand["summary"]["all_aspect_pass"]["all_aspect_pass"] is True

    paired = compare_bridge_receipts_paired(r_base, r_cand, n_draws=500, seed=42)
    assert paired["baseline_retained"] is False
    assert paired["verdict"] == "CANDIDATE IMPROVED"
    assert paired["paired_metrics"]["macro_f1"]["gain_point"] > 0.0

    md = render_bridge_markdown([r_base, r_cand], paired_comparison=paired)
    csv_out = render_bridge_csv([r_base, r_cand])
    assert "macro_f1_ci_low" in csv_out

    audit = audit_bridge_markdown_against_receipts(md, [r_base, r_cand], paired_comparison=paired)
    assert audit["passed"] is True

    # Self-comparison triggers Baseline Retention (delta = 0).
    tie = compare_bridge_receipts_paired(r_cand, r_cand, n_draws=500, seed=42)
    assert tie["baseline_retained"] is True
    assert "BASELINE RETAINED" in tie["verdict"]
