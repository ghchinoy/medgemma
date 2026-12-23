"""Offline unit tests for scripts/trialgpt_eval_runner.py (medgemma-ran.2)."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.eval_public_bridge import TRIALGPT_LABELS  # noqa: E402
from scripts.trialgpt_eval_runner import (  # noqa: E402
    build_error_slice_summary,
    prepare_three_way_trialgpt_splits,
)


def _synthetic_trialgpt_rows() -> list[dict]:
    rows = []
    aid = 1
    for p_idx in range(30):
        pid = f"SYNTH-PT-{p_idx:03d}"
        for l_idx, lbl in enumerate(TRIALGPT_LABELS):
            ctype = "inclusion" if lbl in {"included", "not included"} else "exclusion"
            rows.append(
                {
                    "annotation_id": aid,
                    "patient_id": pid,
                    "trial_id": f"NCT0000{l_idx}",
                    "trial_title": "Synthetic Trial",
                    "criterion_type": ctype,
                    "criterion_text": f"Synthetic criterion {p_idx}-{l_idx} ({lbl})",
                    "note": f"0. Synthetic patient {p_idx} history.\n1. Lab value recorded.",
                    "expert_eligibility": lbl,
                    "expert_sentences": "[0]",
                    "training": True,
                }
            )
            aid += 1
    return rows


def test_three_way_mpq1_trialgpt_splits_have_zero_patient_overlap() -> None:
    rows = _synthetic_trialgpt_rows()
    splits = prepare_three_way_trialgpt_splits(rows, max_val_rows=18, seed=42)
    assert splits["mpq1_3way_hygiene"]["passed"] is True
    train_pts = {r["patient_id"] for r in splits["train_rows"]}
    val_pts = {r["patient_id"] for r in splits["val_rows"]}
    test_pts = {r["patient_id"] for r in splits["test_rows"]}
    assert train_pts.isdisjoint(val_pts)
    assert train_pts.isdisjoint(test_pts)
    assert val_pts.isdisjoint(test_pts)
    assert splits["n_val"] == 18
    assert set(splits["val_class_counts"].keys()) == set(TRIALGPT_LABELS)


def test_error_slice_summary_omits_patient_ids() -> None:
    records = [
        {
            "patient_id": "SECRET-PT-99",
            "criterion_type": "exclusion",
            "criterion_text": "Pregnant women excluded",
            "expert_eligibility": "not applicable",
            "predicted_eligibility": "not excluded",
            "reasoning_brief": "Male patient so not excluded",
        },
        {
            "patient_id": "SECRET-PT-99",
            "criterion_type": "inclusion",
            "criterion_text": "Age >= 18",
            "expert_eligibility": "included",
            "predicted_eligibility": "included",
            "reasoning_brief": "Age 55",
        },
    ]
    summary = build_error_slice_summary(records)
    assert summary["total_errors"] == 1
    assert summary["top_confusion_pairs"][0]["pair"] == "not applicable -> not excluded"
    assert "SECRET-PT-99" not in str(summary)
