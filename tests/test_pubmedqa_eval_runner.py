"""Offline unit tests for scripts/pubmedqa_eval_runner.py (medgemma-czo.3)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.eval_stats import UNPARSEABLE_LABEL  # noqa: E402
from scripts.pubmedqa_eval_runner import (  # noqa: E402
    build_pubmedqa_user_prompt,
    compare_receipts_paired,
    compute_pubmedqa_metrics,
    parse_pubmedqa_response,
    prepare_three_way_pubmedqa_splits,
)


def _make_synthetic_pubmedqa_rows(n: int = 120) -> list[dict]:
    labels = ["yes"] * 66 + ["no"] * 38 + ["maybe"] * 16
    rows = []
    for i in range(n):
        lbl = labels[i % len(labels)]
        rows.append(
            {
                "pubid": 20000000 + i,
                "question": f"Does synthetic biomarker {i} improve clinical outcome {i}?",
                "context": {
                    "contexts": [
                        f"Background cohort of synthetic patients for study {i}.",
                        f"Results showed outcome aligned with {lbl} in cohort {i}.",
                    ],
                    "labels": ["BACKGROUND", "RESULTS"],
                },
                "final_decision": lbl,
            }
        )
    return rows


def test_three_way_mpq1_pubmedqa_splits_zero_overlap() -> None:
    rows = _make_synthetic_pubmedqa_rows(120)
    splits = prepare_three_way_pubmedqa_splits(
        rows, test_fraction=0.30, val_fraction=0.10, max_val_rows=12, seed=42
    )
    train_ids = {r["pubid"] for r in splits["train_rows"]}
    val_ids = {r["pubid"] for r in splits["val_rows"]}
    test_ids = {r["pubid"] for r in splits["test_rows"]}

    assert splits["mpq1_3way_hygiene"]["passed"] is True
    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)
    assert splits["n_test"] >= 30
    assert splits["n_val"] == 12
    assert set(splits["test_class_counts"].keys()) == {"yes", "no", "maybe"}


def test_parse_pubmedqa_response_handles_valid_fenced_and_unparseable() -> None:
    valid = (
        '{"final_decision": "maybe", "evidence_context_indices": [1, 0], '
        '"reasoning_brief": "Mixed subgroup effect."}'
    )
    lbl, idxs, brief, err = parse_pubmedqa_response(valid)
    assert lbl == "maybe"
    assert idxs == [0, 1]
    assert brief == "Mixed subgroup effect."
    assert err is None

    fenced = (
        '```json\n{"final_decision": "YES", "evidence_context_indices": ["1"], '
        '"reasoning_brief": "Clear benefit"}\n```'
    )
    lbl2, idxs2, _, err2 = parse_pubmedqa_response(fenced)
    assert lbl2 == "yes"
    assert idxs2 == [1]
    assert err2 is None

    bad_lbl, _, _, bad_err = parse_pubmedqa_response('{"final_decision": "unclear"}')
    assert bad_lbl == UNPARSEABLE_LABEL
    assert bad_err is not None

    empty_lbl, _, _, empty_err = parse_pubmedqa_response("")
    assert empty_lbl == UNPARSEABLE_LABEL
    assert empty_err is not None


def test_compute_pubmedqa_metrics_and_all_aspect_pass() -> None:
    def _rec(pid: str, gold: str, pred: str, grounded: bool = True) -> dict:
        return {
            "pubid": pid,
            "gold_decision": gold,
            "predicted_decision": pred,
            "contexts_grounded": grounded,
        }

    records = [
        _rec("1", "yes", "yes"),
        _rec("2", "yes", "yes"),
        _rec("3", "no", "no"),
        _rec("4", "no", "no"),
        _rec("5", "maybe", "maybe"),
        _rec("6", "maybe", "no"),
    ]
    m = compute_pubmedqa_metrics(records, bootstrap_draws=200, seed=42)
    assert m["unparseable_rate_pct"] == 0.0
    assert m["context_grounding_pct"] == 100.0
    assert m["false_conclusive_yes_pct"] == 0.0
    assert m["guesses_on_maybe_pct"] == 50.0
    assert m["all_aspect_pass"]["all_aspect_pass"] is True

    bad_records = records + [
        {
            "pubid": "7",
            "gold_decision": "yes",
            "predicted_decision": UNPARSEABLE_LABEL,
            "contexts_grounded": False,
        }
    ]
    m_bad = compute_pubmedqa_metrics(bad_records, bootstrap_draws=200, seed=42)
    assert m_bad["all_aspect_pass"]["all_aspect_pass"] is False
    assert "unparseable_rate_pct" in m_bad["all_aspect_pass"]["failed_aspects"]


def test_compare_receipts_paired_and_user_prompt(tmp_path: Path) -> None:
    row = {
        "pubid": "999",
        "question": "Does therapy X reduce relapse?",
        "contexts": ["Cohort background.", "Relapse dropped significantly."],
        "section_labels": ["BACKGROUND", "RESULTS"],
        "final_decision": "yes",
    }
    prompt = build_pubmedqa_user_prompt(row)
    assert "[0] (BACKGROUND)" in prompt
    assert "[1] (RESULTS)" in prompt

    pairs = [
        ("yes", "yes"),
        ("no", "yes"),
        ("maybe", "yes"),
        ("no", "no"),
        ("maybe", "yes"),
        ("yes", "yes"),
    ] * 5
    base = {
        "label": "base",
        "metrics": {"all_aspect_pass": {"all_aspect_pass": False}},
        "records": [
            {"pubid": str(i), "gold_decision": g, "predicted_decision": p}
            for i, (g, p) in enumerate(pairs, start=1)
        ],
    }
    cand = {
        "label": "cand",
        "metrics": {"all_aspect_pass": {"all_aspect_pass": True}},
        "records": [
            {"pubid": str(i), "gold_decision": g, "predicted_decision": g}
            for i, (g, _) in enumerate(pairs, start=1)
        ],
    }
    b_path = tmp_path / "base.json"
    c_path = tmp_path / "cand.json"
    b_path.write_text(json.dumps(base), encoding="utf-8")
    c_path.write_text(json.dumps(cand), encoding="utf-8")

    paired = compare_receipts_paired(b_path, c_path, draws=200, seed=42)
    assert paired["n_paired"] == 30
    assert paired["verdict"] == "CANDIDATE IMPROVED"
    assert paired["macro_f1"]["statistically_significant"] is True
