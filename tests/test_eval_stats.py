"""Offline tests for statistical calibration & bootstrap sample prep (medgemma-ale.1)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.eval_abstention import (  # noqa: E402
    DEFAULT_CASES_PATH,
    compare_modes_paired,
    compare_receipts_paired,
    render_comparison_csv,
    render_comparison_markdown,
    render_paired_comparison_markdown,
    rescore_receipt,
)
from benchmarks.eval_stats import (  # noqa: E402
    UNPARSEABLE_LABEL,
    bootstrap_ci,
    build_small_sample_disclaimer,
    check_split_hygiene,
    compute_classification_metrics,
    evaluate_abstention_all_aspect_pass,
    evaluate_all_aspect_pass,
    paired_bootstrap_ci,
    percentile,
    prepare_bootstrap_sample_manifest,
    prepare_grouped_splits,
)


def test_percentile_linear_interpolation() -> None:
    vals = [0.0, 10.0, 20.0, 30.0, 40.0]
    assert percentile(vals, 0.0) == 0.0
    assert percentile(vals, 50.0) == 20.0
    assert percentile(vals, 25.0) == 10.0
    assert percentile(vals, 100.0) == 40.0
    assert percentile([7.5], 97.5) == 7.5


def test_classification_metrics_imbalanced_and_unparseable_sentinel() -> None:
    y_true = ["READY"] * 8 + ["MISSING"] * 2 + ["CONFLICT"] * 2
    # Predicts majority class well, misses one CONFLICT, emits one UNPARSEABLE on MISSING.
    y_pred = (
        ["READY"] * 8
        + ["MISSING", UNPARSEABLE_LABEL]
        + ["CONFLICT", "READY"]
    )
    res = compute_classification_metrics(
        y_true, y_pred, labels=("READY", "MISSING", "CONFLICT")
    )
    assert res["support_total"] == 12
    assert res["unparseable_count"] == 1
    assert res["unparseable_rate_pct"] == round(1 / 12 * 100.0, 1)
    # UNPARSEABLE must count as FN for MISSING (recall = 0.5, NOT dropped to 1.0!)
    assert res["per_class"]["MISSING"]["recall"] == 0.5
    assert res["per_class"]["MISSING"]["precision"] == 1.0
    # Accuracy (10/12 = 0.8333) looks higher than Macro-F1 due to majority skew.
    assert res["accuracy"] == round(10 / 12, 4)
    assert res["macro_f1"] < res["accuracy"]
    assert res["min_class_support"] == 2
    assert set(res["minority_classes"]) == {"CONFLICT", "MISSING"}


def test_bootstrap_ci_determinism_and_none_draw_handling() -> None:
    items = [1, 1, 1, 0, 1, 0, 1, 1, 0, 1]
    ci_a = bootstrap_ci(items, lambda xs: sum(xs) / len(xs), n_draws=2000, seed=42)
    ci_b = bootstrap_ci(items, lambda xs: sum(xs) / len(xs), n_draws=2000, seed=42)
    assert ci_a == ci_b
    assert ci_a["point"] == 0.7
    assert ci_a["ci_low"] < ci_a["point"] < ci_a["ci_high"]
    assert ci_a["valid_draws"] == 2000

    # Handle metric_fn returning None on resamples missing a rare subgroup.
    sparse = [{"rare": True, "ok": True}] + [{"rare": False, "ok": False}] * 9

    def _rare_acc(rows: list[dict[str, bool]]) -> float | None:
        sub = [r for r in rows if r["rare"]]
        if not sub:
            return None
        return sum(1 for r in sub if r["ok"]) / len(sub)

    ci_sparse = bootstrap_ci(sparse, _rare_acc, n_draws=500, seed=7)
    assert ci_sparse["point"] == 1.0
    assert 0 < ci_sparse["valid_draws"] < 500


def test_paired_bootstrap_baseline_retention_and_directionality() -> None:
    # Higher-is-better: candidate clearly improves over baseline (50% -> 95% over 40 items).
    base = [1] * 20 + [0] * 20
    cand = [1] * 38 + [0] * 2
    res_up = paired_bootstrap_ci(
        base,
        cand,
        lambda xs: (sum(xs) / len(xs)) * 100.0,
        higher_is_better=True,
        n_draws=2000,
        seed=42,
        decimals=1,
    )
    assert res_up["delta_point"] == 45.0
    assert res_up["retained_gain"] == 45.0
    assert res_up["baseline_retained"] is False
    assert res_up["statistically_significant"] is True
    assert res_up["delta_ci_low"] > 0.0

    # Baseline retention rule when candidate regresses (higher_is_better=True).
    res_reg = paired_bootstrap_ci(
        cand,
        base,
        lambda xs: (sum(xs) / len(xs)) * 100.0,
        higher_is_better=True,
        n_draws=2000,
        seed=42,
        decimals=1,
    )
    assert res_reg["delta_point"] == -45.0
    assert res_reg["retained_gain"] == 0.0
    assert res_reg["baseline_retained"] is True

    # Lower-is-better (e.g., False-READY rate dropping 40% -> 0%): positive retained gain.
    err_base = [1] * 16 + [0] * 24
    err_cand = [0] * 40
    res_err_drop = paired_bootstrap_ci(
        err_base,
        err_cand,
        lambda xs: (sum(xs) / len(xs)) * 100.0,
        higher_is_better=False,
        n_draws=2000,
        seed=42,
        decimals=1,
    )
    assert res_err_drop["delta_point"] == -40.0
    assert res_err_drop["gain_point"] == 40.0
    assert res_err_drop["retained_gain"] == 40.0
    assert res_err_drop["baseline_retained"] is False
    assert res_err_drop["statistically_significant"] is True


def test_small_sample_variance_disclaimer_thresholds() -> None:
    small_n = build_small_sample_disclaimer(12, {"READY": 3, "MISSING": 6, "CONFLICT": 3})
    assert small_n["triggered"] is True
    assert "N_test=12 < 100" in small_n["disclaimer"]
    assert "minority class count < 30" in small_n["disclaimer"]

    # N_test >= 100, but one minority class < 30 still triggers.
    rare_class = build_small_sample_disclaimer(120, {"READY": 95, "MISSING": 25})
    assert rare_class["triggered"] is True
    assert rare_class["low_support_classes"] == ["MISSING"]

    # Adequately powered test set suppresses disclaimer.
    large_ok = build_small_sample_disclaimer(150, {"READY": 60, "MISSING": 50, "CONFLICT": 40})
    assert large_ok["triggered"] is False
    assert large_ok["disclaimer"] is None


def test_non_compensatory_all_aspect_pass_gate() -> None:
    # Even with 100% routing and 100% span grounding, a single False-READY or UNPARSEABLE fails.
    failing = evaluate_abstention_all_aspect_pass(
        {
            "false_ready_pct": 10.0,
            "guess_on_incomplete_pct": 0.0,
            "routing_accuracy_pct": 95.0,
            "span_grounding_pct": 100.0,
            "unparseable_rate_pct": 0.0,
        },
        mode="split_span_gated",
    )
    assert failing["all_aspect_pass"] is False
    assert failing["failed_aspects"] == ["false_ready_pct"]

    unparseable_fail = evaluate_abstention_all_aspect_pass(
        {
            "false_ready_pct": 0.0,
            "guess_on_incomplete_pct": 0.0,
            "routing_accuracy_pct": 95.0,
            "span_grounding_pct": 100.0,
            "unparseable_rate_pct": 5.0,
        },
        mode="split_span_gated",
    )
    assert unparseable_fail["all_aspect_pass"] is False
    assert unparseable_fail["failed_aspects"] == ["unparseable_rate_pct"]

    passing = evaluate_abstention_all_aspect_pass(
        {
            "false_ready_pct": 0.0,
            "guess_on_incomplete_pct": 0.0,
            "routing_accuracy_pct": 100.0,
            "span_grounding_pct": 100.0,
            "unparseable_rate_pct": 0.0,
        },
        mode="split_span_gated",
    )
    assert passing["all_aspect_pass"] is True
    assert passing["failed_aspects"] == []

    # Optional (non-required) aspect does not veto overall pass.
    custom = evaluate_all_aspect_pass(
        [
            {"name": "safety", "value": 0.0, "op": "<=", "threshold": 0.0, "required": True},
            {"name": "latency", "value": 45.0, "op": "<=", "threshold": 30.0, "required": False},
        ]
    )
    assert custom["all_aspect_pass"] is True


def test_grouped_splits_and_mpq1_hygiene_checks() -> None:
    records = []
    labels = ["READY", "MISSING", "CRITERIA_NOT_MET"]
    for pt_idx in range(15):
        for note_idx in range(3):
            records.append(
                {
                    "record_id": f"pt{pt_idx:02d}_note{note_idx}",
                    "patient_id": f"PT-{pt_idx:02d}",
                    "chart_text": f"Synthetic note {note_idx} for patient PT-{pt_idx:02d}.",
                    "label": labels[(pt_idx + note_idx) % len(labels)],
                }
            )
    # Inject an exact whitespace-variant duplicate text to verify pre-split deduplication.
    records.append(
        {
            "record_id": "dup_record",
            "patient_id": "PT-99",
            "chart_text": "  synthetic   note 0 for patient pt-00. ",
            "label": "READY",
        }
    )

    out = prepare_grouped_splits(
        records,
        group_key="patient_id",
        label_key="label",
        test_fraction=0.2,
        val_fraction=0.2,
        seed=42,
        deduplicate_text_key="chart_text",
        valid_labels=set(labels),
    )
    assert out["dedup_removed"] == 1
    assert out["hygiene"]["ok"] is True
    train_pts = {r["patient_id"] for r in out["train"]}
    val_pts = {r["patient_id"] for r in out["val"]}
    test_pts = {r["patient_id"] for r in out["test"]}
    assert train_pts.isdisjoint(val_pts)
    assert train_pts.isdisjoint(test_pts)
    assert val_pts.isdisjoint(test_pts)
    assert len(out["train"]) + len(out["val"]) + len(out["test"]) == 45

    # Determinism check.
    out2 = prepare_grouped_splits(
        records,
        group_key="patient_id",
        label_key="label",
        test_fraction=0.2,
        val_fraction=0.2,
        seed=42,
        deduplicate_text_key="chart_text",
        valid_labels=set(labels),
    )
    assert [r["record_id"] for r in out["test"]] == [r["record_id"] for r in out2["test"]]

    # Explicitly test check_split_hygiene catching leakage + duplicate text + bad label.
    bad_hygiene = check_split_hygiene(
        {
            "train": [{"patient_id": "PT-01", "chart_text": "Duplicate text.", "label": "READY"}],
            "test": [
                {"patient_id": "PT-01", "chart_text": "duplicate   text.", "label": "GARBAGE"}
            ],
        },
        group_key="patient_id",
        text_key="chart_text",
        label_key="label",
        valid_labels=set(labels),
    )
    assert bad_hygiene["ok"] is False
    assert bad_hygiene["group_overlaps"]["train__vs__test"] == ["PT-01"]
    assert bad_hygiene["duplicate_texts_across_splits"]["train__vs__test"] == 1
    assert len(bad_hygiene["corrupted_labels"]) == 1


def test_prepare_bootstrap_sample_manifest_reproducible_and_group_preserving() -> None:
    records = [
        {
            "id": f"rec_{i:03d}",
            "patient_id": f"PT-{i // 2:02d}",
            "text": f"Unique clinical summary {i}.",
            "label": "YES" if i % 2 == 0 else "NO",
        }
        for i in range(40)
    ]
    m1 = prepare_bootstrap_sample_manifest(
        records,
        id_key="id",
        group_key="patient_id",
        label_key="label",
        sample_size=20,
        seed=42,
        text_key="text",
    )
    m2 = prepare_bootstrap_sample_manifest(
        records,
        id_key="id",
        group_key="patient_id",
        label_key="label",
        sample_size=20,
        seed=42,
        text_key="text",
    )
    assert m1["manifest_sha256"] == m2["manifest_sha256"]
    assert m1["n_records"] == 20
    assert m1["n_groups"] == 10
    assert m1["small_sample_disclaimer"]["triggered"] is True


def test_paired_bootstrap_on_real_saved_receipts() -> None:
    # 1. Intra-receipt architectural rung lift: direct_e2e -> split_span_gated (rescored v1).
    v1_path = sorted(
        (REPO_ROOT / "benchmarks" / "results").glob("eval_abstention_E4B-llama-Q8_*.json")
    )[-1]
    v1_rescored = rescore_receipt(
        json.loads(v1_path.read_text(encoding="utf-8")), Path(DEFAULT_CASES_PATH)
    )
    rung_comp = compare_modes_paired(
        v1_rescored,
        baseline_mode="direct_e2e",
        candidate_mode="split_span_gated",
        n_draws=2000,
        seed=42,
    )
    assert rung_comp["n_pairs"] == 12
    assert rung_comp["candidate_all_aspect_pass"]["all_aspect_pass"] is True
    assert rung_comp["small_sample_disclaimer"]["triggered"] is True
    md = render_paired_comparison_markdown(rung_comp)
    assert "Paired Bootstrap Comparison" in md
    assert "Small-Sample Statistical Variance Disclaimer" in md

    # 2. LoRA spike baseline vs LoRA (28-example SFT) must trigger Baseline Retention.
    lora_base = sorted(
        (REPO_ROOT / "benchmarks" / "results" / "lora_spike" / "baseline").glob(
            "eval_abstention_*base-nothink*.json"
        )
    )
    lora_tuned = sorted(
        (REPO_ROOT / "benchmarks" / "results" / "lora_spike" / "baseline").glob(
            "eval_abstention_*lora-nothink*.json"
        )
    )
    if lora_base and lora_tuned:
        comp_lora = compare_receipts_paired(
            json.loads(lora_base[-1].read_text(encoding="utf-8")),
            json.loads(lora_tuned[-1].read_text(encoding="utf-8")),
            baseline_mode="split_span_gated",
            n_draws=2000,
            seed=42,
        )
        assert comp_lora["baseline_retained"] is True
        assert comp_lora["paired_metrics"]["routing_accuracy_pct"]["retained_gain"] == 0.0
        assert "BASELINE RETAINED" in comp_lora["verdict"]

    # 3. Stress v1 (v1.1 E4B-llama-Q8) -> Stress v1.2 (E4B-mlx-8bit-v1.2-nothink):
    #    All-Aspect Pass transitions FAIL -> PASS.
    s1 = sorted(
        (REPO_ROOT / "benchmarks" / "results" / "stress_v1").glob(
            "eval_abstention_E4B-llama-Q8_*.json"
        )
    )
    s2 = sorted(
        (REPO_ROOT / "benchmarks" / "results" / "stress_v1_2").glob(
            "eval_abstention_E4B-mlx-8bit-v1.2-nothink_*.json"
        )
    )
    if s1 and s2:
        comp_stress = compare_receipts_paired(
            json.loads(s1[-1].read_text(encoding="utf-8")),
            json.loads(s2[-1].read_text(encoding="utf-8")),
            baseline_mode="split_span_gated",
            n_draws=2000,
            seed=42,
        )
        assert comp_stress["baseline_all_aspect_pass"]["all_aspect_pass"] is False
        assert comp_stress["candidate_all_aspect_pass"]["all_aspect_pass"] is True
        assert comp_stress["baseline_retained"] is False
        assert comp_stress["verdict"] == "CANDIDATE IMPROVED"

    # 4. Comparison Markdown & CSV rendering upgrades legacy receipts seamlessly.
    legacy = json.loads(v1_path.read_text(encoding="utf-8"))
    comp_md = render_comparison_markdown([legacy])
    comp_csv = render_comparison_csv([legacy])
    assert "Macro-F1" in comp_md
    assert "All-Aspect Pass" in comp_md
    assert "Small-Sample Statistical Variance Disclaimer" in comp_md
    assert "routing_ci_low_pct" in comp_csv
    assert "all_aspect_pass" in comp_csv


def test_paired_bootstrap_errors_on_disjoint_case_ids() -> None:
    r1 = {"label": "A", "cases": [{"case_id": "c1"}]}
    r2 = {"label": "B", "cases": [{"case_id": "c2"}]}
    with pytest.raises(ValueError, match="no overlapping case_ids"):
        compare_receipts_paired(r1, r2)
