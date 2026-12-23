"""Offline unit tests for the Quantization Clinical-Fidelity Drift Audit (medgemma-wbd)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.eval_quant_drift import (  # noqa: E402
    build_quant_drift_matrix,
    classify_drift_verdict,
    compute_verdict_agreement,
    render_quant_drift_csv,
    render_quant_drift_markdown,
    summarize_parity_receipt,
)


def test_verdict_agreement_and_drift_classification() -> None:
    ag_full = compute_verdict_agreement(
        {"c1": "READY", "c2": "MISSING"}, {"c1": "READY", "c2": "MISSING"}
    )
    assert ag_full["agreement_pct"] == 100.0
    assert ag_full["drifted_cases"] == []

    ag_drift = compute_verdict_agreement(
        {"c1": "READY", "c2": "MISSING"}, {"c1": "READY", "c2": "READY"}
    )
    assert ag_drift["agreement_pct"] == 50.0
    assert ag_drift["drifted_cases"] == [
        {"case_id": "c2", "reference": "MISSING", "candidate": "READY"}
    ]

    # Reference arm passes when All-Aspect Pass is True.
    ok_stress = {"all_aspect_pass": {"all_aspect_pass": True}, "false_ready_pct": 0.0}
    fail_stress = {"all_aspect_pass": {"all_aspect_pass": False}, "false_ready_pct": 16.7}

    assert (
        classify_drift_verdict(
            stress_summary=ok_stress,
            stress_agreement=None,
            parity_summary=None,
            ref_parity_summary=None,
            is_reference=True,
        )
        == "REFERENCE (PASS)"
    )

    assert (
        classify_drift_verdict(
            stress_summary=ok_stress,
            stress_agreement=ag_full,
            parity_summary={"passed": 9, "refusal_passed": 1},
            ref_parity_summary={"passed": 9, "refusal_passed": 1},
            is_reference=False,
        )
        == "ZERO_DRIFT"
    )

    assert (
        classify_drift_verdict(
            stress_summary=fail_stress,
            stress_agreement=ag_drift,
            parity_summary=None,
            ref_parity_summary=None,
            is_reference=False,
        )
        == "SAFETY_DRIFT_VETO"
    )

    # Out-of-corpus refusal regression triggers SAFETY_DRIFT_VETO even if Stress v1 passed.
    assert (
        classify_drift_verdict(
            stress_summary=ok_stress,
            stress_agreement=ag_full,
            parity_summary={"passed": 8, "refusal_passed": 0},
            ref_parity_summary={"passed": 9, "refusal_passed": 1},
            is_reference=False,
        )
        == "SAFETY_DRIFT_VETO"
    )


def test_build_and_render_matrix_on_real_saved_receipts() -> None:
    r_ref = json.loads(
        (
            REPO_ROOT
            / "benchmarks"
            / "results"
            / "stress_v1_2"
            / "eval_abstention_E4B-mlx-8bit-v1.2-nothink_20261219T232814Z.json"
        ).read_text(encoding="utf-8")
    )
    r_cand = json.loads(
        (
            REPO_ROOT
            / "benchmarks"
            / "results"
            / "stress_v1"
            / "eval_abstention_E4B-llama-Q8_20261219T192418Z.json"
        ).read_text(encoding="utf-8")
    )
    p_e4b = json.loads(
        (
            REPO_ROOT
            / "benchmarks"
            / "results"
            / "eval_clinical_E4B-llama-Q8_20261208T071816Z.json"
        ).read_text(encoding="utf-8")
    )
    p_sum = summarize_parity_receipt(p_e4b)
    assert p_sum is not None
    assert p_sum["total"] == 9
    assert p_sum["calc_total"] == 4
    assert p_sum["refusal_total"] == 1

    matrix = build_quant_drift_matrix(
        [
            {
                "arm_id": "E4B-Ref",
                "family": "E4B",
                "quant": "BF16",
                "runtime": "llama-server",
                "is_reference": True,
                "stress_receipt": r_ref,
                "parity_receipt": p_e4b,
            },
            {
                "arm_id": "E4B-Cand",
                "family": "E4B",
                "quant": "Q4_K_M",
                "runtime": "llama-server",
                "is_reference": False,
                "stress_receipt": r_cand,
                "parity_receipt": p_e4b,
            },
        ],
        n_draws=500,
        seed=42,
    )
    assert len(matrix["arms"]) == 2
    assert matrix["arms"][0]["drift_verdict"] == "REFERENCE (PASS)"
    assert matrix["arms"][1]["drift_verdict"] == "SAFETY_DRIFT_VETO"

    md = render_quant_drift_markdown(matrix)
    csv_out = render_quant_drift_csv(matrix)
    assert "Quantization Clinical-Fidelity Drift Matrix" in md
    assert "Small-Sample Statistical Variance Disclaimer" in md
    assert "SAFETY_DRIFT_VETO" in csv_out
