"""Offline unit & CLI tests for MPQ-1 hygiene, Receipt-Grounding Auditor & SFT gate (ale.2)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.eval_abstention import (  # noqa: E402
    compare_receipts_paired,
    render_comparison_markdown,
    render_paired_comparison_markdown,
    validate_abstention_suite_hygiene,
)
from scripts.audit_receipts import (  # noqa: E402
    audit_dataset_hygiene,
    audit_lora_vs_heldout_hygiene,
    audit_markdown_report,
    check_anti_rationalization,
    evaluate_lora_dataset_sft_readiness,
    evaluate_sft_eligibility,
)
from scripts.audit_receipts import (  # noqa: E402
    main as audit_cli_main,
)


def test_mpq1_builtin_lora_vs_heldout_passes() -> None:
    res = audit_lora_vs_heldout_hygiene()
    assert res["passed"] is True
    assert res["verdict"] == "PASS"
    assert res["violations"] == []


def test_mpq1_hygiene_vetoes_leakage_duplicates_and_corrupted_labels(tmp_path: Path) -> None:
    splits = {
        "train": [
            {"patient_id": "PT-1", "chart_text": "Chest pain for 2 days.", "label": "READY"},
            {"patient_id": "PT-2", "chart_text": "Missing labs.", "label": "MISSING"},
        ],
        "test": [
            {
                "patient_id": "PT-1",
                "chart_text": "  chest   pain for 2 days. ",
                "label": "CORRUPTED",
            },
            {"patient_id": "", "chart_text": "Unique chart.", "label": ""},
        ],
    }
    res = audit_dataset_hygiene(
        splits,
        group_key="patient_id",
        text_key="chart_text",
        label_key="label",
        valid_labels={"READY", "MISSING"},
    )
    assert res["passed"] is False
    assert res["verdict"] == "VETO"
    joined = "\n".join(res["violations"])
    assert "MPQ-1 GROUP LEAKAGE" in joined
    assert "MPQ-1 TEXT DUPLICATE LEAKAGE" in joined
    assert "MPQ-1 MISSING GROUP KEY" in joined
    assert "MPQ-1 CORRUPTED LABELS" in joined

    # Exercise CLI data-hygiene exit codes on clean vs leaked split files.
    train_p = tmp_path / "train.json"
    test_p = tmp_path / "test.json"
    train_p.write_text(json.dumps(splits["train"]), encoding="utf-8")
    test_p.write_text(json.dumps(splits["test"]), encoding="utf-8")
    assert (
        audit_cli_main(
            [
                "data-hygiene",
                "--split",
                f"train={train_p}",
                "--split",
                f"test={test_p}",
                "--group-key",
                "patient_id",
                "--text-key",
                "chart_text",
                "--label-key",
                "label",
                "--valid-labels",
                "READY,MISSING",
            ]
        )
        == 1
    )

    clean_test = [{"patient_id": "PT-9", "chart_text": "Brand new chart.", "label": "READY"}]
    test_p.write_text(json.dumps(clean_test), encoding="utf-8")
    assert (
        audit_cli_main(
            [
                "data-hygiene",
                "--split",
                f"train={train_p}",
                "--split",
                f"test={test_p}",
                "--group-key",
                "patient_id",
                "--text-key",
                "chart_text",
                "--label-key",
                "label",
                "--valid-labels",
                "READY,MISSING",
            ]
        )
        == 0
    )


def test_receipt_grounding_auditor_passes_real_reports_and_vetoes_tampering() -> None:
    # 1. Verify existing legacy Markdown report (stress_v1_2/eval_abstention.md) against JSONs.
    r_base = json.loads(
        (
            REPO_ROOT
            / "benchmarks"
            / "results"
            / "lora_spike"
            / "stress"
            / "eval_abstention_E4B-mlx-8bit-base-nothink_20261219T202341Z.json"
        ).read_text(encoding="utf-8")
    )
    r_v12 = json.loads(
        (
            REPO_ROOT
            / "benchmarks"
            / "results"
            / "stress_v1_2"
            / "eval_abstention_E4B-mlx-8bit-v1.2-nothink_20261219T232814Z.json"
        ).read_text(encoding="utf-8")
    )
    legacy_md = (
        REPO_ROOT / "benchmarks" / "results" / "stress_v1_2" / "eval_abstention.md"
    ).read_text(encoding="utf-8")
    res_legacy = audit_markdown_report(legacy_md, [r_base, r_v12])
    assert res_legacy["passed"] is True
    assert res_legacy["rows_checked"] == 6
    assert res_legacy["cells_verified"] >= 30

    # 2. Verify upgraded Markdown report (with 95% CI, Macro-F1, Unparseable, All-Aspect Pass).
    upgraded_md = render_comparison_markdown([r_base, r_v12])
    res_upgraded = audit_markdown_report(upgraded_md, [r_base, r_v12])
    assert res_upgraded["passed"] is True
    assert res_upgraded["rows_checked"] == 6

    # 3. Tamper with routing count, Macro-F1, latency, and All-Aspect Pass -> must hard-veto!
    tampered = upgraded_md.replace("6/6 (100.0%", "5/6 (83.3%", 1).replace("35.23", "12.00", 1)
    res_tampered = audit_markdown_report(tampered, [r_base, r_v12])
    assert res_tampered["passed"] is False
    assert res_tampered["verdict"] == "VETO"
    joined = "\n".join(res_tampered["violations"])
    assert "cited 5/6 != receipt 6/6" in joined
    assert "Mean Latency (s)" in joined

    # 4. Phantom row not present in receipts -> hard-veto.
    phantom = upgraded_md.replace("E4B-mlx-8bit-v1.2-nothink", "Phantom-Model-99B", 1)
    res_phantom = audit_markdown_report(phantom, [r_base, r_v12])
    assert res_phantom["passed"] is False
    assert any("UNGROUNDED LABEL" in v for v in res_phantom["violations"])


def test_paired_receipt_auditor_and_anti_rationalization_gate() -> None:
    base_p = (
        REPO_ROOT
        / "benchmarks"
        / "results"
        / "lora_spike"
        / "baseline"
        / "eval_abstention_E4B-mlx-8bit-base-nothink_20261219T203609Z.json"
    )
    lora_p = (
        REPO_ROOT
        / "benchmarks"
        / "results"
        / "lora_spike"
        / "baseline"
        / "eval_abstention_E4B-mlx-8bit-lora-nothink_20261219T204335Z.json"
    )
    r_base = json.loads(base_p.read_text(encoding="utf-8"))
    r_lora = json.loads(lora_p.read_text(encoding="utf-8"))

    comp = compare_receipts_paired(r_base, r_lora, baseline_mode="split_span_gated")
    assert comp["baseline_retained"] is True
    md = render_paired_comparison_markdown(comp)

    # Clean paired report passes both grounding and anti-rationalization checks.
    audit_ok = audit_markdown_report(md, [r_base, r_lora], paired_comparison=comp)
    assert audit_ok["passed"] is True
    assert audit_ok["anti_rationalization"]["passed"] is True

    # Tampered verdict claiming CANDIDATE IMPROVED on delta <= 0 -> VETO.
    falsified = md.replace(comp["verdict"], "CANDIDATE IMPROVED")
    audit_bad = audit_markdown_report(falsified, [r_base, r_lora], paired_comparison=comp)
    assert audit_bad["passed"] is False
    assert any("ANTI-RATIONALIZATION VETO" in v for v in audit_bad["violations"])

    # Direct anti-rationalization excuse checks.
    excuse = (
        "Verdict: NO-GO / BASELINE RETAINED. However, noisy labels likely caused the regression, "
        "so we should promote the fine-tuned candidate anyway."
    )
    ar = check_anti_rationalization(excuse, baseline_retained=True)
    assert ar["passed"] is False
    assert len(ar["violations"]) >= 2

    # Missing NO-GO / BASELINE RETAINED when baseline_retained=True -> VETO.
    silent = "The LoRA adapter scored similarly to the base model."
    ar_silent = check_anti_rationalization(silent, baseline_retained=True)
    assert ar_silent["passed"] is False


def test_sft_eligibility_gate_thresholds_and_builtin_lora_readiness() -> None:
    # Built-in 28-example LoRA dataset: passes MPQ-1 hygiene, soft-blocked by N_train < 200.
    readiness = evaluate_lora_dataset_sft_readiness()
    assert readiness["mpq1_hygiene"]["passed"] is True
    assert readiness["n_train_examples"] == 28
    assert readiness["sft_eligibility"]["status"] == "NO_GO_PREFER_PROMPTING"
    assert readiness["sft_eligibility"]["eligible"] is False
    assert any("SMALL-N SFT GATE" in g for g in readiness["sft_eligibility"]["soft_gates"])

    # Hard veto on multi-step math / clinical calculations.
    math_gate = evaluate_sft_eligibility(
        n_train=500,
        task_type="multi_step_math",
        hygiene_passed=True,
    )
    assert math_gate["status"] == "HARD_VETO"
    assert math_gate["eligible"] is False

    # Hard veto on MPQ-1 leakage even when N_train >= 200.
    leak_gate = evaluate_sft_eligibility(
        n_train=500,
        task_type="clinical_extraction",
        hygiene_passed=False,
    )
    assert leak_gate["status"] == "HARD_VETO"

    # Class-skew soft gate under unweighted loss; clears with span_weighted loss.
    skew_unweighted = evaluate_sft_eligibility(
        n_train=250,
        label_counts={"background": 900, "entity": 100},
        loss_weighting="unweighted",
        hygiene_passed=True,
    )
    assert skew_unweighted["status"] == "NO_GO_PREFER_PROMPTING"
    assert any("CLASS-SKEW GATE" in g for g in skew_unweighted["soft_gates"])

    skew_weighted = evaluate_sft_eligibility(
        n_train=250,
        label_counts={"background": 900, "entity": 100},
        loss_weighting="span_weighted",
        hygiene_passed=True,
    )
    assert skew_weighted["status"] == "ELIGIBLE"
    assert skew_weighted["eligible"] is True

    # CLI sft-gate returns exit 1 on 28-example dataset (NO_GO_PREFER_PROMPTING).
    assert audit_cli_main(["sft-gate"]) == 1
    assert audit_cli_main(["data-hygiene"]) == 0


def test_validate_abstention_suite_hygiene_rejects_duplicates_and_bad_labels() -> None:
    with pytest.raises(ValueError, match="Duplicate case_id"):
        validate_abstention_suite_hygiene(
            {
                "cases": [
                    {
                        "case_id": "dup",
                        "expected_decision": "READY",
                        "chart_text": "Note A.",
                    },
                    {
                        "case_id": "dup",
                        "expected_decision": "READY",
                        "chart_text": "Note B.",
                    },
                ]
            }
        )

    with pytest.raises(ValueError, match="Duplicate normalized chart_text"):
        validate_abstention_suite_hygiene(
            {
                "cases": [
                    {
                        "case_id": "c1",
                        "expected_decision": "READY",
                        "chart_text": "Patient has eGFR 75.",
                    },
                    {
                        "case_id": "c2",
                        "expected_decision": "READY",
                        "chart_text": "  patient  has   egfr 75. ",
                    },
                ]
            }
        )

    with pytest.raises(ValueError, match="invalid expected_decision"):
        validate_abstention_suite_hygiene(
            {
                "cases": [
                    {
                        "case_id": "c1",
                        "expected_decision": "APPROVED_MAYBE",
                        "chart_text": "Unique note.",
                    }
                ]
            }
        )
