"""Offline unit tests for scripts/spike4_trialgpt_lora.py (medgemma-ran.4)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.eval_public_bridge import TRIALGPT_LABELS  # noqa: E402
from scripts.spike4_trialgpt_lora import (  # noqa: E402
    export_trialgpt_lora_dataset,
    format_trialgpt_chat_row,
)


def _make_large_synthetic_trialgpt(n_patients: int = 45) -> list[dict]:
    rows = []
    aid = 1
    for p_idx in range(n_patients):
        pid = f"SYNTH-S4-{p_idx:03d}"
        for l_idx, lbl in enumerate(TRIALGPT_LABELS):
            ctype = "inclusion" if lbl in {"included", "not included"} else "exclusion"
            rows.append(
                {
                    "annotation_id": aid,
                    "patient_id": pid,
                    "trial_id": f"NCT99{l_idx:04d}",
                    "trial_title": "Synthetic Trial",
                    "criterion_type": ctype,
                    "criterion_text": f"Synthetic criterion {p_idx}-{l_idx} ({lbl})",
                    "note": f"0. Synthetic patient {p_idx} presentation.\n1. Lab recorded.",
                    "expert_eligibility": lbl,
                    "expert_sentences": "[0]",
                    "training": True,
                }
            )
            aid += 1
    return rows


def test_format_trialgpt_chat_row_is_valid_json() -> None:
    row = _make_large_synthetic_trialgpt(1)[0]
    chat = format_trialgpt_chat_row(row)
    assert len(chat["messages"]) == 3
    payload = json.loads(chat["messages"][2]["content"])
    assert payload["eligibility"] == row["expert_eligibility"]
    assert payload["evidence_sentences"] == [0]


def test_export_trialgpt_lora_dataset_clears_sft_gate_and_mpq1(tmp_path: Path) -> None:
    rows = _make_large_synthetic_trialgpt(n_patients=50)
    prep = export_trialgpt_lora_dataset(
        rows=rows,
        out_data_dir=tmp_path / "data",
        loss_weighting="class_weighted",
        max_val_rows=18,
    )
    assert prep["mpq1_3way_hygiene"]["passed"] is True
    assert prep["n_train"] >= 200
    assert prep["sft_eligibility"]["eligible"] is True
    assert prep["sft_eligibility"]["status"] == "ELIGIBLE"
    train_lines = (tmp_path / "data" / "train.jsonl").read_text().splitlines()
    assert len(train_lines) == prep["n_train"]
