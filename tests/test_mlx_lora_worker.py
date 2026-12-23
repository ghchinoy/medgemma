"""Offline unit tests for scripts/mlx_lora_worker.py (medgemma-ran.3)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.mlx_lora_worker import (  # noqa: E402
    find_latest_checkpoint,
    parse_mlx_lora_log,
    prepare_weighted_train_jsonl,
)


def _write_skewed_jsonl(data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    # 85% majority ("not_applicable"), 15% minority ("included", "excluded") -> triggers >=80% skew
    for i in range(17):
        rows.append(
            {
                "messages": [
                    {"role": "user", "content": f"Synthetic chart {i}"},
                    {"role": "assistant", "content": json.dumps({"label": "not_applicable"})},
                ]
            }
        )
    for i in range(2):
        rows.append(
            {
                "messages": [
                    {"role": "user", "content": f"Synthetic included chart {i}"},
                    {"role": "assistant", "content": json.dumps({"label": "included"})},
                ]
            }
        )
    rows.append(
        {
            "messages": [
                {"role": "user", "content": "Synthetic excluded chart 0"},
                {"role": "assistant", "content": json.dumps({"label": "excluded"})},
            ]
        }
    )
    (data_dir / "train.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    (data_dir / "valid.jsonl").write_text(json.dumps(rows[0]) + "\n", encoding="utf-8")


def test_class_weighted_oversampling_reduces_severe_skew_deterministically(tmp_path: Path) -> None:
    src = tmp_path / "src_data"
    _write_skewed_jsonl(src)

    out_unweighted = tmp_path / "out_unweighted"
    m_unw = prepare_weighted_train_jsonl(
        src_data_dir=src,
        out_data_dir=out_unweighted,
        loss_weighting="unweighted",
        seed=42,
    )
    assert m_unw["oversampling_applied"] is False
    assert m_unw["majority_ratio_before"] == 0.85
    assert m_unw["majority_ratio_after"] == 0.85

    out_w1 = tmp_path / "out_w1"
    out_w2 = tmp_path / "out_w2"
    m_w1 = prepare_weighted_train_jsonl(
        src_data_dir=src,
        out_data_dir=out_w1,
        loss_weighting="class_weighted",
        seed=42,
    )
    m_w2 = prepare_weighted_train_jsonl(
        src_data_dir=src,
        out_data_dir=out_w2,
        loss_weighting="class_weighted",
        seed=42,
    )
    assert m_w1 == m_w2
    assert m_w1["oversampling_applied"] is True
    assert m_w1["majority_ratio_before"] == 0.85
    assert m_w1["majority_ratio_after"] < 0.70
    assert m_w1["n_train_after"] > m_w1["n_train_before"]
    # Exact byte-for-byte determinism with same seed and unmodified valid.jsonl
    assert (out_w1 / "train.jsonl").read_text() == (out_w2 / "train.jsonl").read_text()
    assert (out_w1 / "valid.jsonl").read_text() == (src / "valid.jsonl").read_text()


def test_dry_run_train_and_fuse_cli_and_checkpoint_discovery(tmp_path: Path) -> None:
    src = tmp_path / "src_data"
    _write_skewed_jsonl(src)
    job_dir = tmp_path / "job_dry"
    adapter_dir = job_dir / "adapters"
    fused_dir = tmp_path / "fused_model"

    proc_train = subprocess.run(
        [
            sys.executable,
            "scripts/mlx_lora_worker.py",
            "train",
            "--job-id",
            "dry_train_1",
            "--job-dir",
            str(job_dir),
            "--model",
            "nativ-community/medgemma-2-E4B-it-8bit",
            "--data-dir",
            str(src),
            "--adapter-dir",
            str(adapter_dir),
            "--iters",
            "4",
            "--loss-weighting",
            "class_weighted",
            "--dry-run",
            "--dry-run-sleep",
            "0.01",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    status = json.loads(proc_train.stdout)
    assert status["status"] == "COMPLETED"
    assert status["peak_mem_gb"] == 1.32
    assert status["weighting_manifest"]["oversampling_applied"] is True
    assert find_latest_checkpoint(adapter_dir) is not None

    proc_fuse = subprocess.run(
        [
            sys.executable,
            "scripts/mlx_lora_worker.py",
            "fuse",
            "--job-id",
            "dry_fuse_1",
            "--job-dir",
            str(job_dir),
            "--model",
            "nativ-community/medgemma-2-E4B-it-8bit",
            "--adapter-dir",
            str(adapter_dir),
            "--save-path",
            str(fused_dir),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    fuse_res = json.loads(proc_fuse.stdout)
    assert fuse_res["status"] == "FUSED"
    assert (fused_dir / "config.json").exists()

    parsed = parse_mlx_lora_log(
        "Iter 1: Train loss 0.500, Peak mem 11.31 GB\nIter 2: Val loss 0.310"
    )
    assert parsed["peak_mem_gb"] == 11.31
    assert parsed["initial_train_loss"] == 0.5
    assert parsed["final_val_loss"] == 0.31
    assert parsed["nan_or_zero_tokens_detected"] is False

    parsed_nan = parse_mlx_lora_log(
        "Iter 2: Train loss nan, Trained Tokens 0, Peak mem 10.942 GB"
    )
    assert parsed_nan["nan_or_zero_tokens_detected"] is True
