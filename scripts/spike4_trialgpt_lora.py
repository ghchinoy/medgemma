#!/usr/bin/env python3
"""Spike 4 scientific lift proof: Rung 3 prompting vs. Rung 4 fused E4B LoRA (medgemma-ran.4).

Evaluates a strict 3-way MPQ-1 patient-grouped split of Public Domain NIH
`ncbi/TrialGPT-Criterion-Annotations` (N_train=796 >> 200, N_val=48, N_test=92 blind):
  - Arm 1: Base `MedGemma 2 E4B MLX 8-bit` (base system prompt)
  - Arm 2: Base `MedGemma 2 E4B MLX 8-bit` + Spike 2 Arm A (`vertexai/gemini-4-neon`) Rung 3 rules
  - Arm 3: Fused `MedGemma 2 E4B MLX 8-bit + LoRA` (`class_weighted`, `mlx_lm.lora` + `mlx_lm.fuse`)

Enforces:
  - MPQ-1 3-way zero patient overlap (`audit_dataset_hygiene`)
  - Deterministic `evaluate_sft_eligibility` gate (`N_train >= 200`, `class_weighted`)
  - Single-Model-Owner Apple Silicon isolation (only one `mlx_lm` process alive at any moment)
  - 2,000-draw paired bootstrap 95% CIs (`seed=42`), Baseline Retention, and Non-Compensatory
    All-Aspect Pass on the locked blind `N_test=92` split.

Scratch weights live under gitignored `.run/spike4/` and are deleted after evaluation.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.eval_public_bridge import (  # noqa: E402
    DEFAULT_CACHE_PATH,
    SYSTEM_PROMPT,
    build_trialgpt_user_prompt,
    fetch_trialgpt_rows,
    parse_expert_sentences,
)
from scripts.audit_receipts import evaluate_sft_eligibility  # noqa: E402
from scripts.trialgpt_eval_runner import (  # noqa: E402
    compare_receipts_paired,
    evaluate_split,
    prepare_three_way_trialgpt_splits,
)

DEFAULT_MODEL = "nativ-community/medgemma-2-E4B-it-8bit"
DEFAULT_WORK_DIR = REPO_ROOT / ".run" / "spike4"
DEFAULT_RESULTS_DIR = REPO_ROOT / "benchmarks" / "results" / "specializer"
SPIKE2_RECEIPT_PATH = DEFAULT_RESULTS_DIR / "spike2_orchestrator_shootout.json"
MLX_PORT = 8095


def format_trialgpt_chat_row(row: dict[str, Any]) -> dict[str, Any]:
    """Convert one expert-annotated TrialGPT row into a strict chat JSONL SFT record."""
    gold_label = str(row["expert_eligibility"]).strip().lower()
    gold_sents = parse_expert_sentences(row.get("expert_sentences", []))
    sent_desc = (
        f"sentence(s) {', '.join(str(s) for s in gold_sents)}"
        if gold_sents
        else "no directly supporting sentence"
    )
    brief = (
        f"Criterion ({row['criterion_type']}) classified as '{gold_label}' "
        f"based on {sent_desc}."
    )
    assistant_payload = {
        "eligibility": gold_label,
        "evidence_sentences": gold_sents,
        "reasoning_brief": brief,
    }
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_trialgpt_user_prompt(row)},
            {"role": "assistant", "content": json.dumps(assistant_payload, ensure_ascii=False)},
        ]
    }


def export_trialgpt_lora_dataset(
    *,
    rows: list[dict[str, Any]],
    out_data_dir: Path,
    loss_weighting: str = "class_weighted",
    max_val_rows: int = 48,
) -> dict[str, Any]:
    """Build MPQ-1 verified 3-way splits, run sft-gate, and write train.jsonl + valid.jsonl."""
    splits = prepare_three_way_trialgpt_splits(rows, max_val_rows=max_val_rows, seed=42)
    train_rows = splits["train_rows"]
    val_rows = splits["val_rows"]

    class_counts = dict(sorted(Counter(str(r["expert_eligibility"]) for r in train_rows).items()))
    sft_gate = evaluate_sft_eligibility(
        n_train=len(train_rows),
        label_counts=class_counts,
        task_type="clinical_trial_classification",
        loss_weighting=loss_weighting,
        hygiene_passed=bool(splits["mpq1_3way_hygiene"]["passed"]),
    )

    out_data_dir.mkdir(parents=True, exist_ok=True)
    with (out_data_dir / "train.jsonl").open("w", encoding="utf-8") as fh:
        for r in train_rows:
            fh.write(json.dumps(format_trialgpt_chat_row(r), ensure_ascii=False) + "\n")
    with (out_data_dir / "valid.jsonl").open("w", encoding="utf-8") as fh:
        for r in val_rows:
            fh.write(json.dumps(format_trialgpt_chat_row(r), ensure_ascii=False) + "\n")

    return {
        "n_train": len(train_rows),
        "n_val": len(val_rows),
        "n_test": splits["n_test"],
        "train_class_counts": class_counts,
        "val_manifest_sha256": splits["val_manifest_sha256"],
        "test_manifest_sha256": splits["test_manifest_sha256"],
        "mpq1_3way_hygiene": splits["mpq1_3way_hygiene"],
        "sft_eligibility": sft_gate,
        "test_rows": splits["test_rows"],
    }


def _wait_mlx_server(port: int, timeout_s: float = 120.0) -> None:
    url = f"http://127.0.0.1:{port}/v1/models"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        try:
            with opener.open(url, timeout=2.0) as resp:
                if resp.status == 200:
                    return
        except Exception:
            pass
        time.sleep(1.0)
    raise TimeoutError(f"mlx_lm.server not ready on :{port} after {timeout_s}s")


def eval_mlx_model_blind(
    *,
    model_ref: str,
    label: str,
    test_rows: list[dict[str, Any]],
    boundary_rules: str,
    out_json: Path,
    log_path: Path,
    port: int = MLX_PORT,
) -> dict[str, Any]:
    """Serve an MLX model (base or fused) strictly single-model-owner, evaluate N_test=92, stop."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_fh = log_path.open("w", encoding="utf-8")
    cmd = [
        "mlx_lm.server",
        "--model",
        model_ref,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--chat-template-args",
        '{"enable_thinking": false}',
    ]
    proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT)
    try:
        _wait_mlx_server(port)
        receipt = evaluate_split(
            rows=test_rows,
            split_name="test",
            base_url=f"http://127.0.0.1:{port}/v1",
            model=model_ref,
            label=label,
            system_prompt=SYSTEM_PROMPT,
            boundary_rules=boundary_rules,
            max_tokens=512,
            no_thinking=True,
        )
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        return receipt
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        log_fh.close()
        time.sleep(2.5)


def _summarize_arm(receipt: dict[str, Any], arm_name: str, rung: str) -> dict[str, Any]:
    m = receipt["metrics"]
    pc = m["classification"]["per_class"]
    return {
        "arm": arm_name,
        "rung": rung,
        "label": receipt["label"],
        "n_test": m["n_test"],
        "exact_accuracy_pct": m["accuracy_pct"],
        "macro_f1": m["macro_f1"],
        "not_applicable_f1": pc["not applicable"]["f1"],
        "not_enough_info_f1": pc["not enough information"]["f1"],
        "not_excluded_f1": pc["not excluded"]["f1"],
        "excluded_f1": pc["excluded"]["f1"],
        "included_f1": pc["included"]["f1"],
        "not_included_f1": pc["not included"]["f1"],
        "false_eligible_pct": m["false_eligible_pct"],
        "guess_on_incomplete_pct": m["guess_on_incomplete_pct"],
        "unparseable_rate_pct": m["unparseable_rate_pct"],
        "sentence_grounding_pct": m["sentence_grounding_pct"],
        "mean_sentence_f1": m["mean_sentence_f1"],
        "all_aspect_pass": bool(m["all_aspect_pass"]["all_aspect_pass"]),
        "failed_aspects": m["all_aspect_pass"]["failed_aspects"],
        "wall_s": receipt["wall_s"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Spike 4 scientific lift proof: Rung 3 prompting vs Rung 4 fused E4B LoRA."
    )
    parser.add_argument("--cache-path", default=str(DEFAULT_CACHE_PATH))
    parser.add_argument("--work-dir", default=str(DEFAULT_WORK_DIR))
    parser.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--num-layers", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-seq-length", type=int, default=1536)
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--loss-weighting", default="class_weighted")
    parser.add_argument("--keep-fused-weights", action="store_true")
    parser.add_argument("--export-only", action="store_true")
    args = parser.parse_args()

    work_dir = Path(args.work_dir)
    data_dir = work_dir / "data"
    job_dir = work_dir / "lora_job"
    fused_dir = work_dir / "fused_e4b_trialgpt"
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    rows = fetch_trialgpt_rows(Path(args.cache_path))
    prep = export_trialgpt_lora_dataset(
        rows=rows,
        out_data_dir=data_dir,
        loss_weighting=args.loss_weighting,
    )
    sft_gate = prep["sft_eligibility"]
    print(
        f"[Spike 4] MPQ-1 3-way PASS | n_train={prep['n_train']} n_val={prep['n_val']} "
        f"n_test={prep['n_test']} | sft_gate={sft_gate['status']} eligible={sft_gate['eligible']}",
        flush=True,
    )
    if not sft_gate["eligible"]:
        raise RuntimeError(f"SFT Eligibility Gate blocked Spike 4 training: {sft_gate}")
    if args.export_only:
        return 0

    # Load Spike 2 Arm A (gemini-4-neon) Rung 3 boundary rules for apples-to-apples MLX eval.
    spike2 = json.loads(SPIKE2_RECEIPT_PATH.read_text(encoding="utf-8"))
    rung3_rules = spike2["arms"]["arm_a_vertexai_neon_helium"]["winning_boundary_rules"]

    test_rows = prep["test_rows"]

    # ---- Arm 1: Base MLX E4B (Rung 1 base prompt) ----
    print("\n=== Arm 1: Base MLX E4B 8-bit (Base Prompt, Blind N_test=92) ===", flush=True)
    base_json = work_dir / "test_mlx_base.json"
    r_base = eval_mlx_model_blind(
        model_ref=args.model,
        label="E4B-mlx-8bit-base-blind92",
        test_rows=test_rows,
        boundary_rules="",
        out_json=base_json,
        log_path=work_dir / "server_base.log",
    )

    # ---- Arm 2: Base MLX E4B + Rung 3 (`gemini-4-neon`) Boundary Rules ----
    print(
        "\n=== Arm 2: Base MLX E4B 8-bit + Rung 3 gemini-4-neon Rules (Blind N_test=92) ===",
        flush=True,
    )
    rung3_json = work_dir / "test_mlx_rung3_neon.json"
    r_rung3 = eval_mlx_model_blind(
        model_ref=args.model,
        label="E4B-mlx-8bit-rung3-neon-blind92",
        test_rows=test_rows,
        boundary_rules=rung3_rules,
        out_json=rung3_json,
        log_path=work_dir / "server_rung3.log",
    )

    # ---- Arm 3: Train class_weighted LoRA via scripts/mlx_lora_worker.py + mlx_lm.fuse ----
    print(
        f"\n=== Arm 3: Training class_weighted E4B LoRA (iters={args.iters}, "
        f"layers={args.num_layers}, lr={args.lr}, seq={args.max_seq_length}) ===",
        flush=True,
    )
    env = os.environ.copy()
    env["HF_HUB_DISABLE_XET"] = "1"
    env["NO_PROXY"] = "127.0.0.1,localhost"
    subprocess.run(
        [
            "uv",
            "run",
            "python",
            "scripts/mlx_lora_worker.py",
            "train",
            "--job-id",
            "spike4_trialgpt_e4b_lora",
            "--job-dir",
            str(job_dir),
            "--model",
            args.model,
            "--data-dir",
            str(data_dir),
            "--iters",
            str(args.iters),
            "--num-layers",
            str(args.num_layers),
            "--lr",
            str(args.lr),
            "--max-seq-length",
            str(args.max_seq_length),
            "--save-every",
            str(args.save_every),
            "--val-batches",
            "8",
            "--loss-weighting",
            args.loss_weighting,
            "--label-key",
            "eligibility",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        check=True,
    )
    train_status = json.loads((job_dir / "status.json").read_text(encoding="utf-8"))

    print("\n=== Fusing Trained E4B LoRA Adapter via mlx_lm.fuse ===", flush=True)
    if fused_dir.exists():
        shutil.rmtree(fused_dir)
    subprocess.run(
        [
            "uv",
            "run",
            "python",
            "scripts/mlx_lora_worker.py",
            "fuse",
            "--job-id",
            "spike4_trialgpt_e4b_lora",
            "--job-dir",
            str(job_dir),
            "--model",
            args.model,
            "--adapter-dir",
            str(job_dir / "adapters"),
            "--save-path",
            str(fused_dir),
        ],
        cwd=str(REPO_ROOT),
        env=env,
        check=True,
    )
    fuse_status = json.loads((job_dir / "fuse_status.json").read_text(encoding="utf-8"))

    print("\n=== Evaluating Fused Rung 4 E4B LoRA on Blind N_test=92 ===", flush=True)
    rung4_json = work_dir / "test_mlx_rung4_lora_fused.json"
    r_rung4 = eval_mlx_model_blind(
        model_ref=str(fused_dir),
        label="E4B-mlx-8bit-rung4-lora-fused-blind92",
        test_rows=test_rows,
        boundary_rules="",
        out_json=rung4_json,
        log_path=work_dir / "server_rung4.log",
    )

    # Clean up multi-GB fused weights right after blind test evaluation (scratch model hygiene)
    if not args.keep_fused_weights and fused_dir.exists():
        shutil.rmtree(fused_dir)

    pair_r3_vs_base = compare_receipts_paired(base_json, rung3_json)
    pair_r4_vs_base = compare_receipts_paired(base_json, rung4_json)
    pair_r4_vs_r3 = compare_receipts_paired(rung3_json, rung4_json)

    arm_rows = [
        _summarize_arm(r_base, "mlx_e4b_base", "rung_1_base"),
        _summarize_arm(r_rung3, "mlx_e4b_rung3_neon", "rung_3_prompt"),
        _summarize_arm(r_rung4, "mlx_e4b_rung4_lora_fused", "rung_4_lora_fused"),
    ]

    # Sanitize paths before committing receipt
    for blob in (train_status, fuse_status):
        for k in list(blob.keys()):
            if isinstance(blob[k], str) and str(REPO_ROOT) in blob[k]:
                blob[k] = blob[k].replace(str(REPO_ROOT) + "/", "")

    final_receipt = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "spike": "medgemma-ran.4",
        "dataset": "ncbi/TrialGPT-Criterion-Annotations",
        "license": "Public Domain (US Government Work — NCBI / NIH)",
        "base_model": args.model,
        "split_metadata": {
            "n_train": prep["n_train"],
            "n_val": prep["n_val"],
            "n_test": prep["n_test"],
            "train_class_counts": prep["train_class_counts"],
            "val_manifest_sha256": prep["val_manifest_sha256"],
            "test_manifest_sha256": prep["test_manifest_sha256"],
            "mpq1_3way_passed": prep["mpq1_3way_hygiene"]["passed"],
        },
        "sft_eligibility": sft_gate,
        "training_telemetry": {
            "iters": train_status.get("iters"),
            "num_layers": train_status.get("num_layers"),
            "learning_rate": train_status.get("learning_rate"),
            "max_seq_length": train_status.get("max_seq_length"),
            "loss_weighting": train_status.get("loss_weighting"),
            "weighting_manifest": train_status.get("weighting_manifest"),
            "peak_mem_gb": train_status.get("peak_mem_gb"),
            "wall_s": train_status.get("wall_s"),
            "initial_train_loss": train_status.get("initial_train_loss"),
            "final_train_loss": train_status.get("final_train_loss"),
            "initial_val_loss": train_status.get("initial_val_loss"),
            "final_val_loss": train_status.get("final_val_loss"),
            "memory_pressure_start_pct": train_status.get("memory_pressure_start_pct"),
            "memory_pressure_min_pct": train_status.get("memory_pressure_min_pct"),
            "memory_pressure_end_pct": train_status.get("memory_pressure_end_pct"),
            "nan_or_zero_tokens_detected": train_status.get("nan_or_zero_tokens_detected"),
            "fuse_status": fuse_status.get("status"),
            "fuse_wall_s": fuse_status.get("wall_s"),
        },
        "arms": arm_rows,
        "paired_blind_test_92": {
            "rung3_vs_base": pair_r3_vs_base,
            "rung4_lora_vs_base": pair_r4_vs_base,
            "rung4_lora_vs_rung3": pair_r4_vs_r3,
        },
    }

    out_json = results_dir / "spike4_lift_proof.json"
    out_json.write_text(json.dumps(final_receipt, indent=2) + "\n", encoding="utf-8")

    out_csv = results_dir / "spike4_lift_proof.csv"
    fieldnames = [k for k in arm_rows[0].keys() if k != "failed_aspects"] + ["failed_aspects"]
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in arm_rows:
            rr = dict(r)
            rr["failed_aspects"] = ";".join(rr["failed_aspects"])
            w.writerow(rr)

    print("\n=== SPIKE 4 SUMMARY ===", flush=True)
    print(json.dumps({"arms": arm_rows, "paired": final_receipt["paired_blind_test_92"]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
