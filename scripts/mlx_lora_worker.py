#!/usr/bin/env python3
"""Async-friendly Apple Silicon MLX LoRA training & fusion worker (medgemma-ran.3).

Invoked by the Genkit Go Specializer (`examples/genkit-go-specializer/`) to run
long-running `mlx_lm.lora` training and `mlx_lm.fuse` jobs outside HTTP/Dev-UI
request timeouts with:
  - Durable atomic `status.json` updates & checkpoint discovery (`--save-every`,
    `--resume-adapter-file`) for crash/interruption recovery.
  - Deterministic minority-class oversampling (`--loss-weighting class_weighted`)
    strictly inside `train.jsonl` after MPQ-1 splitting to mitigate >=80% majority
    skew on 4B models (`arXiv:2612.25603v2`).
  - Optional `--dry-run` mode for fast offline Go/Python CI verification without
    loading multi-GB model weights.

Zero real PHI; model weights and adapters must remain outside git under `.run/`.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def parse_memory_pressure_free_pct() -> int | None:
    """Return macOS `memory_pressure -Q` free percentage if available."""
    try:
        proc = subprocess.run(
            ["memory_pressure", "-Q"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        m = re.search(r"free percentage:\s*(\d+)%", proc.stdout + "\n" + proc.stderr, re.I)
        if m:
            return int(m.group(1))
    except Exception:
        pass
    return None


def parse_mlx_lora_log(text: str) -> dict[str, Any]:
    peak_mems = [float(m) for m in re.findall(r"Peak mem\s+([0-9.]+)\s+GB", text)]
    train_losses = [
        (int(it), float(loss))
        for it, loss in re.findall(r"Iter\s+(\d+):\s+Train loss\s+([0-9.]+)", text)
    ]
    val_losses = [
        (int(it), float(loss))
        for it, loss in re.findall(r"Iter\s+(\d+):\s+Val loss\s+([0-9.]+)", text)
    ]
    nan_detected = bool(
        re.search(r"(?:Train|Val) loss\s+nan\b|Trained Tokens\s+0\b", text, re.I)
    )
    return {
        "peak_mem_gb": max(peak_mems) if peak_mems else None,
        "initial_train_loss": train_losses[0][1] if train_losses else None,
        "final_train_loss": train_losses[-1][1] if train_losses else None,
        "initial_val_loss": val_losses[0][1] if val_losses else None,
        "final_val_loss": val_losses[-1][1] if val_losses else None,
        "train_loss_points": len(train_losses),
        "val_loss_points": len(val_losses),
        "nan_or_zero_tokens_detected": nan_detected,
    }


def _extract_row_label(row: dict[str, Any], label_key: str) -> str:
    if label_key in row and row[label_key] is not None:
        return str(row[label_key]).strip()
    msgs = row.get("messages")
    if isinstance(msgs, list):
        for msg in reversed(msgs):
            if isinstance(msg, dict) and msg.get("role") == "assistant":
                content = str(msg.get("content", "")).strip()
                try:
                    parsed = json.loads(content)
                    if isinstance(parsed, dict):
                        if label_key in parsed:
                            return str(parsed[label_key]).strip()
                        if "label" in parsed:
                            return str(parsed["label"]).strip()
                        if "decision" in parsed:
                            return str(parsed["decision"]).strip()
                        if isinstance(parsed.get("facts"), list) and parsed["facts"]:
                            statuses = sorted(
                                {str(f.get("status", "unknown")) for f in parsed["facts"]}
                            )
                            return "+".join(statuses)
                except json.JSONDecodeError:
                    pass
                return content[:48] or "unknown"
    return "unknown"


def prepare_weighted_train_jsonl(
    *,
    src_data_dir: Path,
    out_data_dir: Path,
    loss_weighting: str = "unweighted",
    label_key: str = "label",
    seed: int = 42,
    max_oversample_factor: int = 4,
) -> dict[str, Any]:
    """Prepare training data directory, applying deterministic minority oversampling when requested.

    Only `train.jsonl` is resampled; `valid.jsonl` and `test.jsonl` (if present) are copied
    verbatim without modification to preserve clean evaluation distributions.
    """
    train_src = src_data_dir / "train.jsonl"
    if not train_src.exists():
        raise FileNotFoundError(f"Expected train.jsonl under {src_data_dir}")

    raw_lines = [
        line.strip()
        for line in train_src.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rows = [json.loads(line) for line in raw_lines]
    labels = [_extract_row_label(r, label_key) for r in rows]
    before_counts = dict(sorted(Counter(labels).items()))
    total_before = len(rows)
    majority_ratio_before = (
        round(max(before_counts.values()) / total_before, 4) if total_before else 0.0
    )

    out_data_dir.mkdir(parents=True, exist_ok=True)
    for aux_name in ("valid.jsonl", "test.jsonl"):
        aux_src = src_data_dir / aux_name
        if aux_src.exists():
            (out_data_dir / aux_name).write_text(
                aux_src.read_text(encoding="utf-8"), encoding="utf-8"
            )

    if loss_weighting == "unweighted" or len(before_counts) <= 1:
        out_rows = list(rows)
        applied = False
    elif loss_weighting in {"class_weighted", "span_weighted"}:
        rng = random.Random(seed)
        grouped: dict[str, list[dict[str, Any]]] = {}
        for row, lbl in zip(rows, labels, strict=True):
            grouped.setdefault(lbl, []).append(row)
        max_count = max(len(v) for v in grouped.values())
        # Cap target per minority class to avoid extreme memorization while breaking >=80% skew.
        out_rows = []
        for lbl in sorted(grouped.keys()):
            bucket = grouped[lbl]
            target = min(max_count, len(bucket) * max_oversample_factor)
            out_rows.extend(bucket)
            extra = target - len(bucket)
            if extra > 0:
                for _ in range(extra):
                    out_rows.append(rng.choice(bucket))
        rng.shuffle(out_rows)
        applied = True
    else:
        raise ValueError(
            f"Unsupported loss_weighting {loss_weighting!r} "
            "(allowed: unweighted, class_weighted, span_weighted)"
        )

    after_labels = [_extract_row_label(r, label_key) for r in out_rows]
    after_counts = dict(sorted(Counter(after_labels).items()))
    total_after = len(out_rows)
    majority_ratio_after = (
        round(max(after_counts.values()) / total_after, 4) if total_after else 0.0
    )

    with (out_data_dir / "train.jsonl").open("w", encoding="utf-8") as fh:
        for row in out_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    manifest = {
        "loss_weighting": loss_weighting,
        "oversampling_applied": applied,
        "seed": seed,
        "max_oversample_factor": max_oversample_factor,
        "n_train_before": total_before,
        "n_train_after": total_after,
        "majority_ratio_before": majority_ratio_before,
        "majority_ratio_after": majority_ratio_after,
        "class_counts_before": before_counts,
        "class_counts_after": after_counts,
    }
    write_json_atomic(out_data_dir / "weighting_manifest.json", manifest)
    return manifest


def find_latest_checkpoint(adapter_dir: Path) -> str | None:
    if not adapter_dir.exists():
        return None
    candidates = sorted(adapter_dir.glob("*_adapters.safetensors"))
    if candidates:
        return str(candidates[-1])
    final_file = adapter_dir / "adapters.safetensors"
    if final_file.exists():
        return str(final_file)
    return None


def cmd_train(args: argparse.Namespace) -> int:
    job_dir = Path(args.job_dir)
    job_dir.mkdir(parents=True, exist_ok=True)
    status_path = job_dir / "status.json"
    log_path = job_dir / "train.log"
    adapter_dir = Path(args.adapter_dir) if args.adapter_dir else job_dir / "adapters"
    adapter_dir.mkdir(parents=True, exist_ok=True)

    started_at = utc_now_iso()
    t0 = time.monotonic()
    mp_start = parse_memory_pressure_free_pct()

    prepared_data_dir = job_dir / "prepared_data"
    weighting_manifest = prepare_weighted_train_jsonl(
        src_data_dir=Path(args.data_dir),
        out_data_dir=prepared_data_dir,
        loss_weighting=args.loss_weighting,
        label_key=args.label_key,
        seed=args.seed,
    )

    status: dict[str, Any] = {
        "job_id": args.job_id,
        "mode": "train",
        "status": "RUNNING",
        "pid": os.getpid(),
        "model": args.model,
        "adapter_dir": str(adapter_dir),
        "data_dir": str(prepared_data_dir),
        "loss_weighting": args.loss_weighting,
        "weighting_manifest": weighting_manifest,
        "iters": args.iters,
        "num_layers": args.num_layers,
        "learning_rate": args.lr,
        "max_seq_length": args.max_seq_length,
        "save_every": args.save_every,
        "resumed_from": args.resume_adapter_file or None,
        "last_checkpoint_path": find_latest_checkpoint(adapter_dir),
        "memory_pressure_start_pct": mp_start,
        "memory_pressure_min_pct": mp_start,
        "started_at": started_at,
        "updated_at": started_at,
        "dry_run": bool(args.dry_run),
    }
    write_json_atomic(status_path, status)

    if args.dry_run:
        # Deterministic offline simulation supporting checkpoint creation & resume checks.
        time.sleep(max(0.0, args.dry_run_sleep))
        ckpt = adapter_dir / f"{args.iters:07d}_adapters.safetensors"
        ckpt.write_text("DRY_RUN_CHECKPOINT_PLACEHOLDER\n", encoding="utf-8")
        (adapter_dir / "adapters.safetensors").write_text(
            "DRY_RUN_FINAL_ADAPTER_PLACEHOLDER\n", encoding="utf-8"
        )
        (adapter_dir / "adapter_config.json").write_text(
            json.dumps({"fine_tune_type": "lora", "num_layers": args.num_layers}, indent=2) + "\n",
            encoding="utf-8",
        )
        sim_log = (
            f"Iter 1: Train loss 0.420, Learning Rate {args.lr:.2e}, Peak mem 1.25 GB\n"
            f"Iter {args.iters}: Val loss 0.210, Peak mem 1.32 GB\n"
            f"Iter {args.iters}: Train loss 0.180, Peak mem 1.32 GB\n"
            f"Saved final weights to {adapter_dir}/adapters.safetensors.\n"
        )
        log_path.write_text(sim_log, encoding="utf-8")
        parsed = parse_mlx_lora_log(sim_log)
        mp_end = parse_memory_pressure_free_pct()
        status.update(
            {
                "status": "COMPLETED",
                "returncode": 0,
                "wall_s": round(time.monotonic() - t0, 3),
                "last_checkpoint_path": str(ckpt),
                "memory_pressure_end_pct": mp_end,
                "memory_pressure_min_pct": (
                    min(x for x in (mp_start, mp_end) if x is not None)
                    if any(x is not None for x in (mp_start, mp_end))
                    else None
                ),
                **parsed,
                "finished_at": utc_now_iso(),
                "updated_at": utc_now_iso(),
            }
        )
        write_json_atomic(status_path, status)
        print(json.dumps(status, indent=2))
        return 0

    cmd = [
        "mlx_lm.lora",
        "--model",
        args.model,
        "--train",
        "--data",
        str(prepared_data_dir),
        "--fine-tune-type",
        "lora",
        "--mask-prompt",
        "--grad-checkpoint",
        "--num-layers",
        str(args.num_layers),
        "--batch-size",
        "1",
        "--iters",
        str(args.iters),
        "--steps-per-report",
        str(max(1, min(10, args.iters))),
        "--steps-per-eval",
        str(max(1, min(20, args.iters))),
        "--save-every",
        str(max(1, args.save_every)),
        "--val-batches",
        str(args.val_batches),
        "--learning-rate",
        str(args.lr),
        "--max-seq-length",
        str(args.max_seq_length),
        "--adapter-path",
        str(adapter_dir),
        "--seed",
        str(args.seed),
    ]
    if args.resume_adapter_file:
        cmd.extend(["--resume-adapter-file", args.resume_adapter_file])

    mp_min = mp_start
    with log_path.open("w", encoding="utf-8") as log_fh:
        proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT)
        try:
            while proc.poll() is None:
                cur_mp = parse_memory_pressure_free_pct()
                if cur_mp is not None:
                    mp_min = cur_mp if mp_min is None else min(mp_min, cur_mp)
                status["memory_pressure_min_pct"] = mp_min
                status["last_checkpoint_path"] = find_latest_checkpoint(adapter_dir)
                status["updated_at"] = utc_now_iso()
                write_json_atomic(status_path, status)
                time.sleep(2.0)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)

    combined = log_path.read_text(encoding="utf-8", errors="replace")
    parsed = parse_mlx_lora_log(combined)
    mp_end = parse_memory_pressure_free_pct()
    if mp_end is not None:
        mp_min = mp_end if mp_min is None else min(mp_min, mp_end)

    nan_fail = bool(parsed.get("nan_or_zero_tokens_detected"))
    returncode = proc.returncode if not nan_fail else (proc.returncode or 2)
    final_status = "COMPLETED" if returncode == 0 else "FAILED"
    failure_reason = (
        "NaN loss or Trained Tokens 0 detected (likely --mask-prompt truncated assistant "
        "completion at --max-seq-length; raise --max-seq-length above max prompt+completion)."
        if nan_fail
        else None
    )
    status.update(
        {
            "status": final_status,
            "returncode": returncode,
            "failure_reason": failure_reason,
            "wall_s": round(time.monotonic() - t0, 2),
            "last_checkpoint_path": find_latest_checkpoint(adapter_dir),
            "memory_pressure_end_pct": mp_end,
            "memory_pressure_min_pct": mp_min,
            **parsed,
            "log_tail": "\n".join(combined.strip().splitlines()[-15:]),
            "finished_at": utc_now_iso(),
            "updated_at": utc_now_iso(),
        }
    )
    write_json_atomic(status_path, status)
    print(json.dumps(status, indent=2))
    return returncode


def cmd_fuse(args: argparse.Namespace) -> int:
    job_dir = Path(args.job_dir)
    job_dir.mkdir(parents=True, exist_ok=True)
    fuse_status_path = job_dir / "fuse_status.json"
    save_path = Path(args.save_path)
    t0 = time.monotonic()

    result: dict[str, Any] = {
        "job_id": args.job_id,
        "mode": "fuse",
        "model": args.model,
        "adapter_dir": str(args.adapter_dir),
        "save_path": str(save_path),
        "dry_run": bool(args.dry_run),
        "started_at": utc_now_iso(),
    }

    if args.dry_run:
        save_path.mkdir(parents=True, exist_ok=True)
        (save_path / "config.json").write_text(
            json.dumps({"fused_from": args.model, "dry_run": True}, indent=2) + "\n",
            encoding="utf-8",
        )
        result.update(
            {
                "status": "FUSED",
                "returncode": 0,
                "wall_s": round(time.monotonic() - t0, 3),
                "finished_at": utc_now_iso(),
            }
        )
        write_json_atomic(fuse_status_path, result)
        print(json.dumps(result, indent=2))
        return 0

    cmd = [
        "mlx_lm.fuse",
        "--model",
        args.model,
        "--adapter-path",
        str(args.adapter_dir),
        "--save-path",
        str(save_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    result.update(
        {
            "status": "FUSED" if proc.returncode == 0 else "FAILED",
            "returncode": proc.returncode,
            "wall_s": round(time.monotonic() - t0, 2),
            "log_tail": "\n".join(combined.strip().splitlines()[-10:]),
            "finished_at": utc_now_iso(),
        }
    )
    write_json_atomic(fuse_status_path, result)
    print(json.dumps(result, indent=2))
    return proc.returncode


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Async Apple Silicon MLX LoRA training & fusion worker (medgemma-ran.3)."
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_train = sub.add_parser("train", help="Run mlx_lm.lora with durable status & checkpointing.")
    p_train.add_argument("--job-id", required=True)
    p_train.add_argument("--job-dir", required=True)
    p_train.add_argument("--model", required=True)
    p_train.add_argument("--data-dir", required=True)
    p_train.add_argument("--adapter-dir", default="")
    p_train.add_argument("--iters", type=int, default=60)
    p_train.add_argument("--num-layers", type=int, default=8)
    p_train.add_argument("--lr", type=float, default=3e-5)
    p_train.add_argument("--max-seq-length", type=int, default=1536)
    p_train.add_argument("--save-every", type=int, default=20)
    p_train.add_argument("--val-batches", type=int, default=4)
    p_train.add_argument("--seed", type=int, default=42)
    p_train.add_argument("--loss-weighting", default="unweighted")
    p_train.add_argument("--label-key", default="label")
    p_train.add_argument("--resume-adapter-file", default="")
    p_train.add_argument("--dry-run", action="store_true")
    p_train.add_argument("--dry-run-sleep", type=float, default=0.05)

    p_fuse = sub.add_parser("fuse", help="Fuse trained LoRA adapters via mlx_lm.fuse.")
    p_fuse.add_argument("--job-id", required=True)
    p_fuse.add_argument("--job-dir", required=True)
    p_fuse.add_argument("--model", required=True)
    p_fuse.add_argument("--adapter-dir", required=True)
    p_fuse.add_argument("--save-path", required=True)
    p_fuse.add_argument("--dry-run", action="store_true")

    args = parser.parse_args()
    if args.cmd == "train":
        return cmd_train(args)
    if args.cmd == "fuse":
        return cmd_fuse(args)
    return 1


if __name__ == "__main__":
    sys.exit(main())
