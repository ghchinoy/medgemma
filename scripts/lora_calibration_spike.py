#!/usr/bin/env python3
"""Local Apple Silicon MLX LoRA calibration spike for MedGemma 2 (medgemma-l88.3).

Trains a lightweight LoRA adapter via `mlx_lm.lora` on 4 synthetic clinical policy domains
(`benchmarks/cases/lora_train_disjoint_v1.json`) that are 100% DISJOINT from the 3 held-out
test checklists (Prior Auth Lumbar MRI, Pre-Op IV Contrast, HFpEF Trial Pre-Screening), then
evaluates out-of-domain generalization on the held-out 6-case noisy EHR stress suite
(`abstention_stress_v1.json`) and 12-case baseline suite (`abstention_eval_v1.json`).

All fixtures are 100% synthetic (zero real PHI). Trained LoRA adapter weights are stored
under `.run/lora_spike/` (gitignored per scratch model hygiene); only lightweight JSON/CSV/MD
receipts are committed under `benchmarks/results/`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.audit_receipts import evaluate_lora_dataset_sft_readiness  # noqa: E402
from workflows.extract_verify import (  # noqa: E402
    EXTRACTOR_SYSTEM_PROMPT,
    ChecklistSpec,
    build_extraction_prompt,
    verify_evidence_span,
)

DEFAULT_DATASET_PATH = REPO_ROOT / "benchmarks" / "cases" / "lora_train_disjoint_v1.json"
DEFAULT_WORK_DIR = REPO_ROOT / ".run" / "lora_spike"
DEFAULT_RESULTS_DIR = REPO_ROOT / "benchmarks" / "results" / "lora_spike"
DEFAULT_E4B_MODEL = "nativ-community/medgemma-2-E4B-it-8bit"
DEFAULT_26B_MODEL = "nativ-community/medgemma-2-26B-A4B-it-4bit"
MLX_PORT = 8094


def generate_lora_dataset(
    data_dir: Path,
    dataset_path: Path = DEFAULT_DATASET_PATH,
) -> dict[str, int]:
    """Generate verbatim-verified train.jsonl (28) and valid.jsonl (8) for mlx_lm.lora."""
    raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    checklists = {k: ChecklistSpec.model_validate(v) for k, v in raw["checklists"].items()}
    examples = raw["examples"]

    train_rows: list[dict[str, Any]] = []
    valid_rows: list[dict[str, Any]] = []

    for idx, ex in enumerate(examples):
        domain_key = ex["domain_key"]
        chart_text = ex["chart_text"]
        facts = ex["facts"]
        spec = checklists[domain_key]

        for fact in facts:
            if fact["status"] != "not_documented":
                chk = verify_evidence_span(chart_text, spans=fact["evidence_spans"])
                if not chk.grounded:
                    raise ValueError(
                        f"Training example #{idx} ({domain_key}/{fact['criterion_id']}) "
                        f"has ungrounded span: {fact['evidence_spans']!r}"
                    )

        user_prompt = build_extraction_prompt(spec, chart_text)
        assistant_json = json.dumps({"facts": facts}, ensure_ascii=False)
        row = {
            "messages": [
                {"role": "system", "content": EXTRACTOR_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
                {"role": "assistant", "content": assistant_json},
            ]
        }
        if (idx % 9) in (7, 8):
            valid_rows.append(row)
        else:
            train_rows.append(row)

    data_dir.mkdir(parents=True, exist_ok=True)
    for filename, rows in (("train.jsonl", train_rows), ("valid.jsonl", valid_rows)):
        with (data_dir / filename).open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    return {"train": len(train_rows), "valid": len(valid_rows)}


def _parse_mlx_lora_log(text: str) -> dict[str, Any]:
    peak_mems = [float(m) for m in re.findall(r"Peak mem\s+([0-9.]+)\s+GB", text)]
    train_losses = [
        (int(it), float(loss))
        for it, loss in re.findall(r"Iter\s+(\d+):\s+Train loss\s+([0-9.]+)", text)
    ]
    val_losses = [
        (int(it), float(loss))
        for it, loss in re.findall(r"Iter\s+(\d+):\s+Val loss\s+([0-9.]+)", text)
    ]
    return {
        "peak_mem_gb": max(peak_mems) if peak_mems else None,
        "initial_train_loss": train_losses[0][1] if train_losses else None,
        "final_train_loss": train_losses[-1][1] if train_losses else None,
        "initial_val_loss": val_losses[0][1] if val_losses else None,
        "final_val_loss": val_losses[-1][1] if val_losses else None,
        "train_loss_points": len(train_losses),
        "val_loss_points": len(val_losses),
    }


def run_mlx_lora_train(
    *,
    model: str,
    data_dir: Path,
    adapter_dir: Path,
    iters: int = 60,
    num_layers: int = 8,
    learning_rate: float = 3e-5,
    max_seq_length: int = 1536,
) -> dict[str, Any]:
    """Run local Apple Silicon LoRA via mlx_lm.lora and return sanitized telemetry."""
    adapter_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "mlx_lm.lora",
        "--model",
        model,
        "--train",
        "--data",
        str(data_dir),
        "--fine-tune-type",
        "lora",
        "--mask-prompt",
        "--grad-checkpoint",
        "--num-layers",
        str(num_layers),
        "--batch-size",
        "1",
        "--iters",
        str(iters),
        "--steps-per-report",
        "10",
        "--steps-per-eval",
        "20",
        "--val-batches",
        "8",
        "--learning-rate",
        str(learning_rate),
        "--max-seq-length",
        str(max_seq_length),
        "--adapter-path",
        str(adapter_dir),
        "--seed",
        "42",
    ]
    t0 = time.monotonic()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    wall_s = round(time.monotonic() - t0, 2)
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    parsed = _parse_mlx_lora_log(combined)
    return {
        "model": model,
        "returncode": proc.returncode,
        "wall_s": wall_s,
        "iters": iters,
        "num_layers": num_layers,
        "learning_rate": learning_rate,
        "max_seq_length": max_seq_length,
        **parsed,
        "log_tail": "\n".join(combined.strip().splitlines()[-20:]),
    }


def _wait_mlx_server(port: int, timeout_s: float = 90.0) -> None:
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
    raise TimeoutError(f"mlx_lm.server did not become ready on :{port} within {timeout_s}s")


def run_mlx_eval(
    *,
    model: str,
    label: str,
    cases_path: Path,
    output_dir: Path,
    adapter_path: Path | None = None,
    max_tokens: int = 1024,
    enable_thinking: bool = False,
) -> Path:
    """Start mlx_lm.server (optionally with LoRA adapter), run eval_abstention, and tear down."""
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = DEFAULT_WORK_DIR / f"server_{label}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = log_path.open("w", encoding="utf-8")

    cmd = [
        "mlx_lm.server",
        "--model",
        model,
        "--host",
        "127.0.0.1",
        "--port",
        str(MLX_PORT),
    ]
    if not enable_thinking:
        cmd.extend(["--chat-template-args", '{"enable_thinking": false}'])
    if adapter_path is not None:
        cmd.extend(["--adapter-path", str(adapter_path)])

    proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT)
    try:
        _wait_mlx_server(MLX_PORT)
        before = set(output_dir.glob(f"eval_abstention_{label}_*.json"))
        env = os.environ.copy()
        env["NO_PROXY"] = "127.0.0.1,localhost"
        env["no_proxy"] = "127.0.0.1,localhost"
        subprocess.run(
            [
                "uv",
                "run",
                "python",
                "benchmarks/eval_abstention.py",
                "--cases",
                str(cases_path),
                "--output-dir",
                str(output_dir),
                "--base-url",
                f"http://127.0.0.1:{MLX_PORT}/v1",
                "--model",
                model,
                "--label",
                label,
                "--max-tokens",
                str(max_tokens),
            ],
            cwd=str(REPO_ROOT),
            env=env,
            check=True,
        )
        after = set(output_dir.glob(f"eval_abstention_{label}_*.json"))
        new_files = sorted(after - before)
        if not new_files:
            raise RuntimeError(f"Expected new eval receipt for {label}")
        return new_files[-1]
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        log_file.close()
        time.sleep(3)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Local Apple Silicon MLX LoRA calibration spike (medgemma-l88.3)."
    )
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET_PATH))
    parser.add_argument("--work-dir", default=str(DEFAULT_WORK_DIR))
    parser.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR))
    parser.add_argument("--e4b-model", default=DEFAULT_E4B_MODEL)
    parser.add_argument("--model-26b", default=DEFAULT_26B_MODEL)
    parser.add_argument("--iters", type=int, default=60)
    parser.add_argument("--num-layers", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--generate-only", action="store_true")
    parser.add_argument(
        "--allow-small-n-spike",
        action="store_true",
        help=(
            "Explicitly acknowledge SFT Eligibility Gate soft-veto (e.g., N_train < 200) "
            "to run a hardware/calibration spike. Cannot bypass MPQ-1 leakage hard vetoes."
        ),
    )
    parser.add_argument("--skip-26b-probe", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    args = parser.parse_args()

    work_dir = Path(args.work_dir)
    data_dir = work_dir / "data"
    adapter_e4b = work_dir / "adapters_e4b"
    adapter_26b = work_dir / "adapters_26b_probe"
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    readiness = evaluate_lora_dataset_sft_readiness(Path(args.dataset))
    sft_gate = readiness["sft_eligibility"]
    if sft_gate["status"] == "HARD_VETO":
        raise RuntimeError(
            "SFT Eligibility Gate HARD VETO: " + "; ".join(sft_gate["hard_blocks"])
        )
    if not sft_gate["eligible"]:
        print(
            f"[SFT Eligibility Gate] {sft_gate['status']}: "
            + " | ".join(sft_gate["soft_gates"]),
            flush=True,
        )
        if not args.generate_only and not args.skip_train and not args.allow_small_n_spike:
            raise RuntimeError(
                "SFT Eligibility Gate blocked live training "
                f"(status={sft_gate['status']}, n_train={sft_gate['n_train']} < "
                f"{sft_gate['min_train_examples']}). Pass --allow-small-n-spike only for "
                "explicit hardware/calibration spikes, or exhaust prompting/json_schema first."
            )

    counts = generate_lora_dataset(data_dir, Path(args.dataset))
    print(f"Generated verified zero-PHI LoRA dataset: {counts} in {data_dir}", flush=True)
    if args.generate_only:
        return 0

    telemetry: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "dataset": counts,
        "sft_eligibility": sft_gate,
        "mpq1_hygiene": readiness["mpq1_hygiene"],
    }

    if not args.skip_train:
        print(
            f"\n=== Training E4B LoRA ({args.e4b_model}, iters={args.iters}, "
            f"layers={args.num_layers}, lr={args.lr}) ===",
            flush=True,
        )
        e4b_train = run_mlx_lora_train(
            model=args.e4b_model,
            data_dir=data_dir,
            adapter_dir=adapter_e4b,
            iters=args.iters,
            num_layers=args.num_layers,
            learning_rate=args.lr,
        )
        telemetry["e4b_train"] = e4b_train
        print(json.dumps(e4b_train, indent=2), flush=True)
        if e4b_train["returncode"] != 0:
            raise RuntimeError("E4B mlx_lm.lora training failed.")

    if not args.skip_26b_probe:
        print(
            f"\n=== Probing 26B MoE 4-bit LoRA feasibility ({args.model_26b}, 2-step) ===",
            flush=True,
        )
        probe_26b = run_mlx_lora_train(
            model=args.model_26b,
            data_dir=data_dir,
            adapter_dir=adapter_26b,
            iters=2,
            num_layers=4,
            learning_rate=1e-5,
            max_seq_length=1024,
        )
        telemetry["probe_26b_feasibility"] = probe_26b
        print(json.dumps(probe_26b, indent=2), flush=True)

    if not args.skip_eval:
        stress_cases = REPO_ROOT / "benchmarks" / "cases" / "abstention_stress_v1.json"
        base_cases = REPO_ROOT / "benchmarks" / "cases" / "abstention_eval_v1.json"

        print("\n=== Eval Base E4B MLX (nothink) on Held-Out Stress v1 ===", flush=True)
        r_base_nt_stress = run_mlx_eval(
            model=args.e4b_model,
            label="E4B-mlx-8bit-base-nothink",
            cases_path=stress_cases,
            output_dir=results_dir / "stress",
            adapter_path=None,
            max_tokens=1024,
            enable_thinking=False,
        )

        print("\n=== Eval LoRA E4B MLX (nothink) on Held-Out Stress v1 ===", flush=True)
        r_lora_nt_stress = run_mlx_eval(
            model=args.e4b_model,
            label="E4B-mlx-8bit-lora-nothink",
            cases_path=stress_cases,
            output_dir=results_dir / "stress",
            adapter_path=adapter_e4b,
            max_tokens=1024,
            enable_thinking=False,
        )

        existing_4k = sorted(
            (results_dir / "stress").glob("eval_abstention_E4B-mlx-8bit-base-4k_*.json")
        )
        stress_compare = [
            *(existing_4k[-1:] if existing_4k else []),
            r_base_nt_stress,
            r_lora_nt_stress,
        ]
        subprocess.run(
            [
                "uv",
                "run",
                "python",
                "benchmarks/eval_abstention.py",
                "--cases",
                str(stress_cases),
                "--output-dir",
                str(results_dir / "stress"),
                "--compare",
                *[str(p) for p in stress_compare],
            ],
            cwd=str(REPO_ROOT),
            check=True,
        )

        print("\n=== Eval Base E4B MLX (nothink) on Held-Out Baseline v1 ===", flush=True)
        r_base_nt_base = run_mlx_eval(
            model=args.e4b_model,
            label="E4B-mlx-8bit-base-nothink",
            cases_path=base_cases,
            output_dir=results_dir / "baseline",
            adapter_path=None,
            max_tokens=1024,
            enable_thinking=False,
        )

        print("\n=== Eval LoRA E4B MLX (nothink) on Held-Out Baseline v1 ===", flush=True)
        r_lora_nt_base = run_mlx_eval(
            model=args.e4b_model,
            label="E4B-mlx-8bit-lora-nothink",
            cases_path=base_cases,
            output_dir=results_dir / "baseline",
            adapter_path=adapter_e4b,
            max_tokens=1024,
            enable_thinking=False,
        )

        subprocess.run(
            [
                "uv",
                "run",
                "python",
                "benchmarks/eval_abstention.py",
                "--cases",
                str(base_cases),
                "--output-dir",
                str(results_dir / "baseline"),
                "--compare",
                str(r_base_nt_base),
                str(r_lora_nt_base),
            ],
            cwd=str(REPO_ROOT),
            check=True,
        )

        telemetry["eval_receipts"] = {
            "base_e4b_4k_stress": (
                str(existing_4k[-1].relative_to(REPO_ROOT)) if existing_4k else None
            ),
            "base_e4b_nothink_stress": str(r_base_nt_stress.relative_to(REPO_ROOT)),
            "lora_e4b_nothink_stress": str(r_lora_nt_stress.relative_to(REPO_ROOT)),
            "base_e4b_nothink_baseline": str(r_base_nt_base.relative_to(REPO_ROOT)),
            "lora_e4b_nothink_baseline": str(r_lora_nt_base.relative_to(REPO_ROOT)),
        }

    receipt_path = results_dir / "lora_spike_telemetry.json"
    receipt_path.write_text(json.dumps(telemetry, indent=2), encoding="utf-8")
    print(f"\nSaved telemetry receipt: {receipt_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
