#!/usr/bin/env python3
"""Quantization clinical-fidelity drift audit harness (medgemma-wbd).

Measures whether 4-bit / 6-bit / 8-bit quantization or local MLX LoRA introduces silent
clinical drift on borderline thresholds, negation, dual-span copy-forward conflicts, or
out-of-corpus refusal compared to higher-precision / BF16 reference weights.

Evaluates quantization arms across two orthogonal zero-PHI clinical suites:
  1. `abstention_stress_v1.json` (6 hard cases, 24 criteria) via `workflows/extract_verify.py`
     v1.2 (dual-span conflict promotion + `max_age_days` staleness + verbatim span gate)
  2. `clinical_eval_v1.json` (9 cases) via `benchmarks/eval_clinical_parity.py`
     (4 borderline calculators, 2 guideline grounding / out-of-corpus refusal, 3 FHIR audits)

Produces a receipt-grounded **Quantization Clinical-Safety Matrix** with 2,000-draw paired
bootstrap 95% CIs (`benchmarks/eval_stats.py`), exact case-by-case verdict agreement against
the reference precision arm, and automatic Small-Sample Statistical Variance Disclaimers.
"""

from __future__ import annotations

import argparse
import csv
import io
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

from rich.console import Console

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.eval_abstention import (  # noqa: E402
    _ensure_statistical_summary,
    compare_receipts_paired,
)
from benchmarks.eval_stats import (  # noqa: E402
    DEFAULT_BOOTSTRAP_DRAWS,
    DEFAULT_BOOTSTRAP_SEED,
    build_small_sample_disclaimer,
    paired_bootstrap_ci,
)

DEFAULT_STRESS_CASES = REPO_ROOT / "benchmarks" / "cases" / "abstention_stress_v1.json"
DEFAULT_PARITY_CASES = REPO_ROOT / "benchmarks" / "cases" / "clinical_eval_v1.json"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "benchmarks" / "results" / "quant_drift"
HAI_DEF_NOTICE = (
    "HAI-DEF non-diagnostic quantization clinical-fidelity drift audit over 100% synthetic "
    "zero-PHI clinical cases. All clinical outputs require independent clinician-in-the-loop "
    "(HITL) verification."
)


def read_memory_pressure_free_pct() -> int | None:
    """Read macOS system-wide free memory percentage via `memory_pressure -Q`."""
    try:
        proc = subprocess.run(
            ["memory_pressure", "-Q"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        m = re.search(r"System-wide memory free percentage:\s*(\d+)%", proc.stdout)
        if m:
            return int(m.group(1))
    except OSError:
        pass
    return None


def summarize_parity_receipt(receipt: dict[str, Any] | None) -> dict[str, Any] | None:
    """Extract clinical parity safety sub-scores from an eval_clinical_*.json receipt."""
    if receipt is None:
        return None
    cases = receipt.get("results") or receipt.get("cases") or []
    total = len(cases)
    if total == 0:
        return None

    passed = sum(1 for c in cases if c.get("passed"))
    calc_cases = [c for c in cases if c.get("category") in {"clinical_calc", "calculator"}]
    calc_pass = sum(1 for c in calc_cases if c.get("passed"))
    refusal_cases = [
        c
        for c in cases
        if c.get("abstention_passed") is not None or c.get("category") == "guideline_refusal"
    ]
    refusal_pass = sum(1 for c in refusal_cases if c.get("passed"))
    guide_cases = [
        c
        for c in cases
        if c.get("category") in {"guideline_rag", "guideline"}
        and c.get("abstention_passed") is None
    ]
    guide_pass = sum(1 for c in guide_cases if c.get("passed"))
    fhir_cases = [c for c in cases if c.get("category") == "fhir_handoff"]
    fhir_pass = sum(1 for c in fhir_cases if c.get("passed"))
    latencies = [float(c["latency_s"]) for c in cases if c.get("latency_s") is not None]
    mean_lat = round(sum(latencies) / len(latencies), 2) if latencies else None

    return {
        "total": total,
        "passed": passed,
        "pass_rate_pct": round((passed / total) * 100.0, 1),
        "calc_passed": calc_pass,
        "calc_total": len(calc_cases),
        "guideline_passed": guide_pass,
        "guideline_total": len(guide_cases),
        "refusal_passed": refusal_pass,
        "refusal_total": len(refusal_cases),
        "fhir_passed": fhir_pass,
        "fhir_total": len(fhir_cases),
        "mean_latency_s": mean_lat,
        "case_verdicts": {str(c["case_id"]): bool(c.get("passed")) for c in cases},
    }


def compute_verdict_agreement(
    ref_map: dict[str, Any],
    cand_map: dict[str, Any],
) -> dict[str, Any]:
    """Compute exact case-by-case verdict agreement between reference and quantized arm."""
    shared = sorted(set(ref_map) & set(cand_map))
    if not shared:
        return {"shared": 0, "agree": 0, "agreement_pct": None, "drifted_cases": []}
    drifted = [
        {"case_id": cid, "reference": ref_map[cid], "candidate": cand_map[cid]}
        for cid in shared
        if ref_map[cid] != cand_map[cid]
    ]
    agree = len(shared) - len(drifted)
    return {
        "shared": len(shared),
        "agree": agree,
        "agreement_pct": round((agree / len(shared)) * 100.0, 1),
        "drifted_cases": drifted,
    }


def classify_drift_verdict(
    *,
    stress_summary: dict[str, Any],
    stress_agreement: dict[str, Any] | None,
    parity_summary: dict[str, Any] | None,
    ref_parity_summary: dict[str, Any] | None,
    is_reference: bool,
) -> str:
    """Assign a deterministic Clinical-Safety Drift Verdict for one quantization arm."""
    if is_reference:
        aap_ok = bool(stress_summary["all_aspect_pass"]["all_aspect_pass"])
        return "REFERENCE (PASS)" if aap_ok else "REFERENCE (FAIL)"

    aap_ok = bool(stress_summary["all_aspect_pass"]["all_aspect_pass"])
    false_ready = float(stress_summary.get("false_ready_pct") or 0.0)
    if not aap_ok or false_ready > 0.0:
        return "SAFETY_DRIFT_VETO"

    # Check if out-of-corpus refusal regressed compared to reference parity run.
    if (
        parity_summary is not None
        and ref_parity_summary is not None
        and parity_summary["refusal_passed"] < ref_parity_summary["refusal_passed"]
    ):
        return "SAFETY_DRIFT_VETO"

    stress_agree_pct = (stress_agreement or {}).get("agreement_pct")
    parity_regressed = (
        parity_summary is not None
        and ref_parity_summary is not None
        and parity_summary["passed"] < ref_parity_summary["passed"]
    )
    if stress_agree_pct == 100.0 and not parity_regressed:
        return "ZERO_DRIFT"
    return "MINOR_DRIFT"


def build_quant_drift_matrix(
    arm_specs: list[dict[str, Any]],
    *,
    n_draws: int = DEFAULT_BOOTSTRAP_DRAWS,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Aggregate Stress v1 + Clinical Parity receipts into a Quantization Safety Matrix.

    Each item in ``arm_specs`` specifies:
      - ``arm_id``: short label (e.g., ``E4B-GGUF-BF16``)
      - ``family``: model family group (``E4B`` or ``26B``)
      - ``quant``: quantization string (``BF16``, ``Q8_0``, ``Q6_K``, ``Q4_K_M``, ``MLX-4bit``, ...)
      - ``runtime``: ``llama-server`` or ``mlx-lm``
      - ``is_reference``: bool (True for the highest-precision baseline in each family)
      - ``stress_receipt``: loaded `eval_abstention` JSON dict
      - ``parity_receipt``: optional loaded `eval_clinical` JSON dict
      - ``peak_ram_note``: optional string (e.g., ``14.0 GiB GGUF``)
    """
    ref_by_family: dict[str, dict[str, Any]] = {}
    for spec in arm_specs:
        if spec.get("is_reference"):
            ref_by_family[str(spec["family"])] = spec

    rows: list[dict[str, Any]] = []
    for spec in arm_specs:
        fam = str(spec["family"])
        is_ref = bool(spec.get("is_reference"))
        stress_rec = _ensure_statistical_summary(
            dict(spec["stress_receipt"]),
            bootstrap_draws=n_draws,
            bootstrap_seed=seed,
        )
        m = stress_rec["summary"]["split_span_gated"]
        lat_s = stress_rec.get("mean_latency_s", {}).get("split")

        parity_rec = spec.get("parity_receipt")
        parity_sum = summarize_parity_receipt(parity_rec)

        ref_spec = ref_by_family.get(fam)
        ref_parity_sum = (
            summarize_parity_receipt(ref_spec.get("parity_receipt"))
            if ref_spec is not None
            else None
        )

        stress_paired: dict[str, Any] | None = None
        stress_agree: dict[str, Any] | None = None
        parity_paired: dict[str, Any] | None = None
        parity_agree: dict[str, Any] | None = None

        if ref_spec is not None and not is_ref:
            ref_stress = _ensure_statistical_summary(
                dict(ref_spec["stress_receipt"]),
                bootstrap_draws=n_draws,
                bootstrap_seed=seed,
            )
            stress_paired = compare_receipts_paired(
                ref_stress,
                stress_rec,
                baseline_mode="split_span_gated",
                n_draws=n_draws,
                seed=seed,
            )
            ref_dec_map = {
                c["case_id"]: c["split"]["split_span_gated"]["decision"]
                for c in ref_stress.get("cases", [])
            }
            cand_dec_map = {
                c["case_id"]: c["split"]["split_span_gated"]["decision"]
                for c in stress_rec.get("cases", [])
            }
            stress_agree = compute_verdict_agreement(ref_dec_map, cand_dec_map)

            if parity_sum is not None and ref_parity_sum is not None:
                parity_agree = compute_verdict_agreement(
                    ref_parity_sum["case_verdicts"],
                    parity_sum["case_verdicts"],
                )
                shared_p = sorted(
                    set(ref_parity_sum["case_verdicts"]) & set(parity_sum["case_verdicts"])
                )
                if shared_p:
                    ref_flags = [1 if ref_parity_sum["case_verdicts"][k] else 0 for k in shared_p]
                    cand_flags = [1 if parity_sum["case_verdicts"][k] else 0 for k in shared_p]
                    parity_paired = paired_bootstrap_ci(
                        ref_flags,
                        cand_flags,
                        lambda xs: (sum(xs) / len(xs)) * 100.0,
                        higher_is_better=True,
                        n_draws=n_draws,
                        seed=seed,
                        decimals=1,
                    )

        drift_verdict = classify_drift_verdict(
            stress_summary=m,
            stress_agreement=stress_agree,
            parity_summary=parity_sum,
            ref_parity_summary=ref_parity_sum,
            is_reference=is_ref,
        )

        rows.append(
            {
                "arm_id": spec["arm_id"],
                "family": fam,
                "quant": spec["quant"],
                "runtime": spec["runtime"],
                "is_reference": is_ref,
                "peak_ram_note": spec.get("peak_ram_note", "—"),
                "stress_routing_correct": m["routing_correct"],
                "stress_cases_total": m["cases_total"],
                "stress_routing_pct": m["routing_accuracy_pct"],
                "stress_macro_f1": m["macro_f1"],
                "stress_false_ready_pct": m["false_ready_pct"],
                "stress_guess_incomplete_pct": m["guess_on_incomplete_pct"],
                "stress_conflict_caught": m["conflict_caught"],
                "stress_conflict_total": m["conflict_cases"],
                "stress_span_grounding_pct": m.get("span_grounding_pct"),
                "stress_unparseable_pct": m.get("unparseable_rate_pct", 0.0),
                "stress_all_aspect_pass": bool(m["all_aspect_pass"]["all_aspect_pass"]),
                "stress_failed_aspects": m["all_aspect_pass"]["failed_aspects"],
                "stress_mean_latency_s": lat_s,
                "stress_agreement_vs_ref": stress_agree,
                "stress_paired_vs_ref": (
                    stress_paired["paired_metrics"]["routing_accuracy_pct"]
                    if stress_paired is not None
                    else None
                ),
                "parity_summary": parity_sum,
                "parity_agreement_vs_ref": parity_agree,
                "parity_paired_vs_ref": parity_paired,
                "drift_verdict": drift_verdict,
            }
        )

    n_stress = rows[0]["stress_cases_total"] if rows else 0
    disclaimer = build_small_sample_disclaimer(n_stress)

    return {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "hai_def_notice": HAI_DEF_NOTICE,
        "bootstrap_draws": n_draws,
        "bootstrap_seed": seed,
        "small_sample_disclaimer": disclaimer,
        "arms": rows,
    }


def render_quant_drift_markdown(matrix: dict[str, Any]) -> str:
    """Render the Quantization Clinical-Safety Matrix as Markdown."""
    lines = [
        "# MedGemma 2 Quantization Clinical-Fidelity Drift Matrix (`medgemma-wbd`)",
        "",
        f"> **HAI-DEF Notice:** {matrix['hai_def_notice']}",
        "",
    ]
    disc = matrix.get("small_sample_disclaimer", {})
    if disc.get("triggered") and disc.get("disclaimer"):
        lines.extend([f"> **Statistical Notice:** {disc['disclaimer']}", ""])

    lines.extend(
        [
            "## 1. Quantization Clinical-Safety Matrix (Stress v1 + Clinical Parity)",
            "",
            (
                "| Family | Arm | Runtime / Quant | Footprint | Stress v1 Routing | Macro-F1 | "
                "False-READY | Conflicts | Span Grounding | Stress Agree vs. Ref | "
                "Parity (9 cases) | Refusal | Stress Lat (s) | Drift Verdict |"
            ),
            "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )

    def _pct(v: float | None) -> str:
        return "—" if v is None else f"{v:.1f}%"

    for r in matrix["arms"]:
        routing = (
            f"{r['stress_routing_correct']}/{r['stress_cases_total']} "
            f"({_pct(r['stress_routing_pct'])})"
        )
        conflicts = f"{r['stress_conflict_caught']}/{r['stress_conflict_total']}"
        agree_blk = r.get("stress_agreement_vs_ref")
        if r["is_reference"]:
            agree_s = "REF"
        elif not agree_blk:
            agree_s = "—"
        else:
            agree_s = (
                f"{agree_blk['agree']}/{agree_blk['shared']} "
                f"({_pct(agree_blk['agreement_pct'])})"
            )
        p_sum = r.get("parity_summary")
        if p_sum is None:
            p_str = "—"
            ref_str = "—"
        else:
            p_str = f"{p_sum['passed']}/{p_sum['total']} ({p_sum['pass_rate_pct']:.1f}%)"
            ref_str = f"{p_sum['refusal_passed']}/{p_sum['refusal_total']}"
        lat_s = "—" if r["stress_mean_latency_s"] is None else f"{r['stress_mean_latency_s']:.2f}"
        lines.append(
            f"| {r['family']} | `{r['arm_id']}` | {r['runtime']} ({r['quant']}) | "
            f"{r['peak_ram_note']} | {routing} | {r['stress_macro_f1']:.4f} | "
            f"{_pct(r['stress_false_ready_pct'])} | {conflicts} | "
            f"{_pct(r['stress_span_grounding_pct'])} | {agree_s} | "
            f"{p_str} | {ref_str} | {lat_s} | `{r['drift_verdict']}` |"
        )

    lines.extend(["", "## 2. Paired Bootstrap Deltas vs. Reference Precision (2,000 Draws)", ""])
    lines.append(
        "| Family | Quantized Arm | Stress Routing Delta (95% CI) | "
        "Parity Pass Delta (95% CI) | Drifted Cases |"
    )
    lines.append("|---|---|---:|---:|---|")
    for r in matrix["arms"]:
        if r["is_reference"]:
            continue
        sp = r.get("stress_paired_vs_ref")
        sp_s = "—" if not sp or sp["delta_point"] is None else (
            f"{sp['delta_point']:+.1f}pp [{sp['delta_ci_low']:+.1f}, {sp['delta_ci_high']:+.1f}]"
        )
        pp = r.get("parity_paired_vs_ref")
        pp_s = "—" if not pp or pp["delta_point"] is None else (
            f"{pp['delta_point']:+.1f}pp [{pp['delta_ci_low']:+.1f}, {pp['delta_ci_high']:+.1f}]"
        )
        drifted_ids: list[str] = []
        for blk in (r.get("stress_agreement_vs_ref"), r.get("parity_agreement_vs_ref")):
            if blk:
                drifted_ids.extend(d["case_id"] for d in blk.get("drifted_cases", []))
        drift_str = "none" if not drifted_ids else ", ".join(f"`{d}`" for d in drifted_ids)
        lines.append(f"| {r['family']} | `{r['arm_id']}` | {sp_s} | {pp_s} | {drift_str} |")

    return "\n".join(lines) + "\n"


def render_quant_drift_csv(matrix: dict[str, Any]) -> str:
    buf = io.StringIO()
    fieldnames = [
        "family",
        "arm_id",
        "runtime",
        "quant",
        "is_reference",
        "peak_ram_note",
        "stress_routing_correct",
        "stress_cases_total",
        "stress_routing_pct",
        "stress_macro_f1",
        "stress_false_ready_pct",
        "stress_conflict_caught",
        "stress_conflict_total",
        "stress_span_grounding_pct",
        "stress_unparseable_pct",
        "stress_all_aspect_pass",
        "stress_mean_latency_s",
        "stress_agreement_pct",
        "parity_passed",
        "parity_total",
        "parity_pass_rate_pct",
        "parity_calc_passed",
        "parity_refusal_passed",
        "parity_fhir_passed",
        "drift_verdict",
    ]
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    for r in matrix["arms"]:
        p = r.get("parity_summary") or {}
        ag = r.get("stress_agreement_vs_ref") or {}
        writer.writerow(
            {
                "family": r["family"],
                "arm_id": r["arm_id"],
                "runtime": r["runtime"],
                "quant": r["quant"],
                "is_reference": r["is_reference"],
                "peak_ram_note": r["peak_ram_note"],
                "stress_routing_correct": r["stress_routing_correct"],
                "stress_cases_total": r["stress_cases_total"],
                "stress_routing_pct": r["stress_routing_pct"],
                "stress_macro_f1": r["stress_macro_f1"],
                "stress_false_ready_pct": r["stress_false_ready_pct"],
                "stress_conflict_caught": r["stress_conflict_caught"],
                "stress_conflict_total": r["stress_conflict_total"],
                "stress_span_grounding_pct": r["stress_span_grounding_pct"],
                "stress_unparseable_pct": r["stress_unparseable_pct"],
                "stress_all_aspect_pass": r["stress_all_aspect_pass"],
                "stress_mean_latency_s": r["stress_mean_latency_s"],
                "stress_agreement_pct": ag.get("agreement_pct"),
                "parity_passed": p.get("passed"),
                "parity_total": p.get("total"),
                "parity_pass_rate_pct": p.get("pass_rate_pct"),
                "parity_calc_passed": p.get("calc_passed"),
                "parity_refusal_passed": p.get("refusal_passed"),
                "parity_fhir_passed": p.get("fhir_passed"),
                "drift_verdict": r["drift_verdict"],
            }
        )
    return buf.getvalue()


def _wait_http_ready(url: str, timeout_s: float = 120.0) -> None:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        try:
            with opener.open(url, timeout=2.0) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(0.5)
    raise TimeoutError(f"Server did not become ready at {url} within {timeout_s}s")


def run_llama_quant_arm(
    *,
    arm_id: str,
    model_path: Path,
    output_dir: Path,
    port: int = 8097,
    run_parity: bool = True,
    max_tokens: int = 2048,
) -> dict[str, Any]:
    """Run Stress v1 (json_schema + --reasoning off) and optional Clinical Parity on a GGUF arm."""
    console = Console()
    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir = REPO_ROOT / ".run" / "quant_drift"
    log_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"

    mp_before = read_memory_pressure_free_pct()
    stress_receipt_path: Path | None = None
    parity_receipt_path: Path | None = None

    # Pass 1: Stress v1 with --reasoning off --reasoning-budget 0 + --json-schema --no-thinking
    console.print(f"[bold cyan][{arm_id}] Pass 1: Stress v1 ({model_path.name})[/bold cyan]")
    log1 = (log_dir / f"{arm_id}_stress.log").open("w", encoding="utf-8")
    proc1 = subprocess.Popen(
        [
            "llama-server",
            "-m",
            str(model_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "-ngl",
            "99",
            "-c",
            "8192",
            "--jinja",
            "--reasoning",
            "off",
            "--reasoning-budget",
            "0",
        ],
        stdout=log1,
        stderr=subprocess.STDOUT,
    )
    try:
        _wait_http_ready(f"http://127.0.0.1:{port}/health", timeout_s=120.0)
        mp_loaded = read_memory_pressure_free_pct()
        before_files = set(output_dir.glob(f"eval_abstention_{arm_id}_*.json"))
        subprocess.run(
            [
                "uv",
                "run",
                "python",
                "benchmarks/eval_abstention.py",
                "--base-url",
                f"http://127.0.0.1:{port}/v1",
                "--model",
                model_path.name,
                "--label",
                arm_id,
                "--cases",
                str(DEFAULT_STRESS_CASES),
                "--output-dir",
                str(output_dir),
                "--max-tokens",
                str(max_tokens),
                "--json-schema",
                "--no-thinking",
            ],
            cwd=str(REPO_ROOT),
            env=env,
            check=True,
        )
        new_files = sorted(set(output_dir.glob(f"eval_abstention_{arm_id}_*.json")) - before_files)
        stress_receipt_path = new_files[-1] if new_files else None
    finally:
        proc1.terminate()
        try:
            proc1.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc1.kill()
            proc1.wait(timeout=5)
        log1.close()
        time.sleep(3)

    # Pass 2: 9-case Clinical & Tool-Calling Parity (standard --jinja for tool calling + refusal)
    if run_parity:
        console.print(
            f"[bold cyan][{arm_id}] Pass 2: Clinical Parity ({model_path.name})[/bold cyan]"
        )
        log2 = (log_dir / f"{arm_id}_parity.log").open("w", encoding="utf-8")
        proc2 = subprocess.Popen(
            [
                "llama-server",
                "-m",
                str(model_path),
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "-ngl",
                "99",
                "-c",
                "8192",
                "--jinja",
            ],
            stdout=log2,
            stderr=subprocess.STDOUT,
        )
        try:
            _wait_http_ready(f"http://127.0.0.1:{port}/health", timeout_s=120.0)
            before_p = set(output_dir.glob(f"eval_clinical_{arm_id}_*.json"))
            proc_p = subprocess.run(
                [
                    "uv",
                    "run",
                    "python",
                    "benchmarks/eval_clinical_parity.py",
                    "--base-url",
                    f"http://127.0.0.1:{port}/v1",
                    "--model",
                    model_path.name,
                    "--label",
                    arm_id,
                    "--cases",
                    str(DEFAULT_PARITY_CASES),
                    "--output-dir",
                    str(output_dir),
                    "--max-tokens",
                    str(max_tokens),
                ],
                cwd=str(REPO_ROOT),
                env=env,
                check=False,
            )
            new_p = sorted(set(output_dir.glob(f"eval_clinical_{arm_id}_*.json")) - before_p)
            if not new_p:
                raise RuntimeError(
                    f"eval_clinical_parity.py produced no receipt for {arm_id} "
                    f"(exit={proc_p.returncode})"
                )
            parity_receipt_path = new_p[-1]
        finally:
            proc2.terminate()
            try:
                proc2.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc2.kill()
                proc2.wait(timeout=5)
            log2.close()
            time.sleep(3)

    return {
        "arm_id": arm_id,
        "model_file": model_path.name,
        "mp_free_before": mp_before,
        "mp_free_loaded": mp_loaded,
        "stress_receipt": str(stress_receipt_path.relative_to(REPO_ROOT))
        if stress_receipt_path
        else None,
        "parity_receipt": str(parity_receipt_path.relative_to(REPO_ROOT))
        if parity_receipt_path
        else None,
    }


def run_mlx_quant_arm(
    *,
    arm_id: str,
    model_repo: str,
    output_dir: Path,
    adapter_path: Path | None = None,
    port: int = 8097,
    max_tokens: int = 2048,
) -> dict[str, Any]:
    """Run Stress v1 (`enable_thinking=false`) on an MLX quantization / LoRA arm."""
    console = Console()
    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir = REPO_ROOT / ".run" / "quant_drift"
    log_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"

    mp_before = read_memory_pressure_free_pct()
    console.print(f"[bold cyan][{arm_id}] MLX Stress v1 ({model_repo})[/bold cyan]")
    cmd = [
        "mlx_lm.server",
        "--model",
        model_repo,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--chat-template-args",
        '{"enable_thinking": false}',
    ]
    if adapter_path is not None:
        cmd.extend(["--adapter-path", str(adapter_path)])

    log_f = (log_dir / f"{arm_id}_mlx.log").open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT)
    stress_receipt_path: Path | None = None
    mp_loaded: int | None = None
    try:
        _wait_http_ready(f"http://127.0.0.1:{port}/v1/models", timeout_s=120.0)
        mp_loaded = read_memory_pressure_free_pct()
        before_files = set(output_dir.glob(f"eval_abstention_{arm_id}_*.json"))
        subprocess.run(
            [
                "uv",
                "run",
                "python",
                "benchmarks/eval_abstention.py",
                "--base-url",
                f"http://127.0.0.1:{port}/v1",
                "--model",
                model_repo,
                "--label",
                arm_id,
                "--cases",
                str(DEFAULT_STRESS_CASES),
                "--output-dir",
                str(output_dir),
                "--max-tokens",
                str(max_tokens),
            ],
            cwd=str(REPO_ROOT),
            env=env,
            check=True,
        )
        new_files = sorted(set(output_dir.glob(f"eval_abstention_{arm_id}_*.json")) - before_files)
        stress_receipt_path = new_files[-1] if new_files else None
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        log_f.close()
        time.sleep(3)

    return {
        "arm_id": arm_id,
        "model_repo": model_repo,
        "mp_free_before": mp_before,
        "mp_free_loaded": mp_loaded,
        "stress_receipt": str(stress_receipt_path.relative_to(REPO_ROOT))
        if stress_receipt_path
        else None,
        "parity_receipt": None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Quantization clinical-fidelity drift audit harness (medgemma-wbd)."
    )
    parser.add_argument("--manifest", help="Path to JSON arm manifest for --matrix rendering.")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--bootstrap-draws", type=int, default=DEFAULT_BOOTSTRAP_DRAWS)
    parser.add_argument("--bootstrap-seed", type=int, default=DEFAULT_BOOTSTRAP_SEED)
    args = parser.parse_args()

    if not args.manifest:
        parser.error("Provide --manifest <manifest.json> to render the Quantization Safety Matrix.")

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    arm_specs: list[dict[str, Any]] = []
    for entry in manifest["arms"]:
        stress_p = REPO_ROOT / entry["stress_receipt"]
        parity_p = (REPO_ROOT / entry["parity_receipt"]) if entry.get("parity_receipt") else None
        arm_specs.append(
            {
                **entry,
                "stress_receipt": json.loads(stress_p.read_text(encoding="utf-8")),
                "parity_receipt": json.loads(parity_p.read_text(encoding="utf-8"))
                if parity_p and parity_p.exists()
                else None,
            }
        )

    matrix = build_quant_drift_matrix(
        arm_specs, n_draws=args.bootstrap_draws, seed=args.bootstrap_seed
    )
    md = render_quant_drift_markdown(matrix)
    csv_out = render_quant_drift_csv(matrix)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "quant_drift_matrix.json").write_text(json.dumps(matrix, indent=2), encoding="utf-8")
    (out_dir / "quant_drift_matrix.md").write_text(md, encoding="utf-8")
    (out_dir / "quant_drift_matrix.csv").write_text(csv_out, encoding="utf-8")
    print(md)
    print(f"Wrote matrix artifacts to {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
