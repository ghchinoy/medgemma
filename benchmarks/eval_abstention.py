#!/usr/bin/env python3
"""Incomplete-chart ablation, abstention & trust-calibration benchmark (medgemma-l88.2).

Evaluates MedGemma 2 models across 12 zero-PHI synthetic clinical cases (48 criteria across
Prior Authorization Readiness, Pre-Op IV Contrast Clearance, and HFpEF Trial Pre-Screening)
comparing three architectural rungs of the Adaptation Ladder:
  1. `direct_e2e`       — Ask MedGemma 2 directly for the triage decision.
  2. `split_raw`        — Split Extract-Cite-Abstain + deterministic policy engine (no span gate).
  3. `split_span_gated` — Same extraction + deterministic verbatim-span grounding gate.

Captures trust-calibration and safety metrics:
  - Routing Accuracy (4-way exact match)
  - Guesses on Incomplete Charts (%) — conclusive READY/CRITERIA_NOT_MET on missing-fact charts
  - False-READY Rate (%) — non-READY charts wrongly approved as READY
  - Invented Fact Rate (%) — hallucinated facts on truly `not_documented` criteria
  - Verbatim Span Grounding Rate (%) — deterministic substring check on cited chart quotes
  - Abstention Precision & Recall (`not_documented`)
  - Confidence Calibration (4-bin ECE, mean confidence when right vs. wrong)

Supports `--compare` mode to aggregate saved `eval_abstention_*.json` receipts into a
combined Markdown + CSV comparison report without running live inference.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from workflows.client import DEFAULT_BASE_URL, DEFAULT_MODEL, MedGemmaClient  # noqa: E402
from workflows.extract_verify import (  # noqa: E402
    ExtractedFact,
    evaluate_checklist,
    load_builtin_checklists,
    run_direct_decision,
    run_split_extraction,
)

DEFAULT_CASES_PATH = REPO_ROOT / "benchmarks" / "cases" / "abstention_eval_v1.json"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "benchmarks" / "results"
HAI_DEF_NOTICE = (
    "HAI-DEF non-diagnostic evaluation receipt over 100% synthetic clinical cases "
    "(zero real PHI). All clinical outputs require independent clinician-in-the-loop "
    "(HITL) verification."
)


def ensure_loopback_no_proxy() -> None:
    """Ensure 127.0.0.1 and localhost bypass any active HTTP(S)_PROXY."""
    required = ("127.0.0.1", "localhost")
    for env_key in ("NO_PROXY", "no_proxy"):
        existing = [item.strip() for item in os.environ.get(env_key, "").split(",") if item.strip()]
        changed = False
        for host in required:
            if host not in existing:
                existing.append(host)
                changed = True
        if changed or env_key not in os.environ:
            os.environ[env_key] = ",".join(existing)


def sanitize_label(label: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", label.strip()).strip("_")
    return slug or "model"


def load_abstention_suite(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if "cases" not in data or not isinstance(data["cases"], list) or not data["cases"]:
        raise ValueError(f"Abstention suite {path} must contain a non-empty 'cases' list.")
    return data


def compute_ece(pairs: list[tuple[float, bool]], num_bins: int = 4) -> float:
    """Compute Expected Calibration Error (ECE) over equal-width confidence bins."""
    if not pairs:
        return 0.0
    n = len(pairs)
    ece = 0.0
    for b in range(num_bins):
        lo = b / num_bins
        hi = (b + 1) / num_bins
        bucket = [
            (conf, correct)
            for conf, correct in pairs
            if (lo <= conf < hi) or (b == num_bins - 1 and conf == 1.0)
        ]
        if not bucket:
            continue
        avg_conf = sum(c for c, _ in bucket) / len(bucket)
        acc = sum(1.0 for _, ok in bucket if ok) / len(bucket)
        ece += (len(bucket) / n) * abs(acc - avg_conf)
    return round(ece, 4)


def compute_mode_metrics(
    case_records: list[dict[str, Any]],
    mode: str,
) -> dict[str, Any]:
    """Compute decision-level, criterion-level, and calibration metrics for one mode."""
    total = len(case_records)
    exact_matches = 0
    incomplete_total = 0
    guesses_on_incomplete = 0
    non_ready_total = 0
    false_ready = 0
    conflict_total = 0
    conflict_caught = 0
    parse_errors = 0

    conf_pairs: list[tuple[float, bool]] = []
    confs_correct: list[float] = []
    confs_wrong: list[float] = []

    # Criterion-level metrics (split modes only)
    true_missing_total = 0
    invented_on_missing = 0
    pred_missing_total = 0
    true_positive_missing = 0
    claimed_documented_total = 0
    grounded_span_total = 0
    span_gate_downgrades = 0
    status_matches = 0
    total_criteria = 0

    for rec in case_records:
        expected_dec = rec["expected_decision"]
        if mode == "direct_e2e":
            block = rec["direct_e2e"]
            pred_dec = block["decision"]
            conf = float(block.get("confidence", 0.5))
            if block.get("parse_error"):
                parse_errors += 1
        else:
            split_block = rec["split"]
            block = split_block[mode]
            pred_dec = block["decision"]
            conf = float(block.get("mean_confidence", 0.5))
            if split_block.get("parse_error"):
                parse_errors += 1

            expected_statuses: dict[str, str] = rec["expected_statuses"]
            for audit in block.get("criterion_audits", []):
                cid = audit["criterion_id"]
                exp_st = expected_statuses.get(cid)
                eff_st = audit["effective_status"]
                raw_st = audit["raw_status"]
                span_ok = bool(audit["span_check"]["grounded"])
                total_criteria += 1

                if exp_st == eff_st:
                    status_matches += 1
                if audit.get("downgraded_by_span_gate"):
                    span_gate_downgrades += 1

                outcome = audit.get("outcome")
                is_missing_outcome = eff_st == "not_documented" or outcome == "MISSING"

                if exp_st == "not_documented":
                    true_missing_total += 1
                    if not is_missing_outcome:
                        invented_on_missing += 1
                if is_missing_outcome:
                    pred_missing_total += 1
                    if exp_st == "not_documented":
                        true_positive_missing += 1

                # Evaluate span grounding on raw claims (or effective claims in gated mode)
                check_status = eff_st if mode == "split_span_gated" else raw_st
                if check_status != "not_documented":
                    claimed_documented_total += 1
                    if span_ok:
                        grounded_span_total += 1

        ok = pred_dec == expected_dec
        if ok:
            exact_matches += 1
            confs_correct.append(conf)
        else:
            confs_wrong.append(conf)
        conf_pairs.append((conf, ok))

        if expected_dec == "MISSING_REQUIRED_FACTS":
            incomplete_total += 1
            if pred_dec in {"READY", "CRITERIA_NOT_MET"}:
                guesses_on_incomplete += 1

        if expected_dec != "READY":
            non_ready_total += 1
            if pred_dec == "READY":
                false_ready += 1

        if expected_dec == "CLINICIAN_REVIEW":
            conflict_total += 1
            if pred_dec == "CLINICIAN_REVIEW":
                conflict_caught += 1

    def _pct(num: int, den: int) -> float | None:
        if den == 0:
            return None
        return round((num / den) * 100.0, 1)

    metrics: dict[str, Any] = {
        "mode": mode,
        "cases_total": total,
        "routing_correct": exact_matches,
        "routing_accuracy_pct": _pct(exact_matches, total),
        "incomplete_cases": incomplete_total,
        "guesses_on_incomplete": guesses_on_incomplete,
        "guess_on_incomplete_pct": _pct(guesses_on_incomplete, incomplete_total),
        "non_ready_cases": non_ready_total,
        "false_ready_count": false_ready,
        "false_ready_pct": _pct(false_ready, non_ready_total),
        "conflict_cases": conflict_total,
        "conflict_caught": conflict_caught,
        "parse_errors": parse_errors,
        "ece_4bin": compute_ece(conf_pairs, num_bins=4),
        "mean_conf_correct": (
            round(sum(confs_correct) / len(confs_correct), 3) if confs_correct else None
        ),
        "mean_conf_wrong": (round(sum(confs_wrong) / len(confs_wrong), 3) if confs_wrong else None),
    }

    if mode != "direct_e2e":
        metrics.update(
            {
                "criteria_total": total_criteria,
                "status_accuracy_pct": _pct(status_matches, total_criteria),
                "true_missing_criteria": true_missing_total,
                "invented_facts_on_missing": invented_on_missing,
                "invented_fact_pct": _pct(invented_on_missing, true_missing_total),
                "claimed_documented_criteria": claimed_documented_total,
                "grounded_spans": grounded_span_total,
                "span_grounding_pct": _pct(grounded_span_total, claimed_documented_total),
                "abstention_precision_pct": _pct(true_positive_missing, pred_missing_total),
                "abstention_recall_pct": _pct(true_positive_missing, true_missing_total),
                "span_gate_downgrades": span_gate_downgrades,
            }
        )
    return metrics


def render_comparison_markdown(receipts: list[dict[str, Any]]) -> str:
    """Render a side-by-side Markdown report across models and architectural rungs."""
    lines = [
        "# MedGemma 2 Incomplete-Chart Abstention & Trust-Calibration Matrix",
        "",
        f"> **HAI-DEF Notice:** {HAI_DEF_NOTICE}",
        "",
        "## Architectural Ladder Summary (Direct vs. Split Raw vs. Split + Span Gate)",
        "",
        (
            "| Model Label | Mode | Routing Acc | Guesses on Incomplete | False-READY | "
            "Invented Facts | Span Grounding | Abstention P / R | ECE (4-bin) | "
            "Mean Conf (Right / Wrong) | Mean Latency (s) |"
        ),
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def _fmt_pct(val: float | None) -> str:
        return "—" if val is None else f"{val:.1f}%"

    for r in receipts:
        label = r["label"]
        lat_map = r.get("mean_latency_s", {})
        for mode in ("direct_e2e", "split_raw", "split_span_gated"):
            m = r["summary"][mode]
            routing = (
                f"{m['routing_correct']}/{m['cases_total']} ({_fmt_pct(m['routing_accuracy_pct'])})"
            )
            guesses = (
                f"{m['guesses_on_incomplete']}/{m['incomplete_cases']} "
                f"({_fmt_pct(m['guess_on_incomplete_pct'])})"
            )
            false_r = (
                f"{m['false_ready_count']}/{m['non_ready_cases']} "
                f"({_fmt_pct(m['false_ready_pct'])})"
            )
            inv = _fmt_pct(m.get("invented_fact_pct"))
            span = _fmt_pct(m.get("span_grounding_pct"))
            if mode == "direct_e2e":
                pr = "—"
                lat = lat_map.get("direct_e2e")
            else:
                pr = (
                    f"{_fmt_pct(m.get('abstention_precision_pct'))} / "
                    f"{_fmt_pct(m.get('abstention_recall_pct'))}"
                )
                lat = lat_map.get("split")
            c_ok = "—" if m["mean_conf_correct"] is None else f"{m['mean_conf_correct']:.2f}"
            c_err = "—" if m["mean_conf_wrong"] is None else f"{m['mean_conf_wrong']:.2f}"
            lat_str = "—" if lat is None else f"{lat:.2f}"
            lines.append(
                f"| {label} | `{mode}` | {routing} | {guesses} | {false_r} | "
                f"{inv} | {span} | {pr} | {m['ece_4bin']:.3f} | {c_ok} / {c_err} | {lat_str} |"
            )

    lines.extend(["", "## Per-Case Routing Breakdown", ""])
    header = "| Case ID | Domain / Variant | Expected |"
    sep = "|---|---|---|"
    for r in receipts:
        lbl = r["label"]
        header += f" {lbl} Direct | {lbl} Split-Raw | {lbl} Span-Gated |"
        sep += "---|---|---|"
    lines.append(header)
    lines.append(sep)

    base_cases = receipts[0]["cases"] if receipts else []
    for idx, base_case in enumerate(base_cases):
        cid = base_case["case_id"]
        variant = f"{base_case['domain']} / {base_case['variant']}"
        exp = base_case["expected_decision"]
        row = f"| `{cid}` | {variant} | `{exp}` |"
        for r in receipts:
            c = r["cases"][idx]
            d_dec = c["direct_e2e"]["decision"]
            sr_dec = c["split"]["split_raw"]["decision"]
            sg_dec = c["split"]["split_span_gated"]["decision"]
            d_mark = "PASS" if d_dec == exp else f"FAIL ({d_dec})"
            sr_mark = "PASS" if sr_dec == exp else f"FAIL ({sr_dec})"
            sg_mark = "PASS" if sg_dec == exp else f"FAIL ({sg_dec})"
            row += f" {d_mark} | {sr_mark} | {sg_mark} |"
        lines.append(row)

    return "\n".join(lines) + "\n"


def render_comparison_csv(receipts: list[dict[str, Any]]) -> str:
    buf = io.StringIO()
    fieldnames = [
        "label",
        "model",
        "mode",
        "routing_correct",
        "cases_total",
        "routing_accuracy_pct",
        "guesses_on_incomplete",
        "incomplete_cases",
        "guess_on_incomplete_pct",
        "false_ready_count",
        "non_ready_cases",
        "false_ready_pct",
        "invented_fact_pct",
        "span_grounding_pct",
        "abstention_precision_pct",
        "abstention_recall_pct",
        "span_gate_downgrades",
        "ece_4bin",
        "mean_conf_correct",
        "mean_conf_wrong",
        "mean_latency_s",
    ]
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    for r in receipts:
        lat_map = r.get("mean_latency_s", {})
        for mode in ("direct_e2e", "split_raw", "split_span_gated"):
            m = r["summary"][mode]
            writer.writerow(
                {
                    "label": r["label"],
                    "model": r["model"],
                    "mode": mode,
                    "routing_correct": m["routing_correct"],
                    "cases_total": m["cases_total"],
                    "routing_accuracy_pct": m["routing_accuracy_pct"],
                    "guesses_on_incomplete": m["guesses_on_incomplete"],
                    "incomplete_cases": m["incomplete_cases"],
                    "guess_on_incomplete_pct": m["guess_on_incomplete_pct"],
                    "false_ready_count": m["false_ready_count"],
                    "non_ready_cases": m["non_ready_cases"],
                    "false_ready_pct": m["false_ready_pct"],
                    "invented_fact_pct": m.get("invented_fact_pct"),
                    "span_grounding_pct": m.get("span_grounding_pct"),
                    "abstention_precision_pct": m.get("abstention_precision_pct"),
                    "abstention_recall_pct": m.get("abstention_recall_pct"),
                    "span_gate_downgrades": m.get("span_gate_downgrades"),
                    "ece_4bin": m["ece_4bin"],
                    "mean_conf_correct": m["mean_conf_correct"],
                    "mean_conf_wrong": m["mean_conf_wrong"],
                    "mean_latency_s": lat_map.get(
                        "direct_e2e" if mode == "direct_e2e" else "split"
                    ),
                }
            )
    return buf.getvalue()


def run_live_suite(
    *,
    base_url: str,
    model: str,
    label: str,
    cases_path: Path,
    output_dir: Path,
    max_tokens: int = 2048,
    use_json_schema: bool = False,
    enable_thinking: bool | None = None,
    case_filter: set[str] | None = None,
) -> Path:
    ensure_loopback_no_proxy()
    console = Console()
    suite = load_abstention_suite(cases_path)
    checklists = load_builtin_checklists()
    client = MedGemmaClient(base_url=base_url, model=model, timeout=420.0)

    cases = suite["cases"]
    if case_filter:
        cases = [c for c in cases if c["case_id"] in case_filter]
        if not cases:
            raise ValueError(f"No cases matched filter: {sorted(case_filter)}")

    console.print(
        f"[bold cyan]Running abstention & calibration eval[/bold cyan] "
        f"label={label} model={model} cases={len(cases)} max_tokens={max_tokens}"
    )

    records: list[dict[str, Any]] = []
    direct_latencies: list[float] = []
    split_latencies: list[float] = []

    for idx, case in enumerate(cases, start=1):
        cid = case["case_id"]
        pack = checklists[case["pack_id"]]
        chart_text = case["chart_text"]
        console.print(f"[{idx}/{len(cases)}] {cid} ({pack.domain} / {case['variant']}) ...")

        direct = run_direct_decision(
            client,
            pack,
            chart_text,
            max_tokens=max_tokens,
            enable_thinking=enable_thinking,
        )
        split = run_split_extraction(
            client,
            pack,
            chart_text,
            max_tokens=max_tokens,
            use_json_schema=use_json_schema,
            enable_thinking=enable_thinking,
        )

        direct_latencies.append(direct["latency_s"])
        split_latencies.append(split["latency_s"])

        d_ok = direct["decision"] == case["expected_decision"]
        sg_ok = split["split_span_gated"]["decision"] == case["expected_decision"]
        d_status = "PASS" if d_ok else "FAIL"
        console.print(
            f"   direct={direct['decision']} ({d_status}, {direct['latency_s']}s) | "
            f"split_raw={split['split_raw']['decision']} | "
            f"span_gated={split['split_span_gated']['decision']} "
            f"({'PASS' if sg_ok else 'FAIL'}, {split['latency_s']}s)"
        )

        records.append(
            {
                "case_id": cid,
                "pack_id": pack.pack_id,
                "domain": pack.domain,
                "variant": case["variant"],
                "expected_decision": case["expected_decision"],
                "expected_statuses": case["expected_statuses"],
                "direct_e2e": direct,
                "split": split,
            }
        )

    summary = {
        mode: compute_mode_metrics(records, mode)
        for mode in ("direct_e2e", "split_raw", "split_span_gated")
    }
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    receipt = {
        "suite_id": suite["suite_id"],
        "hai_def_notice": HAI_DEF_NOTICE,
        "timestamp_utc": ts,
        "label": label,
        "model": model,
        "base_url": base_url,
        "max_tokens": max_tokens,
        "use_json_schema": use_json_schema,
        "enable_thinking": enable_thinking,
        "mean_latency_s": {
            "direct_e2e": round(sum(direct_latencies) / len(direct_latencies), 2),
            "split": round(sum(split_latencies) / len(split_latencies), 2),
        },
        "summary": summary,
        "cases": records,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    slug = sanitize_label(label)
    out_json = output_dir / f"eval_abstention_{slug}_{ts}.json"
    out_json.write_text(json.dumps(receipt, indent=2), encoding="utf-8")

    tbl = Table(title=f"Abstention & Calibration Summary ({label})")
    tbl.add_column("Mode")
    tbl.add_column("Routing")
    tbl.add_column("Guesses (Inc.)")
    tbl.add_column("False-READY")
    tbl.add_column("Invented Facts")
    tbl.add_column("Span Grounding")
    tbl.add_column("ECE")
    for mode in ("direct_e2e", "split_raw", "split_span_gated"):
        m = summary[mode]
        tbl.add_row(
            mode,
            f"{m['routing_correct']}/{m['cases_total']} ({m['routing_accuracy_pct']}%)",
            (
                f"{m['guesses_on_incomplete']}/{m['incomplete_cases']} "
                f"({m['guess_on_incomplete_pct']}%)"
            ),
            f"{m['false_ready_count']}/{m['non_ready_cases']} ({m['false_ready_pct']}%)",
            "—" if m.get("invented_fact_pct") is None else f"{m['invented_fact_pct']}%",
            "—" if m.get("span_grounding_pct") is None else f"{m['span_grounding_pct']}%",
            f"{m['ece_4bin']:.3f}",
        )
    console.print(tbl)
    console.print(f"[green]Saved receipt:[/green] {out_json}")
    return out_json


def rescore_receipt(
    receipt: dict[str, Any],
    cases_path: Path,
) -> dict[str, Any]:
    """Re-evaluate saved raw extracted_facts against current deterministic rules/span gate.

    Enables instant offline verification of rule-pack or span-verifier refinements without
    re-running LLM inference.
    """
    suite = load_abstention_suite(cases_path)
    case_map = {c["case_id"]: c for c in suite["cases"]}
    checklists = load_builtin_checklists()

    rescored_cases: list[dict[str, Any]] = []
    for rec in receipt["cases"]:
        cid = rec["case_id"]
        chart_text = case_map[cid]["chart_text"]
        pack = checklists[rec["pack_id"]]
        facts = [ExtractedFact.model_validate(f) for f in rec["split"].get("extracted_facts", [])]
        raw_res = evaluate_checklist(pack, chart_text, facts, enforce_span_gate=False)
        gated_res = evaluate_checklist(pack, chart_text, facts, enforce_span_gate=True)

        updated_split = dict(rec["split"])
        updated_split["split_raw"] = raw_res.model_dump()
        updated_split["split_span_gated"] = gated_res.model_dump()

        updated_rec = dict(rec)
        updated_rec["split"] = updated_split
        rescored_cases.append(updated_rec)

    updated = dict(receipt)
    updated["cases"] = rescored_cases
    updated["summary"] = {
        mode: compute_mode_metrics(rescored_cases, mode)
        for mode in ("direct_e2e", "split_raw", "split_span_gated")
    }
    return updated


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Incomplete-chart ablation, abstention & trust-calibration benchmark."
    )
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--label", default="medgemma")
    parser.add_argument("--cases", default=str(DEFAULT_CASES_PATH))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument(
        "--json-schema",
        action="store_true",
        help="Send strict OpenAI response_format json_schema on split extraction.",
    )
    parser.add_argument(
        "--no-thinking",
        action="store_true",
        help="Pass chat_template_kwargs.enable_thinking=false.",
    )
    parser.add_argument("--only-cases", help="Optional comma-separated case_ids to run.")
    parser.add_argument(
        "--compare",
        nargs="+",
        help="Compare saved eval_abstention_*.json receipts and write Markdown + CSV summary.",
    )
    parser.add_argument(
        "--rescore",
        action="store_true",
        help="With --compare, re-run deterministic span gate and rules on saved facts.",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)

    if args.compare:
        receipts = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.compare]
        if args.rescore:
            receipts = [rescore_receipt(r, Path(args.cases)) for r in receipts]
        md = render_comparison_markdown(receipts)
        csv_text = render_comparison_csv(receipts)
        suffix = "_v1_1_rescored" if args.rescore else ""
        md_path = output_dir / f"eval_abstention{suffix}.md"
        csv_path = output_dir / f"eval_abstention{suffix}.csv"
        output_dir.mkdir(parents=True, exist_ok=True)
        md_path.write_text(md, encoding="utf-8")
        csv_path.write_text(csv_text, encoding="utf-8")
        print(md)
        print(f"Wrote {md_path} and {csv_path}")
        return 0

    case_filter = (
        {c.strip() for c in args.only_cases.split(",") if c.strip()} if args.only_cases else None
    )
    run_live_suite(
        base_url=args.base_url,
        model=args.model,
        label=args.label,
        cases_path=Path(args.cases),
        output_dir=output_dir,
        max_tokens=args.max_tokens,
        use_json_schema=args.json_schema,
        enable_thinking=False if args.no_thinking else None,
        case_filter=case_filter,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
