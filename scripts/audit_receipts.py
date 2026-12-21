#!/usr/bin/env python3
"""Deterministic data-hygiene (MPQ-1), Receipt-Grounding Auditor & SFT eligibility validators.

Zero-LLM methodological validators implementing Model Specializer (Gao et al., Google,
arXiv:2612.25603v2) hard-veto guardrails for MedGemma 2 clinical workflows (medgemma-ale.2):
  1. MPQ-1 Data-Hygiene Gate:
     - Verifies zero entity/patient/pack/domain/claim ID overlap across train/val/test splits
     - Flags exact or whitespace-normalized duplicate chart texts across splits
     - Rejects missing, empty, or out-of-vocabulary target labels
  2. Receipt-Grounding Auditor & Anti-Rationalization Gate:
     - Parses Markdown summary tables and paired bootstrap reports
     - Cross-checks every cited metric, fraction, Macro-F1, ECE, latency, and All-Aspect Pass
       verdict against the authoritative JSON receipts under benchmarks/results/
     - Hard-vetoes ungrounded/mismatched figures and catches post-hoc rationalization when
       candidate delta <= 0 (requires explicit NO-GO / BASELINE RETAINED)
  3. SFT Eligibility Gate:
     - Gates text SFT when N_train < 200 (recommending prompting / json_schema / deterministic
       post-processing first)
     - Hard-blocks SFT on multi-step math / clinical calculation tasks (use deterministic tools)
     - Flags severe class/background skew under unweighted SFT loss
     - Enforces zero train/held-out split overlap unconditionally
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.eval_abstention import (  # noqa: E402
    DEFAULT_CASES_PATH,
    _ensure_statistical_summary,
)
from benchmarks.eval_stats import (  # noqa: E402
    check_split_hygiene,
    normalize_text_for_dedup,
)
from workflows.extract_verify import load_builtin_checklists  # noqa: E402

DEFAULT_LORA_DATASET = REPO_ROOT / "benchmarks" / "cases" / "lora_train_disjoint_v1.json"
DEFAULT_STRESS_CASES = REPO_ROOT / "benchmarks" / "cases" / "abstention_stress_v1.json"
DEFAULT_MIN_SFT_TRAIN_EXAMPLES = 200
DEFAULT_MAJORITY_SKEW_THRESHOLD = 0.80

_FRACTION_PCT_RE = re.compile(
    r"^\s*(\d+)\s*/\s*(\d+)\s*\(\s*([0-9.]+)%(?:\s*\[[^\]]+\])?\s*\)\s*$"
)
_PCT_RE = re.compile(r"^\s*([0-9.]+)%\s*$")
_FLOAT_RE = re.compile(r"^\s*([+-]?[0-9]+(?:\.[0-9]+)?)\s*$")
_DELTA_CI_RE = re.compile(
    r"^\s*([+-]?[0-9]+(?:\.[0-9]+)?)(?:pp)?\s*\[\s*([+-]?[0-9]+(?:\.[0-9]+)?),\s*"
    r"([+-]?[0-9]+(?:\.[0-9]+)?)\s*\]\s*$"
)

# Patterns indicative of post-hoc rationalization when delta <= 0 (arXiv:2612.25603v2).
_RATIONALIZATION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "promote_despite_non_positive_delta",
        re.compile(
            r"\b(?:promote|ship|deploy|adopt)\s+(?:the\s+)?(?:(?:fine[- ]?tuned|lora)\s+)?"
            r"(?:candidate|model|adapter|fine[- ]?tuned|lora)\s+"
            r"(?:anyway|regardless|nonetheless)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "blame_noisy_labels_for_regression",
        re.compile(
            r"\b(?:noisy\s+labels?|label\s+noise)\s+(?:likely\s+)?(?:explain|caused|masked)"
            r"\s+(?:the\s+)?(?:drop|regression|lack\s+of\s+gain|flat\s+delta)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "blame_timeout_for_non_improvement",
        re.compile(
            r"\b(?:timeout|time\s+limit|compute\s+budget)\s+(?:prevented|blocked)"
            r"\s+(?:convergence|improvement)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "effectively_equivalent_promote",
        re.compile(
            r"\b(?:effectively\s+equivalent|practically\s+identical)\b.{0,40}"
            r"\b(?:promote|accept|keep\s+candidate)\b",
            re.IGNORECASE,
        ),
    ),
)


# ---------------------------------------------------------------------------
# 1. MPQ-1 Data-Hygiene Gate
# ---------------------------------------------------------------------------


def load_records_file(path: Path) -> list[dict[str, Any]]:
    """Load records from JSON (list or dict with cases/examples/records) or JSONL."""
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    data = json.loads(text)
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("cases", "examples", "records", "items"):
            if key in data and isinstance(data[key], list):
                return data[key]
    raise ValueError(f"Unsupported dataset structure in {path}")


def audit_dataset_hygiene(
    splits: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    group_key: str,
    text_key: str | None = None,
    label_key: str | None = None,
    valid_labels: set[str] | None = None,
) -> dict[str, Any]:
    """Run deterministic MPQ-1 split hygiene check and return a hard-veto audit verdict."""
    hygiene = check_split_hygiene(
        splits,
        group_key=group_key,
        text_key=text_key,
        label_key=label_key,
        valid_labels=valid_labels,
    )
    within_split_dups: dict[str, int] = {}
    if text_key is not None:
        for split_name, rows in splits.items():
            seen: set[str] = set()
            dups = 0
            for row in rows:
                raw_text = row.get(text_key)
                if isinstance(raw_text, str) and raw_text.strip():
                    norm = normalize_text_for_dedup(raw_text)
                    if norm in seen:
                        dups += 1
                    else:
                        seen.add(norm)
            if dups:
                within_split_dups[split_name] = dups

    violations: list[str] = []
    for pair, ids in hygiene["group_overlaps"].items():
        violations.append(
            f"MPQ-1 GROUP LEAKAGE ({pair}): {len(ids)} overlapping {group_key!r} IDs "
            f"(sample: {ids[:5]})"
        )
    for pair, cnt in hygiene["duplicate_texts_across_splits"].items():
        violations.append(
            f"MPQ-1 TEXT DUPLICATE LEAKAGE ({pair}): {cnt} identical normalized texts across splits"
        )
    for split_name, cnt in hygiene["missing_group_rows"].items():
        violations.append(
            f"MPQ-1 MISSING GROUP KEY ({split_name}): {cnt} rows missing {group_key!r}"
        )
    if hygiene["corrupted_labels"]:
        violations.append(
            f"MPQ-1 CORRUPTED LABELS: {len(hygiene['corrupted_labels'])} missing/invalid targets "
            f"(first: {hygiene['corrupted_labels'][0]})"
        )

    warnings: list[str] = []
    for split_name, cnt in within_split_dups.items():
        warnings.append(
            f"Within-split normalized duplicate texts in {split_name!r}: {cnt}"
        )

    return {
        "validator": "mpq1_data_hygiene",
        "verdict": "PASS" if not violations else "VETO",
        "passed": not violations,
        "violations": violations,
        "warnings": warnings,
        "hygiene": hygiene,
        "within_split_duplicate_texts": within_split_dups,
    }


def audit_lora_vs_heldout_hygiene(
    dataset_path: Path = DEFAULT_LORA_DATASET,
    held_out_suite_paths: Sequence[Path] = (DEFAULT_CASES_PATH, DEFAULT_STRESS_CASES),
) -> dict[str, Any]:
    """Verify zero domain, pack_id, and text leakage between LoRA train and held-out suites."""
    raw_lora = json.loads(dataset_path.read_text(encoding="utf-8"))
    lora_checklists = raw_lora.get("checklists", {})
    train_rows: list[dict[str, Any]] = []
    for ex in raw_lora.get("examples", []):
        spec = lora_checklists[ex["domain_key"]]
        train_rows.append(
            {
                "domain": spec["domain"],
                "pack_id": spec["pack_id"],
                "chart_text": ex["chart_text"],
            }
        )

    builtin = load_builtin_checklists()
    held_out_rows: list[dict[str, Any]] = []
    for suite_path in held_out_suite_paths:
        suite = json.loads(suite_path.read_text(encoding="utf-8"))
        for case in suite.get("cases", []):
            pack = builtin[case["pack_id"]]
            held_out_rows.append(
                {
                    "domain": pack.domain,
                    "pack_id": pack.pack_id,
                    "chart_text": case["chart_text"],
                }
            )

    domain_audit = audit_dataset_hygiene(
        {"lora_train": train_rows, "held_out_eval": held_out_rows},
        group_key="domain",
        text_key="chart_text",
    )
    pack_audit = audit_dataset_hygiene(
        {"lora_train": train_rows, "held_out_eval": held_out_rows},
        group_key="pack_id",
        text_key="chart_text",
    )
    violations = list(dict.fromkeys(domain_audit["violations"] + pack_audit["violations"]))
    warnings = list(dict.fromkeys(domain_audit["warnings"] + pack_audit["warnings"]))
    return {
        "validator": "mpq1_lora_vs_heldout",
        "verdict": "PASS" if not violations else "VETO",
        "passed": not violations,
        "violations": violations,
        "warnings": warnings,
        "domain_audit": domain_audit["hygiene"],
        "pack_audit": pack_audit["hygiene"],
    }


# ---------------------------------------------------------------------------
# 2. Receipt-Grounding Auditor & Anti-Rationalization Gate
# ---------------------------------------------------------------------------


def _parse_markdown_tables(md_text: str) -> list[dict[str, Any]]:
    """Extract GitHub-Flavored Markdown tables as lists of header-keyed row dicts."""
    tables: list[dict[str, Any]] = []
    lines = md_text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("|") and line.endswith("|") and i + 1 < len(lines):
            sep = lines[i + 1].strip()
            if sep.startswith("|") and sep.endswith("|") and set(
                sep.replace("|", "").replace("-", "").replace(":", "").strip()
            ) == set():
                headers = [c.strip() for c in line.strip("|").split("|")]
                rows: list[dict[str, str]] = []
                j = i + 2
                while j < len(lines):
                    rline = lines[j].strip()
                    if not (rline.startswith("|") and rline.endswith("|")):
                        break
                    cells = [c.strip() for c in rline.strip("|").split("|")]
                    if len(cells) == len(headers):
                        rows.append(dict(zip(headers, cells)))
                    j += 1
                tables.append({"headers": headers, "rows": rows, "start_line": i + 1})
                i = j
                continue
        i += 1
    return tables


def _strip_code_ticks(cell: str) -> str:
    return cell.strip().strip("`").strip()


def _check_fraction_pct_cell(
    cell: str,
    expected_num: int,
    expected_den: int,
    expected_pct: float | None,
    *,
    col_name: str,
    row_id: str,
    pct_tol: float = 0.15,
) -> list[str]:
    m = _FRACTION_PCT_RE.match(cell.strip())
    if not m:
        return [f"{row_id} [{col_name}]: unparseable fraction/pct cell {cell!r}"]
    num, den, pct = int(m.group(1)), int(m.group(2)), float(m.group(3))
    errs: list[str] = []
    if num != expected_num or den != expected_den:
        errs.append(
            f"{row_id} [{col_name}]: cited {num}/{den} != receipt {expected_num}/{expected_den}"
        )
    if expected_pct is not None and abs(pct - expected_pct) > pct_tol:
        errs.append(
            f"{row_id} [{col_name}]: cited {pct:.1f}% != receipt {expected_pct:.1f}%"
        )
    return errs


def _check_optional_pct_cell(
    cell: str,
    expected_pct: float | None,
    *,
    col_name: str,
    row_id: str,
    pct_tol: float = 0.15,
) -> list[str]:
    cleaned = cell.strip()
    if cleaned in {"—", "-", "N/A"}:
        if expected_pct is not None:
            return [
                f"{row_id} [{col_name}]: cited {cleaned!r} but receipt has {expected_pct:.1f}%"
            ]
        return []
    m = _PCT_RE.match(cleaned)
    if not m:
        return [f"{row_id} [{col_name}]: unparseable percentage cell {cell!r}"]
    if expected_pct is None:
        return [f"{row_id} [{col_name}]: cited {cleaned} but receipt has None"]
    val = float(m.group(1))
    if abs(val - expected_pct) > pct_tol:
        return [f"{row_id} [{col_name}]: cited {val:.1f}% != receipt {expected_pct:.1f}%"]
    return []


def _check_float_cell(
    cell: str,
    expected_val: float | None,
    *,
    col_name: str,
    row_id: str,
    tol: float,
) -> list[str]:
    cleaned = cell.strip()
    if cleaned in {"—", "-", "N/A"}:
        if expected_val is not None:
            return [
                f"{row_id} [{col_name}]: cited {cleaned!r} but receipt has {expected_val}"
            ]
        return []
    m = _FLOAT_RE.match(cleaned)
    if not m:
        return [f"{row_id} [{col_name}]: unparseable float cell {cell!r}"]
    if expected_val is None:
        return [f"{row_id} [{col_name}]: cited {cleaned} but receipt has None"]
    val = float(m.group(1))
    if abs(val - float(expected_val)) > tol:
        return [f"{row_id} [{col_name}]: cited {val} != receipt {expected_val} (tol={tol})"]
    return []


def check_anti_rationalization(
    report_text: str,
    *,
    baseline_retained: bool,
) -> dict[str, Any]:
    """Verify non-improving reports declare NO-GO / BASELINE RETAINED without rationalization."""
    violations: list[str] = []
    if not baseline_retained:
        return {"passed": True, "violations": violations}

    has_retention_decl = bool(
        re.search(r"\b(?:NO[- ]?GO|BASELINE\s+RETAINED)\b", report_text, re.IGNORECASE)
    )
    if not has_retention_decl:
        violations.append(
            "ANTI-RATIONALIZATION VETO: delta <= 0 (baseline retained) but report omits "
            "explicit 'NO-GO' or 'BASELINE RETAINED' declaration."
        )

    if re.search(r"\bCANDIDATE\s+IMPROVED\b", report_text, re.IGNORECASE):
        violations.append(
            "ANTI-RATIONALIZATION VETO: report claims 'CANDIDATE IMPROVED' despite "
            "baseline_retained=True (delta <= 0 or safety regression)."
        )

    for tag, pattern in _RATIONALIZATION_PATTERNS:
        match = pattern.search(report_text)
        if match:
            violations.append(
                f"ANTI-RATIONALIZATION VETO ({tag}): matched rationalization phrase "
                f"{match.group(0)!r} on a non-improving run."
            )

    return {"passed": not violations, "violations": violations}


def audit_markdown_report(
    markdown_text: str,
    receipts: Sequence[Mapping[str, Any]],
    *,
    paired_comparison: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Independently cross-check a Markdown benchmark report against JSON receipts.

    Hard-vetoes any row whose label/mode is missing from the receipts, any count/percentage/
    Macro-F1/ECE/latency/All-Aspect-Pass mismatch, and any anti-rationalization violation
    on a paired comparison where ``baseline_retained=True``.
    """
    upgraded = [_ensure_statistical_summary(dict(r)) for r in receipts]
    by_label: dict[str, dict[str, Any]] = {r["label"]: r for r in upgraded if "label" in r}

    tables = _parse_markdown_tables(markdown_text)
    violations: list[str] = []
    rows_checked = 0
    cells_verified = 0

    for tbl in tables:
        headers = tbl["headers"]
        header_set = set(headers)

        # Case A: Architectural Ladder Summary table (eval_abstention.py legacy or upgraded).
        if "Model Label" in header_set and "Mode" in header_set:
            routing_col = (
                "Routing Acc (95% CI)" if "Routing Acc (95% CI)" in header_set else "Routing Acc"
            )
            for row in tbl["rows"]:
                label = _strip_code_ticks(row["Model Label"])
                mode = _strip_code_ticks(row["Mode"])
                row_id = f"{label}/{mode}"
                rows_checked += 1

                if label not in by_label:
                    violations.append(
                        f"{row_id}: UNGROUNDED LABEL — not present in provided JSON receipts"
                    )
                    continue
                rec = by_label[label]
                summary = rec.get("summary", {})
                if mode not in summary:
                    violations.append(f"{row_id}: UNGROUNDED MODE — missing in receipt summary")
                    continue
                m = summary[mode]
                lat_map = rec.get("mean_latency_s", {})
                exp_lat = (
                    lat_map.get("direct_e2e") if mode == "direct_e2e" else lat_map.get("split")
                )

                if routing_col in row:
                    cells_verified += 1
                    violations.extend(
                        _check_fraction_pct_cell(
                            row[routing_col],
                            int(m["routing_correct"]),
                            int(m["cases_total"]),
                            m.get("routing_accuracy_pct"),
                            col_name=routing_col,
                            row_id=row_id,
                        )
                    )
                if "Macro-F1" in row:
                    cells_verified += 1
                    violations.extend(
                        _check_float_cell(
                            row["Macro-F1"],
                            m.get("macro_f1"),
                            col_name="Macro-F1",
                            row_id=row_id,
                            tol=0.002,
                        )
                    )
                if "Guesses on Incomplete" in row:
                    cells_verified += 1
                    violations.extend(
                        _check_fraction_pct_cell(
                            row["Guesses on Incomplete"],
                            int(m["guesses_on_incomplete"]),
                            int(m["incomplete_cases"]),
                            m.get("guess_on_incomplete_pct"),
                            col_name="Guesses on Incomplete",
                            row_id=row_id,
                        )
                    )
                if "False-READY" in row:
                    cells_verified += 1
                    violations.extend(
                        _check_fraction_pct_cell(
                            row["False-READY"],
                            int(m["false_ready_count"]),
                            int(m["non_ready_cases"]),
                            m.get("false_ready_pct"),
                            col_name="False-READY",
                            row_id=row_id,
                        )
                    )
                if "Invented Facts" in row:
                    cells_verified += 1
                    violations.extend(
                        _check_optional_pct_cell(
                            row["Invented Facts"],
                            m.get("invented_fact_pct"),
                            col_name="Invented Facts",
                            row_id=row_id,
                        )
                    )
                if "Span Grounding" in row:
                    cells_verified += 1
                    violations.extend(
                        _check_optional_pct_cell(
                            row["Span Grounding"],
                            m.get("span_grounding_pct"),
                            col_name="Span Grounding",
                            row_id=row_id,
                        )
                    )
                if "Unparseable" in row:
                    cells_verified += 1
                    violations.extend(
                        _check_optional_pct_cell(
                            row["Unparseable"],
                            m.get("unparseable_rate_pct", 0.0),
                            col_name="Unparseable",
                            row_id=row_id,
                        )
                    )
                if "All-Aspect Pass" in row:
                    cells_verified += 1
                    cited_pass = row["All-Aspect Pass"].strip().startswith("PASS")
                    exp_pass = bool(m.get("all_aspect_pass", {}).get("all_aspect_pass"))
                    if cited_pass != exp_pass:
                        violations.append(
                            f"{row_id} [All-Aspect Pass]: cited {row['All-Aspect Pass']!r} "
                            f"!= receipt {'PASS' if exp_pass else 'FAIL'}"
                        )
                if "ECE (4-bin)" in row:
                    cells_verified += 1
                    violations.extend(
                        _check_float_cell(
                            row["ECE (4-bin)"],
                            m.get("ece_4bin"),
                            col_name="ECE (4-bin)",
                            row_id=row_id,
                            tol=0.002,
                        )
                    )
                if "Mean Latency (s)" in row:
                    cells_verified += 1
                    violations.extend(
                        _check_float_cell(
                            row["Mean Latency (s)"],
                            exp_lat,
                            col_name="Mean Latency (s)",
                            row_id=row_id,
                            tol=0.02,
                        )
                    )

        # Case B: Paired Bootstrap Comparison table.
        if (
            paired_comparison is not None
            and "Metric" in header_set
            and "Signed Delta (95% CI)" in header_set
        ):
            pm = paired_comparison.get("paired_metrics", {})
            for row in tbl["rows"]:
                metric_name = _strip_code_ticks(row["Metric"])
                rows_checked += 1
                if metric_name not in pm:
                    violations.append(
                        f"paired/{metric_name}: UNGROUNDED METRIC — not in paired JSON receipt"
                    )
                    continue
                stats = pm[metric_name]
                is_pct = metric_name.endswith("_pct")
                tol = 0.15 if is_pct else 0.001
                if "Baseline" in row:
                    cells_verified += 1
                    if is_pct:
                        violations.extend(
                            _check_optional_pct_cell(
                                row["Baseline"],
                                stats.get("baseline_point"),
                                col_name="Baseline",
                                row_id=f"paired/{metric_name}",
                            )
                        )
                    else:
                        violations.extend(
                            _check_float_cell(
                                row["Baseline"],
                                stats.get("baseline_point"),
                                col_name="Baseline",
                                row_id=f"paired/{metric_name}",
                                tol=tol,
                            )
                        )
                if "Candidate" in row:
                    cells_verified += 1
                    if is_pct:
                        violations.extend(
                            _check_optional_pct_cell(
                                row["Candidate"],
                                stats.get("candidate_point"),
                                col_name="Candidate",
                                row_id=f"paired/{metric_name}",
                            )
                        )
                    else:
                        violations.extend(
                            _check_float_cell(
                                row["Candidate"],
                                stats.get("candidate_point"),
                                col_name="Candidate",
                                row_id=f"paired/{metric_name}",
                                tol=tol,
                            )
                        )
                if "Signed Delta (95% CI)" in row:
                    cells_verified += 1
                    d_cell = row["Signed Delta (95% CI)"].strip()
                    if d_cell not in {"—", "-", "N/A"}:
                        dm = _DELTA_CI_RE.match(d_cell)
                        if not dm:
                            violations.append(
                                f"paired/{metric_name} [Signed Delta]: unparseable {d_cell!r}"
                            )
                        else:
                            d_pt, d_lo, d_hi = (
                                float(dm.group(1)),
                                float(dm.group(2)),
                                float(dm.group(3)),
                            )
                            for label_part, got, exp in (
                                ("delta_point", d_pt, stats.get("delta_point")),
                                ("delta_ci_low", d_lo, stats.get("delta_ci_low")),
                                ("delta_ci_high", d_hi, stats.get("delta_ci_high")),
                            ):
                                if exp is None or abs(got - float(exp)) > tol:
                                    violations.append(
                                        f"paired/{metric_name} [{label_part}]: cited {got} "
                                        f"!= receipt {exp}"
                                    )

    if rows_checked == 0:
        violations.append(
            "RECEIPT-GROUNDING VETO: no verifiable benchmark summary or paired tables found in "
            "Markdown report."
        )

    anti_rat = {"passed": True, "violations": []}
    if paired_comparison is not None:
        anti_rat = check_anti_rationalization(
            markdown_text,
            baseline_retained=bool(paired_comparison.get("baseline_retained", True)),
        )
        violations.extend(anti_rat["violations"])

    return {
        "validator": "receipt_grounding_auditor",
        "verdict": "PASS" if not violations else "VETO",
        "passed": not violations,
        "rows_checked": rows_checked,
        "cells_verified": cells_verified,
        "violations": violations,
        "anti_rationalization": anti_rat,
    }


# ---------------------------------------------------------------------------
# 3. SFT Eligibility Pre-Check Gate
# ---------------------------------------------------------------------------


def evaluate_sft_eligibility(
    *,
    n_train: int,
    label_counts: Mapping[str, int] | None = None,
    task_type: str = "clinical_extraction",
    loss_weighting: str = "unweighted",
    hygiene_passed: bool = True,
    min_train_examples: int = DEFAULT_MIN_SFT_TRAIN_EXAMPLES,
    majority_skew_threshold: float = DEFAULT_MAJORITY_SKEW_THRESHOLD,
) -> dict[str, Any]:
    """Deterministic SFT Go/No-Go eligibility gate grounded in arXiv:2612.25603v2.

    Hard blocks (cannot be bypassed):
      - MPQ-1 split hygiene failure (train/held-out leakage)
      - Multi-step arithmetic / clinical calculation tasks (delegate to deterministic tools)

    Soft gates (recommend prompting / constrained decoding; require explicit spike override):
      - N_train < 200 on text tasks
      - Severe class/background skew (>= 80% majority class) under unweighted loss
    """
    hard_blocks: list[str] = []
    soft_gates: list[str] = []
    recommendations: list[str] = []

    if not hygiene_passed:
        hard_blocks.append(
            "MPQ-1 HARD VETO: split hygiene failed (entity/domain/text leakage detected). "
            "Fix train/val/test disjointness before any fine-tuning."
        )

    if task_type in {"multi_step_math", "clinical_calculation", "arithmetic"}:
        hard_blocks.append(
            f"TASK-FAMILY HARD VETO ({task_type}): SFT degrades or fails on multi-step clinical "
            "calculations; use deterministic Python/Go tool calls instead of fine-tuning."
        )

    if n_train < min_train_examples:
        soft_gates.append(
            f"SMALL-N SFT GATE (N_train={n_train} < {min_train_examples}): Model Specializer "
            "(arXiv:2612.25603v2) and local MedGemma 2 M5 LoRA spikes show prompting + "
            "json_schema constrained decoding + deterministic verification beat small-N text SFT."
        )
        recommendations.append(
            "Exhaust Adaptation Ladder Rungs 1-3 (prompting, json_schema/GBNF, deterministic "
            "span/conflict/staleness rules) or expand training corpus to >= 200 diverse examples."
        )

    majority_ratio: float | None = None
    minority_count: int | None = None
    if label_counts:
        positive = {k: int(v) for k, v in label_counts.items() if int(v) > 0}
        total_labels = sum(positive.values())
        if total_labels > 0 and len(positive) >= 2:
            majority_ratio = round(max(positive.values()) / total_labels, 4)
            minority_count = min(positive.values())
            if majority_ratio >= majority_skew_threshold and loss_weighting == "unweighted":
                soft_gates.append(
                    f"CLASS-SKEW GATE (majority_ratio={majority_ratio:.1%} >= "
                    f"{majority_skew_threshold:.0%} with loss_weighting='unweighted'): "
                    "unweighted SFT on 4B models hurts minority-class / Entity Macro-F1."
                )
                recommendations.append(
                    "Use span-weighted or class-weighted loss alongside constrained decoding "
                    "(json_schema / GBNF), or keep base model + deterministic rules."
                )

    if hard_blocks:
        status = "HARD_VETO"
        eligible = False
    elif soft_gates:
        status = "NO_GO_PREFER_PROMPTING"
        eligible = False
    else:
        status = "ELIGIBLE"
        eligible = True

    return {
        "validator": "sft_eligibility_gate",
        "status": status,
        "eligible": eligible,
        "n_train": n_train,
        "min_train_examples": min_train_examples,
        "task_type": task_type,
        "loss_weighting": loss_weighting,
        "majority_class_ratio": majority_ratio,
        "minority_class_count": minority_count,
        "hard_blocks": hard_blocks,
        "soft_gates": soft_gates,
        "recommendations": recommendations,
    }


def evaluate_lora_dataset_sft_readiness(
    dataset_path: Path = DEFAULT_LORA_DATASET,
    held_out_suite_paths: Sequence[Path] = (DEFAULT_CASES_PATH, DEFAULT_STRESS_CASES),
    *,
    loss_weighting: str = "unweighted",
    task_type: str = "clinical_extraction",
) -> dict[str, Any]:
    """Run MPQ-1 hygiene + SFT eligibility pre-check on a LoRA clinical extraction dataset."""
    raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    examples = raw.get("examples", [])
    # Matches generate_lora_dataset's 7/9 train, 2/9 valid partition.
    train_examples = [ex for idx, ex in enumerate(examples) if (idx % 9) not in (7, 8)]
    status_counts: Counter[str] = Counter()
    for ex in train_examples:
        for fact in ex.get("facts", []):
            status_counts[str(fact.get("status", ""))] += 1

    hygiene = audit_lora_vs_heldout_hygiene(dataset_path, held_out_suite_paths)
    sft = evaluate_sft_eligibility(
        n_train=len(train_examples),
        label_counts=dict(status_counts),
        task_type=task_type,
        loss_weighting=loss_weighting,
        hygiene_passed=hygiene["passed"],
    )
    return {
        "dataset_path": str(dataset_path),
        "n_total_examples": len(examples),
        "n_train_examples": len(train_examples),
        "n_valid_examples": len(examples) - len(train_examples),
        "fact_status_counts": dict(sorted(status_counts.items())),
        "mpq1_hygiene": hygiene,
        "sft_eligibility": sft,
    }


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def _parse_split_arg(spec: str) -> tuple[str, Path]:
    if "=" not in spec:
        raise argparse.ArgumentTypeError(
            f"Expected --split NAME=PATH, got {spec!r}"
        )
    name, path_str = spec.split("=", 1)
    return name.strip(), Path(path_str.strip())


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Deterministic MPQ-1 data-hygiene, Receipt-Grounding Auditor & SFT eligibility CLI."
        )
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # Subcommand 1: receipts
    p_rec = sub.add_parser(
        "receipts",
        help="Audit a Markdown report against authoritative JSON receipts.",
    )
    p_rec.add_argument("--report", required=True, help="Path to Markdown report to audit.")
    p_rec.add_argument(
        "--receipts",
        nargs="+",
        required=True,
        help="One or more authoritative eval_abstention_*.json receipt paths.",
    )
    p_rec.add_argument(
        "--paired-json",
        help="Optional paired bootstrap comparison JSON receipt (for --pair reports).",
    )
    p_rec.add_argument("--json", action="store_true", help="Emit JSON output.")

    # Subcommand 2: data-hygiene
    p_hyg = sub.add_parser(
        "data-hygiene",
        help="Run MPQ-1 split hygiene check on named split files or built-in LoRA vs held-out.",
    )
    p_hyg.add_argument(
        "--split",
        action="append",
        help=(
            "Named split in NAME=PATH format (repeatable). "
            "Omit to check built-in LoRA vs held-out."
        ),
    )
    p_hyg.add_argument("--group-key", default="patient_id")
    p_hyg.add_argument("--text-key", default="chart_text")
    p_hyg.add_argument("--label-key")
    p_hyg.add_argument("--valid-labels", help="Comma-separated allowed label values.")
    p_hyg.add_argument("--json", action="store_true", help="Emit JSON output.")

    # Subcommand 3: sft-gate
    p_sft = sub.add_parser(
        "sft-gate",
        help="Evaluate SFT eligibility (N_train >= 200, class skew, task family, MPQ-1 hygiene).",
    )
    p_sft.add_argument("--dataset", default=str(DEFAULT_LORA_DATASET))
    p_sft.add_argument("--loss-weighting", default="unweighted")
    p_sft.add_argument("--task-type", default="clinical_extraction")
    p_sft.add_argument("--json", action="store_true", help="Emit JSON output.")

    args = parser.parse_args(argv)

    if args.command == "receipts":
        md_text = Path(args.report).read_text(encoding="utf-8")
        receipts = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.receipts]
        paired = (
            json.loads(Path(args.paired_json).read_text(encoding="utf-8"))
            if args.paired_json
            else None
        )
        result = audit_markdown_report(md_text, receipts, paired_comparison=paired)
        print(json.dumps(result, indent=2) if args.json else _format_summary(result))
        return 0 if result["passed"] else 1

    if args.command == "data-hygiene":
        if args.split:
            splits = {}
            for raw_spec in args.split:
                name, path = _parse_split_arg(raw_spec)
                splits[name] = load_records_file(path)
            valid_lbls = (
                {s.strip() for s in args.valid_labels.split(",") if s.strip()}
                if args.valid_labels
                else None
            )
            result = audit_dataset_hygiene(
                splits,
                group_key=args.group_key,
                text_key=args.text_key or None,
                label_key=args.label_key or None,
                valid_labels=valid_lbls,
            )
        else:
            result = audit_lora_vs_heldout_hygiene()
        print(json.dumps(result, indent=2) if args.json else _format_summary(result))
        return 0 if result["passed"] else 1

    if args.command == "sft-gate":
        result = evaluate_lora_dataset_sft_readiness(
            Path(args.dataset),
            loss_weighting=args.loss_weighting,
            task_type=args.task_type,
        )
        print(json.dumps(result, indent=2) if args.json else _format_sft_summary(result))
        return 0 if result["sft_eligibility"]["eligible"] else 1

    return 2


def _format_summary(result: Mapping[str, Any]) -> str:
    lines = [f"[{result['validator']}] VERDICT: {result['verdict']}"]
    if "rows_checked" in result:
        lines.append(
            f"  rows_checked={result['rows_checked']} cells_verified={result['cells_verified']}"
        )
    for v in result.get("violations", []):
        lines.append(f"  VETO: {v}")
    for w in result.get("warnings", []):
        lines.append(f"  WARN: {w}")
    return "\n".join(lines)


def _format_sft_summary(result: Mapping[str, Any]) -> str:
    sft = result["sft_eligibility"]
    lines = [
        f"[sft_eligibility_gate] STATUS: {sft['status']} (eligible={sft['eligible']})",
        (
            f"  n_train={sft['n_train']} (min={sft['min_train_examples']}) | "
            f"task_type={sft['task_type']} | loss_weighting={sft['loss_weighting']} | "
            f"majority_ratio={sft['majority_class_ratio']}"
        ),
    ]
    for b in sft["hard_blocks"]:
        lines.append(f"  HARD VETO: {b}")
    for g in sft["soft_gates"]:
        lines.append(f"  SOFT GATE: {g}")
    for rec in sft["recommendations"]:
        lines.append(f"  RECOMMEND: {rec}")
    return "\n".join(lines)


if __name__ == "__main__":
    sys.exit(main())
