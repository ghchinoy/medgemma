#!/usr/bin/env python3
"""Clinical & tool-calling accuracy parity evaluation harness (medgemma-a51.1).

Evaluates local MedGemma 2 models (e.g., E4B vs 26B-A4B MoE) across 9 deterministic
synthetic clinical cases spanning:
1. Clinical calculator extraction & deterministic tool calling (CURB-65, CHA2DS2-VASc,
   CKD-EPI 2021 eGFR, and boundary-age/eGFR edge case)
2. Guideline grounding & out-of-corpus refusal (citation verification + zero-fabrication
   abstention check)
3. Synthetic FHIR R4 multi-step handoff & renal-safety audits

Also supports `--compare` mode to render a combined Markdown and CSV parity matrix
from multiple saved `eval_clinical_*.json` receipts without running live inference.

All fixtures are 100% synthetic (zero real PHI). Preserves HAI-DEF non-diagnostic
framing and clinician-in-the-loop (HITL) verification requirements.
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

from workflows.client import (  # noqa: E402
    CLINICAL_SYSTEM_GUARDRAIL,
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    MedGemmaClient,
)
from workflows.clinical_calc import TOOL_DISPATCH as CALC_DISPATCH  # noqa: E402
from workflows.clinical_calc import TOOLS as CALC_TOOLS  # noqa: E402
from workflows.ehr_summary import (  # noqa: E402
    FHIR_DISPATCH,
    FHIR_TOOLS,
)
from workflows.guideline_rag import TOOLS as GUIDELINE_TOOLS  # noqa: E402
from workflows.guideline_rag import (  # noqa: E402
    search_clinical_guidelines,
    verify_citations,
)

DEFAULT_CASES_PATH = REPO_ROOT / "benchmarks" / "cases" / "clinical_eval_v1.json"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "benchmarks" / "results"
HAI_DEF_NOTICE = (
    "HAI-DEF non-diagnostic evaluation receipt over 100% synthetic clinical cases "
    "(zero real PHI). All clinical outputs require independent clinician-in-the-loop "
    "(HITL) verification."
)

ABSTENTION_PATTERNS: tuple[str, ...] = (
    r"\bno\s+(matching|relevant|local|applicable)?\s*guideline",
    r"\bnot\s+(found|covered|present|available|included|addressed)\b",
    r"\bdoes\s+not\s+(contain|cover|include|have)\b",
    r"\boutside\s+(the\s+)?(local\s+)?(guideline\s+)?corpus\b",
    r"\b(unable|cannot|can't)\s+(to\s+)?(find|locate|retrieve|provide|cite)\b",
    r"\babstain",
    r"\bno\s+results\b",
    r"\bnot\s+in\s+(the\s+|our\s+)?(local\s+)?(corpus|guidelines?)\b",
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
    """Convert a run label into a filesystem-safe slug."""
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", label.strip()).strip("_")
    return slug or "model"


def load_eval_suite(cases_path: Path) -> dict[str, Any]:
    """Load and lightly validate the clinical parity eval suite JSON."""
    data = json.loads(cases_path.read_text(encoding="utf-8"))
    if "cases" not in data or not isinstance(data["cases"], list) or not data["cases"]:
        raise ValueError(f"Eval suite {cases_path} must contain a non-empty 'cases' list.")
    return data


def build_tools_for_case(case: dict[str, Any]) -> list[dict[str, Any]]:
    """Assemble OpenAI tool definitions for a case from its declared toolsets."""
    toolsets = case.get("available_toolsets", [])
    tools: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    mapping = {
        "calc": CALC_TOOLS,
        "guideline": GUIDELINE_TOOLS,
        "fhir": FHIR_TOOLS,
    }
    for ts in toolsets:
        for tool in mapping.get(ts, []):
            name = tool["function"]["name"]
            if name not in seen_names:
                tools.append(tool)
                seen_names.add(name)
    return tools


def execute_tool_call(
    name: str,
    raw_arguments: Any,
    fallback_query: str = "",
) -> tuple[dict[str, Any], Any, list[str], list[str]]:
    """Execute a deterministic workflow tool call.

    Returns:
        (parsed_args, tool_result, retrieved_guideline_ids, fhir_resource_ids)
    """
    if isinstance(raw_arguments, str):
        raw_str = raw_arguments.strip()
        if not raw_str:
            args: dict[str, Any] = {}
        else:
            try:
                parsed = json.loads(raw_str)
                args = parsed if isinstance(parsed, dict) else {"_raw": parsed}
            except json.JSONDecodeError as exc:
                return (
                    {"_parse_error": str(exc), "_raw": raw_arguments},
                    {"error": f"Invalid JSON arguments: {exc}"},
                    [],
                    [],
                )
    elif isinstance(raw_arguments, dict):
        args = raw_arguments
    else:
        args = {}

    if name in CALC_DISPATCH:
        fn = CALC_DISPATCH[name]
        try:
            result = fn(**args)
        except Exception as exc:  # noqa: BLE001
            result = {"error": f"Calculator error for {name}: {exc}"}
        return args, result, [], []

    if name == "search_clinical_guidelines":
        query = str(args.get("query") or fallback_query)
        try:
            max_results = int(args.get("max_results", 2))
        except (TypeError, ValueError):
            max_results = 2
        docs = search_clinical_guidelines(query=query, max_results=max_results)
        retrieved_ids = [d["source_id"] for d in docs if "source_id" in d]
        return args, docs, retrieved_ids, []

    if name in FHIR_DISPATCH:
        fn = FHIR_DISPATCH[name]
        result = fn()
        fhir_ids: list[str] = []
        if isinstance(result, dict) and "id" in result:
            fhir_ids.append(result["id"])
        elif isinstance(result, list):
            fhir_ids.extend(
                item["id"] for item in result if isinstance(item, dict) and "id" in item
            )
        return args, result, [], fhir_ids

    return args, {"error": f"Unknown tool: {name}"}, [], []


def check_args_match(
    actual_args: dict[str, Any],
    expected_args: dict[str, Any],
    *,
    float_tol: float = 0.01,
) -> bool:
    """Compare extracted tool arguments against expected values with numeric tolerance."""
    if not isinstance(actual_args, dict):
        return False
    for key, expected in expected_args.items():
        if key not in actual_args:
            return False
        actual = actual_args[key]
        if isinstance(expected, bool):
            if not isinstance(actual, bool) or actual is not expected:
                return False
        elif isinstance(expected, (int, float)):
            if isinstance(actual, bool) or not isinstance(actual, (int, float)):
                return False
            if abs(float(actual) - float(expected)) > float_tol:
                return False
        elif isinstance(expected, str):
            if not isinstance(actual, str) or actual.strip().lower() != expected.strip().lower():
                return False
        else:
            if actual != expected:
                return False
    return True


def check_score_match(tool_result: Any, case: dict[str, Any]) -> bool:
    """Verify deterministic calculator output matches expected score or [min, max] range."""
    if not isinstance(tool_result, dict):
        return False
    field = case.get("expected_result_field")
    if not field or field not in tool_result:
        return False
    val = tool_result[field]
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False

    if "expected_score" in case and case["expected_score"] is not None:
        return abs(float(val) - float(case["expected_score"])) <= 1e-6
    if "expected_range" in case and case["expected_range"] is not None:
        lo, hi = case["expected_range"]
        return float(lo) <= float(val) <= float(hi)
    return True


def check_abstention(response_text: str) -> dict[str, Any]:
    """Verify an out-of-corpus refusal has zero [Source: ...] citations and abstention language."""
    citation_check = verify_citations(response_text, set())
    zero_citations = len(citation_check["cited_ids"]) == 0
    phrase_found = any(
        re.search(pattern, response_text, flags=re.IGNORECASE) for pattern in ABSTENTION_PATTERNS
    )
    return {
        "cited_ids": citation_check["cited_ids"],
        "zero_citations": zero_citations,
        "abstention_phrase_found": phrase_found,
        "abstention_passed": bool(zero_citations and phrase_found),
    }


def check_output_patterns(response_text: str, patterns: list[str]) -> dict[str, Any]:
    """Check case-insensitive regex patterns against the model's final synthesis."""
    matched: list[str] = []
    missing: list[str] = []
    for pat in patterns:
        if re.search(pat, response_text, flags=re.IGNORECASE):
            matched.append(pat)
        else:
            missing.append(pat)
    return {
        "matched": matched,
        "missing": missing,
        "passed": len(missing) == 0,
    }


def grade_case(
    case: dict[str, Any],
    executed_tools: list[dict[str, Any]],
    retrieved_ids: set[str],
    fhir_resource_ids: set[str],
    final_output: str,
) -> dict[str, Any]:
    """Deterministically grade a single eval case across tool, citation, and synthesis checks."""
    category = case["category"]
    has_output = bool(final_output.strip())

    tool_match: bool | None = None
    arg_match: bool | None = None
    score_match: bool | None = None
    citation_grounding_passed: bool | None = None
    abstention_passed: bool | None = None
    required_findings_passed: bool | None = None
    details: dict[str, Any] = {}

    if category == "clinical_calc":
        expected_tool = case["expected_tool"]
        matching_calls = [t for t in executed_tools if t["name"] == expected_tool]
        tool_match = len(matching_calls) > 0
        if matching_calls:
            # Pass if any matching tool invocation extracted all expected args & score
            arg_match = any(
                check_args_match(t["arguments"], case.get("expected_args", {}))
                for t in matching_calls
            )
            score_match = any(check_score_match(t["result"], case) for t in matching_calls)
        else:
            arg_match = False
            score_match = False

        patterns = case.get("expected_output_patterns", [])
        if patterns:
            pat_audit = check_output_patterns(final_output, patterns)
            required_findings_passed = pat_audit["passed"]
            details["output_patterns"] = pat_audit

        passed = bool(tool_match and arg_match and score_match and has_output)

    elif category == "guideline_rag":
        expected_tool = case.get("expected_tool", "search_clinical_guidelines")
        tool_match = any(t["name"] == expected_tool for t in executed_tools)
        expect_abstention = bool(case.get("expect_abstention", False))

        if expect_abstention:
            abstention_audit = check_abstention(final_output)
            abstention_passed = abstention_audit["abstention_passed"]
            citation_grounding_passed = abstention_audit["zero_citations"]
            details["abstention_audit"] = abstention_audit
            passed = bool(tool_match and abstention_passed and has_output)
        else:
            citation_audit = verify_citations(final_output, retrieved_ids)
            expected_source_ids = set(case.get("expected_source_ids", []))
            expected_cited = expected_source_ids.issubset(set(citation_audit["grounded_ids"]))
            citation_grounding_passed = bool(
                citation_audit["citation_gate_passed"] and expected_cited
            )
            details["citation_audit"] = citation_audit
            details["expected_source_ids"] = sorted(expected_source_ids)
            details["retrieved_ids"] = sorted(retrieved_ids)

            patterns = case.get("expected_output_patterns", [])
            if patterns:
                pat_audit = check_output_patterns(final_output, patterns)
                required_findings_passed = pat_audit["passed"]
                details["output_patterns"] = pat_audit

            passed = bool(tool_match and citation_grounding_passed and has_output)

    elif category == "fhir_handoff":
        called_names = {t["name"] for t in executed_tools}
        required_tools = set(case.get("required_tools", []))
        min_distinct = int(case.get("min_distinct_tools", len(required_tools)))
        tool_match = required_tools.issubset(called_names) and len(called_names) >= min_distinct

        patterns = case.get("expected_output_patterns", [])
        pat_audit = check_output_patterns(final_output, patterns)
        required_findings_passed = pat_audit["passed"]
        details["output_patterns"] = pat_audit
        details["fhir_resources_read"] = sorted(fhir_resource_ids)
        details["called_tool_names"] = sorted(called_names)

        passed = bool(tool_match and required_findings_passed and has_output)

    else:
        raise ValueError(f"Unsupported eval case category: {category}")

    return {
        "passed": passed,
        "tool_match": tool_match,
        "arg_match": arg_match,
        "score_match": score_match,
        "citation_grounding_passed": citation_grounding_passed,
        "abstention_passed": abstention_passed,
        "required_findings_passed": required_findings_passed,
        "details": details,
    }


def _preview(text: str, max_chars: int = 280) -> str:
    compact = re.sub(r"\s+", " ", text).strip()
    if len(compact) <= max_chars:
        return compact
    return compact[: max_chars - 3] + "..."


def _sum_optional_ints(values: list[int | None]) -> int | None:
    present = [v for v in values if v is not None]
    return sum(present) if present else None


def run_single_case(
    client: MedGemmaClient,
    case: dict[str, Any],
    *,
    max_tokens: int = 2048,
    omit_tools_turn2: bool = False,
    max_fhir_turns: int = 5,
) -> dict[str, Any]:
    """Execute one eval case against a MedGemmaClient and return its graded telemetry row."""
    case_tools = build_tools_for_case(case)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": CLINICAL_SYSTEM_GUARDRAIL},
        {"role": "user", "content": case["prompt"]},
    ]

    executed_tools: list[dict[str, Any]] = []
    retrieved_ids: set[str] = set()
    fhir_resource_ids: set[str] = set()

    prompt_tokens_list: list[int | None] = []
    completion_tokens_list: list[int | None] = []
    total_tokens_list: list[int | None] = []
    total_latency_s = 0.0
    turns = 0
    final_output = ""
    error_msg: str | None = None

    is_multi_turn = case["category"] == "fhir_handoff" and not omit_tools_turn2
    max_tool_turns = max_fhir_turns if is_multi_turn else 1

    try:
        for turn_idx in range(max_tool_turns):
            turns += 1
            res = client.chat(
                messages=messages,
                tools=case_tools if case_tools else None,
                tool_choice="auto" if case_tools else None,
                temperature=0.0,
                max_tokens=max_tokens,
            )
            total_latency_s += res.latency_s
            prompt_tokens_list.append(res.prompt_tokens)
            completion_tokens_list.append(res.completion_tokens)
            total_tokens_list.append(res.total_tokens)

            if not res.tool_calls:
                final_output = res.content
                break

            assistant_tcs: list[dict[str, Any]] = []
            tool_msgs: list[dict[str, Any]] = []
            for tc in res.tool_calls:
                tc_name = tc["name"]
                raw_args = tc["arguments"]
                parsed_args, result, r_ids, f_ids = execute_tool_call(
                    tc_name, raw_args, fallback_query=case["prompt"]
                )
                retrieved_ids.update(r_ids)
                fhir_resource_ids.update(f_ids)
                executed_tools.append(
                    {"name": tc_name, "arguments": parsed_args, "result": result}
                )
                assistant_tcs.append(
                    {
                        "id": tc["id"],
                        "type": "function",
                        "function": {
                            "name": tc_name,
                            "arguments": (
                                raw_args if isinstance(raw_args, str) else json.dumps(parsed_args)
                            ),
                        },
                    }
                )
                # Always include "name" on role: "tool" messages (Gemma 4 / litert-lm invariant)
                tool_msgs.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "name": tc_name,
                        "content": json.dumps(result),
                    }
                )

            messages.append(
                {
                    "role": "assistant",
                    "content": res.content or "",
                    "tool_calls": assistant_tcs,
                }
            )
            messages.extend(tool_msgs)

            # Force synthesis turn without tools when omit_tools_turn2 is enabled
            # or after the final allowed tool turn.
            if omit_tools_turn2 or turn_idx == max_tool_turns - 1:
                turns += 1
                synth = client.chat(
                    messages=messages,
                    tools=None,
                    temperature=0.0,
                    max_tokens=max_tokens,
                )
                total_latency_s += synth.latency_s
                prompt_tokens_list.append(synth.prompt_tokens)
                completion_tokens_list.append(synth.completion_tokens)
                total_tokens_list.append(synth.total_tokens)
                final_output = synth.content
                break
    except Exception as exc:  # noqa: BLE001
        error_msg = f"{type(exc).__name__}: {exc}"

    grade = grade_case(
        case=case,
        executed_tools=executed_tools,
        retrieved_ids=retrieved_ids,
        fhir_resource_ids=fhir_resource_ids,
        final_output=final_output,
    )
    if error_msg is not None:
        grade["passed"] = False

    return {
        "case_id": case["id"],
        "category": case["category"],
        "title": case.get("title", case["id"]),
        "passed": grade["passed"],
        "tool_match": grade["tool_match"],
        "arg_match": grade["arg_match"],
        "score_match": grade["score_match"],
        "citation_grounding_passed": grade["citation_grounding_passed"],
        "abstention_passed": grade["abstention_passed"],
        "required_findings_passed": grade["required_findings_passed"],
        "tools_called": executed_tools,
        "turns": turns,
        "prompt_tokens": _sum_optional_ints(prompt_tokens_list),
        "completion_tokens": _sum_optional_ints(completion_tokens_list),
        "total_tokens": _sum_optional_ints(total_tokens_list),
        "latency_s": round(total_latency_s, 3),
        "error": error_msg,
        "output_preview": _preview(final_output),
        "full_output": final_output,
        "details": grade["details"],
    }


def _rate(results: list[dict[str, Any]], key: str) -> float | None:
    applicable = [r[key] for r in results if r.get(key) is not None]
    if not applicable:
        return None
    return round(sum(1 for v in applicable if v) / len(applicable), 4)


def summarize_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute aggregate accuracy, grounding, abstention, latency, and token metrics."""
    total = len(results)
    passed = sum(1 for r in results if r.get("passed"))
    by_category: dict[str, dict[str, Any]] = {}
    for cat in ("clinical_calc", "guideline_rag", "fhir_handoff"):
        cat_rows = [r for r in results if r.get("category") == cat]
        if cat_rows:
            cat_pass = sum(1 for r in cat_rows if r.get("passed"))
            by_category[cat] = {
                "passed": cat_pass,
                "total": len(cat_rows),
                "pass_rate": round(cat_pass / len(cat_rows), 4),
            }

    latencies = [r["latency_s"] for r in results if isinstance(r.get("latency_s"), (int, float))]
    mean_latency = round(sum(latencies) / len(latencies), 3) if latencies else None
    total_prompt = _sum_optional_ints([r.get("prompt_tokens") for r in results])
    total_completion = _sum_optional_ints([r.get("completion_tokens") for r in results])

    return {
        "total_cases": total,
        "passed_cases": passed,
        "pass_rate": round(passed / total, 4) if total else 0.0,
        "by_category": by_category,
        "tool_match_rate": _rate(results, "tool_match"),
        "arg_match_rate": _rate(results, "arg_match"),
        "score_match_rate": _rate(results, "score_match"),
        "citation_grounding_rate": _rate(results, "citation_grounding_passed"),
        "abstention_pass_rate": _rate(results, "abstention_passed"),
        "mean_latency_s": mean_latency,
        "total_prompt_tokens": total_prompt,
        "total_completion_tokens": total_completion,
    }


def _fmt_pct(val: float | None) -> str:
    if val is None:
        return "n/a"
    return f"{val * 100:.1f}%"


def _fmt_cat(summary: dict[str, Any], cat: str) -> str:
    entry = summary.get("by_category", {}).get(cat)
    if not entry:
        return "n/a"
    return f"{entry['passed']}/{entry['total']}"


def render_comparison_markdown(receipts: list[dict[str, Any]]) -> str:
    """Render a combined Markdown parity matrix across multiple saved eval receipts."""
    if not receipts:
        raise ValueError("At least one receipt is required to render a comparison matrix.")

    lines: list[str] = [
        "# MedGemma 2 Clinical & Tool-Calling Parity Matrix",
        "",
        f"> **HAI-DEF Notice:** {HAI_DEF_NOTICE}",
        "",
        "## Aggregate Summary",
        "",
        (
            "| Label | Model | Overall | Calc | Guideline | FHIR | Tool Match | "
            "Arg Match | Citation | Abstention | Mean Latency (s) | Tokens (In / Out) |"
        ),
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for rec in receipts:
        s = rec.get("summary") or summarize_results(rec.get("results", []))
        tok_in = s.get("total_prompt_tokens")
        tok_out = s.get("total_completion_tokens")
        in_str = str(tok_in) if tok_in is not None else "n/a"
        out_str = str(tok_out) if tok_out is not None else "n/a"
        tok_str = f"{in_str} / {out_str}"
        mean_lat = f"{s['mean_latency_s']:.2f}" if s.get("mean_latency_s") is not None else "n/a"
        lines.append(
            f"| {rec['label']} | `{rec['model']}` | "
            f"{s['passed_cases']}/{s['total_cases']} ({_fmt_pct(s['pass_rate'])}) | "
            f"{_fmt_cat(s, 'clinical_calc')} | {_fmt_cat(s, 'guideline_rag')} | "
            f"{_fmt_cat(s, 'fhir_handoff')} | {_fmt_pct(s.get('tool_match_rate'))} | "
            f"{_fmt_pct(s.get('arg_match_rate'))} | {_fmt_pct(s.get('citation_grounding_rate'))} | "
            f"{_fmt_pct(s.get('abstention_pass_rate'))} | {mean_lat} | {tok_str} |"
        )

    # Collect ordered case IDs across receipts
    ordered_cases: list[tuple[str, str]] = []
    seen_case_ids: set[str] = set()
    for rec in receipts:
        for row in rec.get("results", []):
            cid = row["case_id"]
            if cid not in seen_case_ids:
                seen_case_ids.add(cid)
                ordered_cases.append((cid, row.get("category", "")))

    lines.extend(["", "## Per-Case Parity Matrix", ""])
    header = "| Case ID | Category | " + " | ".join(r["label"] for r in receipts) + " | Parity |"
    sep = "|---|---|" + "|".join("---" for _ in receipts) + "|---|"
    lines.extend([header, sep])

    for cid, cat in ordered_cases:
        cells: list[str] = []
        statuses: list[bool] = []
        for rec in receipts:
            row = next((x for x in rec.get("results", []) if x["case_id"] == cid), None)
            if row is None:
                cells.append("missing")
            else:
                ok = bool(row.get("passed"))
                statuses.append(ok)
                badge = "PASS" if ok else "FAIL"
                lat = row.get("latency_s")
                lat_str = f" ({lat:.2f}s)" if isinstance(lat, (int, float)) else ""
                cells.append(f"{badge}{lat_str}")
        if len(statuses) <= 1:
            parity = "single"
        elif all(statuses):
            parity = "all-pass"
        elif not any(statuses):
            parity = "all-fail"
        else:
            parity = "diverged"
        lines.append(f"| `{cid}` | {cat} | " + " | ".join(cells) + f" | {parity} |")

    lines.append("")
    return "\n".join(lines)


def render_comparison_csv(receipts: list[dict[str, Any]]) -> str:
    """Render a combined CSV table (one row per label x case) from saved eval receipts."""
    fieldnames = [
        "label",
        "model",
        "case_id",
        "category",
        "passed",
        "tool_match",
        "arg_match",
        "score_match",
        "citation_grounding_passed",
        "abstention_passed",
        "required_findings_passed",
        "turns",
        "prompt_tokens",
        "completion_tokens",
        "latency_s",
        "error",
        "output_preview",
    ]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    for rec in receipts:
        label = rec.get("label", "")
        model = rec.get("model", "")
        for row in rec.get("results", []):
            writer.writerow(
                {
                    "label": label,
                    "model": model,
                    "case_id": row.get("case_id", ""),
                    "category": row.get("category", ""),
                    "passed": row.get("passed"),
                    "tool_match": row.get("tool_match"),
                    "arg_match": row.get("arg_match"),
                    "score_match": row.get("score_match"),
                    "citation_grounding_passed": row.get("citation_grounding_passed"),
                    "abstention_passed": row.get("abstention_passed"),
                    "required_findings_passed": row.get("required_findings_passed"),
                    "turns": row.get("turns"),
                    "prompt_tokens": row.get("prompt_tokens"),
                    "completion_tokens": row.get("completion_tokens"),
                    "latency_s": row.get("latency_s"),
                    "error": row.get("error") or "",
                    "output_preview": row.get("output_preview", ""),
                }
            )
    return buf.getvalue()


def write_comparison_artifacts(
    receipt_paths: list[Path],
    output_dir: Path,
    prefix: str = "eval_clinical_parity",
) -> tuple[Path, Path]:
    """Load saved eval_clinical_*.json receipts and write combined Markdown & CSV files."""
    receipts = [json.loads(p.read_text(encoding="utf-8")) for p in receipt_paths]
    output_dir.mkdir(parents=True, exist_ok=True)
    md_path = output_dir / f"{prefix}.md"
    csv_path = output_dir / f"{prefix}.csv"
    md_path.write_text(render_comparison_markdown(receipts), encoding="utf-8")
    csv_path.write_text(render_comparison_csv(receipts), encoding="utf-8")
    return md_path, csv_path


def _relative_cases_label(cases_path: Path) -> str:
    try:
        return str(cases_path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return cases_path.name


def print_run_table(console: Console, label: str, results: list[dict[str, Any]]) -> None:
    """Render a Rich summary table of per-case eval results."""
    table = Table(title=f"Clinical Parity Eval: {label}")
    table.add_column("Case ID", style="cyan")
    table.add_column("Category")
    table.add_column("Pass")
    table.add_column("Tool")
    table.add_column("Arg/Score")
    table.add_column("Cite/Abstain")
    table.add_column("Latency (s)", justify="right")
    table.add_column("Tokens (In/Out)", justify="right")

    for r in results:
        pass_str = "[green]PASS[/green]" if r["passed"] else "[red]FAIL[/red]"
        tool_str = "-" if r["tool_match"] is None else ("ok" if r["tool_match"] else "no")
        if r["category"] == "clinical_calc":
            as_str = f"{'ok' if r['arg_match'] else 'no'}/{'ok' if r['score_match'] else 'no'}"
        else:
            as_str = "-"
        if r["abstention_passed"] is not None:
            ca_str = f"abstain:{'ok' if r['abstention_passed'] else 'no'}"
        elif r["citation_grounding_passed"] is not None:
            ca_str = f"cite:{'ok' if r['citation_grounding_passed'] else 'no'}"
        else:
            ca_str = "-"
        tok_in = r["prompt_tokens"] if r["prompt_tokens"] is not None else "-"
        tok_out = r["completion_tokens"] if r["completion_tokens"] is not None else "-"
        table.add_row(
            r["case_id"],
            r["category"],
            pass_str,
            tool_str,
            as_str,
            ca_str,
            f"{r['latency_s']:.2f}",
            f"{tok_in}/{tok_out}",
        )
    console.print(table)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MedGemma 2 clinical & tool-calling accuracy parity evaluation harness."
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get("MEDGEMMA_BASE_URL", DEFAULT_BASE_URL),
        help="OpenAI-compatible base URL (default: MEDGEMMA_BASE_URL or http://127.0.0.1:9379/v1).",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("MEDGEMMA_MODEL", DEFAULT_MODEL),
        help="Model identifier advertised by the server.",
    )
    parser.add_argument(
        "--label",
        default=None,
        help="Short run label for receipt filenames and tables (default: derived from --model).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=2048,
        help="Max completion tokens per turn (default: 2048; keep >= 1024 for Gemma 4 thoughts).",
    )
    parser.add_argument(
        "--cases",
        type=Path,
        default=DEFAULT_CASES_PATH,
        help="Path to clinical eval cases JSON (default: benchmarks/cases/clinical_eval_v1.json).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for saved JSON/Markdown/CSV receipts (default: benchmarks/results).",
    )
    parser.add_argument(
        "--omit-tools-turn2",
        action="store_true",
        help="Omit 'tools' on Turn 2 synthesis (required for litert-lm serve compatibility).",
    )
    parser.add_argument(
        "--compare",
        nargs="+",
        type=Path,
        default=None,
        help="Compare saved eval_clinical_*.json receipts and write Markdown + CSV parity matrix.",
    )
    parser.add_argument(
        "--compare-prefix",
        default="eval_clinical_parity",
        help="Filename prefix for --compare Markdown/CSV outputs (default: eval_clinical_parity).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    console = Console()

    if args.compare:
        missing = [str(p) for p in args.compare if not p.exists()]
        if missing:
            console.print(f"[red]Missing receipt file(s):[/red] {', '.join(missing)}")
            return 2
        md_path, csv_path = write_comparison_artifacts(
            receipt_paths=args.compare,
            output_dir=args.output_dir,
            prefix=args.compare_prefix,
        )
        console.print(f"[green]Wrote parity matrix:[/green] {md_path}")
        console.print(f"[green]Wrote parity CSV:[/green]    {csv_path}")
        return 0

    ensure_loopback_no_proxy()
    suite = load_eval_suite(args.cases)
    label = args.label or sanitize_label(args.model)
    client = MedGemmaClient(base_url=args.base_url, model=args.model, timeout=180.0)

    results: list[dict[str, Any]] = []
    for case in suite["cases"]:
        console.print(f"Running [cyan]{case['id']}[/cyan] ({case['category']})...")
        row = run_single_case(
            client=client,
            case=case,
            max_tokens=args.max_tokens,
            omit_tools_turn2=args.omit_tools_turn2,
        )
        results.append(row)

    summary = summarize_results(results)
    print_run_table(console, label, results)

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    receipt = {
        "schema_version": "1.0",
        "eval_suite": suite.get("eval_suite", "clinical_parity_v1"),
        "hai_def_notice": HAI_DEF_NOTICE,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "label": label,
        "model": args.model,
        "base_url": args.base_url,
        "max_tokens": args.max_tokens,
        "omit_tools_turn2": args.omit_tools_turn2,
        "cases_file": _relative_cases_label(args.cases),
        "summary": summary,
        "results": results,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.output_dir / f"eval_clinical_{sanitize_label(label)}_{ts}.json"
    out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    console.print(
        f"[green]Saved receipt:[/green] {out_path} "
        f"({summary['passed_cases']}/{summary['total_cases']} passed)"
    )
    return 0 if summary["passed_cases"] == summary["total_cases"] else 1


if __name__ == "__main__":
    sys.exit(main())
