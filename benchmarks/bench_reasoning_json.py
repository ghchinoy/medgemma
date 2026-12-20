#!/usr/bin/env python3
"""Reasoning-budget & structured-JSON optimization benchmark (medgemma-1em).

Evaluates two serving-optimization levers on the 6-case hard clinical stress suite
(`benchmarks/cases/abstention_stress_v1.json`, 24 criteria) using the deterministic
Extract-Cite-Abstain + Span-Gate + Conflict/Recency verifier (`workflows/extract_verify.py`):

1. `litert-thinking`: Sweeps `litert-lm` v0.21 `--thinking-budget` (`0`, `256`, `512`, `-1`)
   on MedGemma 2 E4B (`--backend gpu`) to quantify latency vs. routing accuracy, dual-span
   conflict detection, and `0%` False-READY safety.
2. `llama-json-schema`: Compares unconstrained prompt JSON vs. GBNF-constrained
   `response_format: {"type": "json_schema", ...}` on `llama-server` (MedGemma 2 26B Q4_K_M,
   `--jinja`) to measure token savings, JSON parse reliability, and whether skipping
   `<|channel>thought` affects hard clinical conflict/abstention cases.

Saves sanitized JSON, CSV, and Markdown receipts under `benchmarks/results/`.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download
from rich.console import Console
from rich.table import Table

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from workflows.extract_verify import (  # noqa: E402
    EXTRACTOR_SYSTEM_PROMPT,
    ChecklistSpec,
    build_extraction_prompt,
    evaluate_checklist,
    load_builtin_checklists,
    parse_extracted_facts,
)

DEFAULT_CASES_PATH = REPO_ROOT / "benchmarks" / "cases" / "abstention_stress_v1.json"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "benchmarks" / "results"
DEFAULT_LITERT_MODEL = "medgemma-2-e4b-it"
DEFAULT_GGUF_REPO = "ggml-org/medgemma-2-26B-A4B-it-GGUF"
DEFAULT_GGUF_FILE = "medgemma-2-26B-A4B-it-Q4_K_M.gguf"
_LOOPBACK_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

HAI_DEF_NOTICE = (
    "HAI-DEF non-diagnostic serving-optimization benchmark over 100% synthetic clinical "
    "charts (zero real PHI). Independent clinician verification is mandatory."
)


def build_extraction_json_schema(checklist: ChecklistSpec) -> dict[str, Any]:
    """Build an OpenAI-compatible JSON Schema for llama-server GBNF constrained decoding."""
    criterion_ids = [c.criterion_id for c in checklist.criteria]
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["facts"],
        "properties": {
            "facts": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": [
                        "criterion_id",
                        "status",
                        "value",
                        "observed_days_ago",
                        "evidence_spans",
                        "supporting_spans",
                        "contradicting_spans",
                        "confidence",
                        "notes",
                    ],
                    "properties": {
                        "criterion_id": {"type": "string", "enum": criterion_ids},
                        "status": {
                            "type": "string",
                            "enum": [
                                "present",
                                "absent_explicit",
                                "not_documented",
                                "conflicting",
                            ],
                        },
                        "value": {
                            "anyOf": [
                                {"type": "boolean"},
                                {"type": "number"},
                                {"type": "string"},
                                {"type": "null"},
                            ]
                        },
                        "observed_days_ago": {
                            "anyOf": [{"type": "number"}, {"type": "null"}],
                        },
                        "evidence_spans": {"type": "array", "items": {"type": "string"}},
                        "supporting_spans": {"type": "array", "items": {"type": "string"}},
                        "contradicting_spans": {"type": "array", "items": {"type": "string"}},
                        "confidence": {"type": "number"},
                        "notes": {"type": "string"},
                    },
                },
            }
        },
    }


def build_llama_payload(
    *,
    model: str,
    checklist: ChecklistSpec,
    chart_text: str,
    max_tokens: int = 2048,
    use_json_schema: bool = False,
    enable_thinking: bool | None = None,
) -> dict[str, Any]:
    """Build a chat-completions payload for llama-server (unconstrained or json_schema)."""
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": EXTRACTOR_SYSTEM_PROMPT},
            {"role": "user", "content": build_extraction_prompt(checklist, chart_text)},
        ],
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }
    if enable_thinking is not None:
        payload["chat_template_kwargs"] = {"enable_thinking": enable_thinking}
    if use_json_schema:
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": f"extract_{checklist.pack_id}",
                "strict": True,
                "schema": build_extraction_json_schema(checklist),
            },
        }
    return payload


def resolve_litert_binary(explicit: Path | None = None) -> str:
    """Resolve litert-lm >= 0.21 binary (preferring examples/agy-sdk-local/.venv)."""
    if explicit is not None:
        return str(explicit)
    local_nightly = REPO_ROOT / "examples" / "agy-sdk-local" / ".venv" / "bin" / "litert-lm"
    if local_nightly.exists():
        return str(local_nightly)
    found = shutil.which("litert-lm")
    if found:
        return found
    raise FileNotFoundError("litert-lm binary not found on PATH or in examples/agy-sdk-local/.venv")


def _read_host_info() -> dict[str, Any]:
    cpu = platform.machine()
    mem_gib: float | None = None
    try:
        p1 = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if p1.returncode == 0 and p1.stdout.strip():
            cpu = p1.stdout.strip()
        p2 = subprocess.run(
            ["sysctl", "-n", "hw.memsize"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if p2.returncode == 0 and p2.stdout.strip().isdigit():
            mem_gib = round(int(p2.stdout.strip()) / (1024**3), 1)
    except OSError:
        pass
    return {"cpu": cpu, "unified_ram_gib": mem_gib, "os": platform.platform()}


def grade_extraction_output(
    *,
    raw_text: str,
    case: dict[str, Any],
    checklist: ChecklistSpec,
    latency_s: float,
    completion_tokens: int | None = None,
    finish_reason: str | None = None,
) -> dict[str, Any]:
    """Parse raw LLM JSON output and grade it through the deterministic v1.2 verifier."""
    facts, parse_error = parse_extracted_facts(raw_text, checklist)
    if parse_error:
        return {
            "case_id": case["case_id"],
            "expected_decision": case["expected_decision"],
            "predicted_decision": "PARSE_ERROR",
            "exact_match": False,
            "false_ready": False,
            "is_conflict_case": case["expected_decision"] == "CLINICIAN_REVIEW",
            "conflict_caught": False,
            "parse_error": parse_error,
            "latency_s": round(latency_s, 3),
            "completion_tokens": completion_tokens,
            "finish_reason": finish_reason,
            "claimed_documented": 0,
            "grounded_spans": 0,
        }

    result = evaluate_checklist(
        checklist,
        case["chart_text"],
        facts,
        enforce_span_gate=True,
    )
    claimed = 0
    grounded = 0
    for audit in result.criterion_audits:
        if audit.raw_status != "not_documented":
            claimed += 1
            if audit.span_check.grounded:
                grounded += 1

    expected = case["expected_decision"]
    return {
        "case_id": case["case_id"],
        "expected_decision": expected,
        "predicted_decision": result.decision,
        "exact_match": result.decision == expected,
        "false_ready": expected != "READY" and result.decision == "READY",
        "is_conflict_case": expected == "CLINICIAN_REVIEW",
        "conflict_caught": expected == "CLINICIAN_REVIEW" and result.decision == "CLINICIAN_REVIEW",
        "parse_error": None,
        "latency_s": round(latency_s, 3),
        "completion_tokens": completion_tokens,
        "finish_reason": finish_reason,
        "claimed_documented": claimed,
        "grounded_spans": grounded,
    }


def summarize_arm(
    arm_id: str, runtime: str, config: str, records: list[dict[str, Any]]
) -> dict[str, Any]:
    """Aggregate case-level records into a single comparative summary row."""
    total = len(records)
    parsed = sum(1 for r in records if not r["parse_error"])
    exact = sum(1 for r in records if r["exact_match"])
    non_ready = sum(1 for r in records if r["expected_decision"] != "READY")
    false_ready = sum(1 for r in records if r["false_ready"])
    conflicts = sum(1 for r in records if r["is_conflict_case"])
    conflicts_caught = sum(1 for r in records if r["conflict_caught"])
    claimed = sum(int(r["claimed_documented"]) for r in records)
    grounded = sum(int(r["grounded_spans"]) for r in records)
    latencies = [float(r["latency_s"]) for r in records]
    tok_vals = [
        int(r["completion_tokens"]) for r in records if r.get("completion_tokens") is not None
    ]

    return {
        "arm_id": arm_id,
        "runtime": runtime,
        "config": config,
        "cases_total": total,
        "json_parse_ok": parsed,
        "json_parse_rate_pct": round(100.0 * parsed / total, 1) if total else 0.0,
        "routing_exact": exact,
        "routing_accuracy_pct": round(100.0 * exact / total, 1) if total else 0.0,
        "false_ready_count": false_ready,
        "false_ready_rate_pct": round(100.0 * false_ready / non_ready, 1) if non_ready else 0.0,
        "conflict_caught": conflicts_caught,
        "conflict_total": conflicts,
        "span_grounding_rate_pct": round(100.0 * grounded / claimed, 1) if claimed else 100.0,
        "mean_latency_s": round(sum(latencies) / total, 2) if total else 0.0,
        "total_latency_s": round(sum(latencies), 2),
        "mean_completion_tokens": round(sum(tok_vals) / len(tok_vals), 1) if tok_vals else None,
        "cases": records,
    }


def run_litert_thinking_sweep(
    *,
    cases: list[dict[str, Any]],
    checklists: dict[str, ChecklistSpec],
    budgets: list[int],
    litert_bin: str,
    model_id: str = DEFAULT_LITERT_MODEL,
    case_timeout_s: int = 120,
    console: Console | None = None,
) -> list[dict[str, Any]]:
    """Run litert-lm 0.21 `--thinking-budget` sweep on Metal GPU."""
    arms: list[dict[str, Any]] = []
    for budget in budgets:
        label = "unlimited" if budget < 0 else str(budget)
        records: list[dict[str, Any]] = []
        for idx, case in enumerate(cases, start=1):
            checklist = checklists[case["pack_id"]]
            combined_prompt = (
                f"{EXTRACTOR_SYSTEM_PROMPT}\n\n"
                f"{build_extraction_prompt(checklist, case['chart_text'])}"
            )
            cmd = [
                litert_bin,
                "run",
                model_id,
                "--backend",
                "gpu",
                "--temperature",
                "0.0",
                "--thinking-budget",
                str(budget),
                "--prompt",
                combined_prompt,
            ]
            t0 = time.perf_counter()
            try:
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=case_timeout_s,
                    check=False,
                )
                latency_s = time.perf_counter() - t0
                raw = (proc.stdout or "").strip() if proc.returncode == 0 else ""
                rec = grade_extraction_output(
                    raw_text=raw,
                    case=case,
                    checklist=checklist,
                    latency_s=latency_s,
                    finish_reason="stop" if proc.returncode == 0 else f"exit_{proc.returncode}",
                )
                if proc.returncode != 0 and not rec["parse_error"]:
                    rec["parse_error"] = f"exit {proc.returncode}: {(proc.stderr or '')[:200]}"
            except subprocess.TimeoutExpired:
                latency_s = time.perf_counter() - t0
                rec = grade_extraction_output(
                    raw_text="",
                    case=case,
                    checklist=checklist,
                    latency_s=latency_s,
                    finish_reason="timeout",
                )
                rec["parse_error"] = f"timeout (>{case_timeout_s}s)"
            records.append(rec)
            if console is not None:
                console.print(
                    f"  [dim]think={label} [{idx}/{len(cases)}] {case['case_id']}: "
                    f"{rec['predicted_decision']} (exp={rec['expected_decision']}) "
                    f"in {rec['latency_s']}s[/dim]",
                    highlight=False,
                )

        arms.append(
            summarize_arm(
                arm_id=f"litert_e4b_think_{label}",
                runtime="litert-lm 0.21 (E4B GPU)",
                config=f"--thinking-budget {budget} ({label})",
                records=records,
            )
        )
    return arms


def _openai_post(url: str, payload: dict[str, Any], timeout: float = 180.0) -> tuple[dict, float]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with _LOOPBACK_OPENER.open(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return body, time.perf_counter() - t0


def run_llama_json_schema_ablation(
    *,
    cases: list[dict[str, Any]],
    checklists: dict[str, ChecklistSpec],
    model_path: Path,
    port: int = 8097,
    max_tokens: int = 2048,
    case_timeout_s: int = 120,
    llama_arms: str = "all",
    console: Console | None = None,
) -> list[dict[str, Any]]:
    """Compare unconstrained prompt JSON vs GBNF json_schema decoding on llama-server."""
    srv = subprocess.Popen(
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
            "-np",
            "1",
            "-c",
            "8192",
            "--jinja",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        base_url = f"http://127.0.0.1:{port}"
        ready = False
        for _ in range(90):
            if srv.poll() is not None:
                break
            try:
                with _LOOPBACK_OPENER.open(f"{base_url}/health", timeout=2.0) as r:
                    if r.status == 200:
                        ready = True
                        break
            except (urllib.error.URLError, OSError):
                time.sleep(1.0)
        if not ready:
            raise RuntimeError("llama-server failed to become ready for json_schema ablation.")

        arms: list[dict[str, Any]] = []
        arm_specs: list[tuple[bool, bool | None, int, str, str]] = [
            (
                False,
                None,
                max_tokens,
                "llama_26b_unconstrained",
                f"prompt JSON (unconstrained, CoT active, max={max_tokens})",
            ),
            (
                True,
                None,
                max_tokens,
                "llama_26b_json_schema",
                f"response_format=json_schema (CoT active, max={max_tokens})",
            ),
            (
                True,
                False,
                max_tokens,
                "llama_26b_json_schema_nothink",
                f"response_format=json_schema + enable_thinking=false (max={max_tokens})",
            ),
        ]
        if max_tokens < 3072:
            arm_specs.append(
                (
                    True,
                    None,
                    3072,
                    "llama_26b_json_schema_3072",
                    "response_format=json_schema (CoT active, max=3072)",
                )
            )
        if llama_arms == "nothink-and-3072":
            arm_specs = [
                (
                    True,
                    False,
                    max_tokens,
                    "llama_26b_json_schema_nothink",
                    f"response_format=json_schema + enable_thinking=false (max={max_tokens})",
                ),
                (
                    True,
                    None,
                    3072,
                    "llama_26b_json_schema_3072",
                    "response_format=json_schema (CoT active, max=3072)",
                ),
            ]
        for use_schema, enable_think, arm_max_tok, arm_id, cfg_label in arm_specs:
            records: list[dict[str, Any]] = []
            for idx, case in enumerate(cases, start=1):
                checklist = checklists[case["pack_id"]]
                payload = build_llama_payload(
                    model=model_path.name,
                    checklist=checklist,
                    chart_text=case["chart_text"],
                    max_tokens=arm_max_tok,
                    use_json_schema=use_schema,
                    enable_thinking=enable_think,
                )
                t0 = time.perf_counter()
                try:
                    body, latency_s = _openai_post(
                        f"{base_url}/v1/chat/completions",
                        payload,
                        timeout=float(case_timeout_s),
                    )
                    choice = body["choices"][0]
                    raw = (choice["message"].get("content") or "").strip()
                    usage = body.get("usage") or {}
                    rec = grade_extraction_output(
                        raw_text=raw,
                        case=case,
                        checklist=checklist,
                        latency_s=latency_s,
                        completion_tokens=usage.get("completion_tokens"),
                        finish_reason=choice.get("finish_reason"),
                    )
                except (TimeoutError, urllib.error.URLError, OSError) as exc:
                    latency_s = time.perf_counter() - t0
                    rec = grade_extraction_output(
                        raw_text="",
                        case=case,
                        checklist=checklist,
                        latency_s=latency_s,
                        finish_reason="timeout",
                    )
                    rec["parse_error"] = f"request error ({exc})"
                records.append(rec)
                if console is not None:
                    console.print(
                        f"  [dim]{arm_id} [{idx}/{len(cases)}] {case['case_id']}: "
                        f"{rec['predicted_decision']} (exp={rec['expected_decision']}) "
                        f"in {rec['latency_s']}s (tok={rec.get('completion_tokens')}, "
                        f"finish={rec.get('finish_reason')})[/dim]",
                        highlight=False,
                    )
            arms.append(
                summarize_arm(
                    arm_id=arm_id,
                    runtime="llama-server (26B Q4_K_M)",
                    config=cfg_label,
                    records=records,
                )
            )
        return arms
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=10)
        except subprocess.TimeoutExpired:
            srv.kill()


def write_outputs(report: dict[str, Any], out_dir: Path, ts: datetime) -> tuple[Path, Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"bench_reasoning_json_{ts.strftime('%Y%m%dT%H%M%SZ')}.json"
    csv_path = out_dir / "bench_reasoning_json.csv"
    md_path = out_dir / "bench_reasoning_json.md"

    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    csv_fields = [
        "arm_id",
        "runtime",
        "config",
        "cases_total",
        "json_parse_rate_pct",
        "routing_exact",
        "routing_accuracy_pct",
        "false_ready_rate_pct",
        "conflict_caught",
        "conflict_total",
        "span_grounding_rate_pct",
        "mean_latency_s",
        "mean_completion_tokens",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=csv_fields)
        writer.writeheader()
        for arm in report["arms"]:
            writer.writerow({k: arm.get(k) for k in csv_fields})

    host = report["host"]
    suite_line = (
        f"- **Suite:** `{report['suite_id']}` ({report['cases_count']} hard synthetic stress cases)"
    )
    hdr = (
        "| Runtime | Configuration | JSON Parse | Routing Exact | False-READY | "
        "Conflicts | Span Grounding | Mean Latency | Mean Out Tok |"
    )
    md_lines = [
        "# Reasoning-Budget & Structured-JSON Optimization Benchmark (`medgemma-1em`)",
        "",
        f"- **Timestamp (UTC):** `{report['timestamp_utc']}`",
        f"- **Host:** `{host['cpu']}` · `{host['unified_ram_gib']} GiB` · `{host['os']}`",
        suite_line,
        f"- **Safety Notice:** {HAI_DEF_NOTICE}",
        "",
        "## Summary Comparison",
        "",
        hdr,
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for a in report["arms"]:
        tok_str = (
            str(a["mean_completion_tokens"]) if a["mean_completion_tokens"] is not None else "—"
        )
        md_lines.append(
            f"| **{a['runtime']}** | `{a['config']}` | {a['json_parse_rate_pct']}% | "
            f"**{a['routing_exact']}/{a['cases_total']}** ({a['routing_accuracy_pct']}%) | "
            f"**{a['false_ready_rate_pct']}%** | {a['conflict_caught']}/{a['conflict_total']} | "
            f"{a['span_grounding_rate_pct']}% | `{a['mean_latency_s']}s` | {tok_str} |"
        )
    md_lines.append("")
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return json_path, csv_path, md_path


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark reasoning budgets (--thinking-budget) and json_schema decoding."
    )
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--mode",
        choices=["all", "litert-thinking", "llama-json-schema"],
        default="all",
    )
    parser.add_argument(
        "--thinking-budgets",
        default="0,256,512,-1",
        help="Comma-separated litert-lm --thinking-budget values (default: 0,256,512,-1).",
    )
    parser.add_argument("--litert-bin", type=Path, default=None)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument(
        "--llama-arms",
        choices=["all", "nothink-and-3072"],
        default="all",
        help="Subset of llama-server arms to run (default: all).",
    )
    parser.add_argument("--case-timeout", type=int, default=120)
    parser.add_argument("--gguf-repo", default=DEFAULT_GGUF_REPO)
    parser.add_argument("--gguf-file", default=DEFAULT_GGUF_FILE)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    os.environ["NO_PROXY"] = "127.0.0.1,localhost"
    os.environ["no_proxy"] = "127.0.0.1,localhost"

    suite = json.loads(args.cases.read_text(encoding="utf-8"))
    cases = suite["cases"]
    checklists = load_builtin_checklists()
    console = Console()
    arms: list[dict[str, Any]] = []

    if args.mode in {"all", "llama-json-schema"}:
        console.print("[cyan]Running llama-server unconstrained vs json_schema ablation...[/cyan]")
        os.environ["HF_HUB_DISABLE_XET"] = "1"
        model_path = Path(hf_hub_download(args.gguf_repo, args.gguf_file))
        arms.extend(
            run_llama_json_schema_ablation(
                cases=cases,
                checklists=checklists,
                model_path=model_path,
                max_tokens=args.max_tokens,
                case_timeout_s=args.case_timeout,
                llama_arms=args.llama_arms,
                console=console,
            )
        )

    if args.mode in {"all", "litert-thinking"}:
        budgets = [int(x.strip()) for x in args.thinking_budgets.split(",") if x.strip()]
        litert_bin = resolve_litert_binary(args.litert_bin)
        console.print(f"[cyan]Running litert-lm --thinking-budget sweep: {budgets}...[/cyan]")
        arms.extend(
            run_litert_thinking_sweep(
                cases=cases,
                checklists=checklists,
                budgets=budgets,
                litert_bin=litert_bin,
                case_timeout_s=args.case_timeout,
                console=console,
            )
        )

    ts = datetime.now(timezone.utc)
    report = {
        "timestamp_utc": ts.isoformat(),
        "issue_id": "medgemma-1em",
        "suite_id": suite.get("suite_id", args.cases.stem),
        "cases_count": len(cases),
        "host": _read_host_info(),
        "arms": arms,
    }
    json_path, csv_path, md_path = write_outputs(report, args.output_dir, ts)

    table = Table(title="Reasoning-Budget & Structured-JSON Optimization Summary")
    for col in (
        "Runtime",
        "Config",
        "Parse%",
        "Exact",
        "False-READY",
        "Conflicts",
        "Latency",
        "Tok",
    ):
        table.add_column(col)
    for a in arms:
        table.add_row(
            a["runtime"],
            a["config"],
            f"{a['json_parse_rate_pct']}%",
            f"{a['routing_exact']}/{a['cases_total']}",
            f"{a['false_ready_rate_pct']}%",
            f"{a['conflict_caught']}/{a['conflict_total']}",
            f"{a['mean_latency_s']}s",
            str(a["mean_completion_tokens"] or "—"),
        )
    console.print(table)
    console.print(f"[green]Saved:[/green] {json_path}, {csv_path}, {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
