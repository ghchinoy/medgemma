#!/usr/bin/env python3
"""Run all 3 SOC-2018 29-1000 clinical tool-calling workflows end-to-end (medgemma-9u4.3).

Executes:
1. workflows.clinical_calc (deterministic CURB-65 / CHA2DS2-VASc / eGFR)
2. workflows.guideline_rag (local guideline retrieval + citation grounding gate)
3. workflows.ehr_summary (multi-step synthetic FHIR R4 EHR summarization + HITL gate)

Saves a timestamped JSON receipt under benchmarks/results/.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from rich.console import Console
from rich.table import Table

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from workflows import clinical_calc, ehr_summary, guideline_rag  # noqa: E402
from workflows.client import DEFAULT_BASE_URL, DEFAULT_MODEL, MedGemmaClient  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Run all 3 MedGemma 2 clinical workflows.")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--output-dir", type=Path, default=Path("benchmarks/results"))
    args = parser.parse_args()

    console = Console()
    client = MedGemmaClient(base_url=args.base_url, model=args.model, timeout=120.0)

    console.print(f"[cyan]Running 3 SOC 29-1000 workflows against[/cyan] {args.base_url}")
    r1 = clinical_calc.run_workflow(client)
    r2 = guideline_rag.run_workflow(client)
    r3 = ehr_summary.run_workflow(client)

    ts = datetime.now(timezone.utc)
    receipt = {
        "timestamp_utc": ts.isoformat(),
        "base_url": args.base_url,
        "model": args.model,
        "soc_2018_group": "29-1000 Healthcare Diagnosing or Treating Practitioners",
        "hai_def_framing": "Synthetic non-diagnostic prototype run; clinician sign-off required.",
        "all_passed": all(r["passed"] for r in (r1, r2, r3)),
        "workflows": {
            "clinical_calc": r1,
            "guideline_rag": r2,
            "ehr_summary": r3,
        },
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.output_dir / f"workflows_9u4_3_{ts.strftime('%Y%m%dT%H%M%SZ')}.json"
    out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    table = Table(title="MedGemma 2 Clinical Tool-Calling Workflows (SOC 29-1000)")
    table.add_column("Workflow", style="bold")
    table.add_column("Passed")
    table.add_column("HITL Sign-off")
    table.add_column("Key Detail")
    table.add_row(
        "1. clinical_calc",
        "PASS" if r1["passed"] else "FAIL",
        str(r1["hitl_gate"]["requires_clinician_signoff"]),
        str([e["result"] for e in r1["tool_executions"]]),
    )
    table.add_row(
        "2. guideline_rag",
        "PASS" if r2["passed"] else "FAIL",
        str(r2["hitl_gate"]["requires_clinician_signoff"]),
        f"grounded={r2['citation_audit']['grounded_ids']}",
    )
    table.add_row(
        "3. ehr_summary",
        "PASS" if r3["passed"] else "FAIL",
        str(r3["hitl_gate"]["requires_clinician_signoff"]),
        f"tools={len(r3['tools_invoked'])}, fhir_ids={len(r3['fhir_resources_read'])}",
    )
    console.print(table)
    console.print(f"[bold green]Saved receipt:[/bold green] {out_path}")
    return 0 if receipt["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
