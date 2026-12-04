#!/usr/bin/env python3
"""Workflow 3 (SOC-2018 29-1000): Structured synthetic FHIR R4 EHR summarization + HITL gate.

Demonstrates multi-turn FHIR tool calling over a 100% synthetic R4 Bundle
(workflows/fixtures/synthetic_fhir_bundle.json — zero real PHI):
1. MedGemma 2 calls FHIR read tools (demographics, conditions, medications, recent labs).
2. Synthesizes a structured clinical handoff summary highlighting medication-renal safety
   items (e.g., Metformin 2000 mg/day with eGFR 38 mL/min/1.73m2) for clinician review.
3. Attaches a deterministic HITL verification gate listing every FHIR resource ID read.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from workflows.client import (  # noqa: E402
    CLINICAL_SYSTEM_GUARDRAIL,
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    MedGemmaClient,
)
from workflows.clinical_calc import HITLGate  # noqa: E402

FHIR_BUNDLE_PATH = Path(__file__).resolve().parent / "fixtures" / "synthetic_fhir_bundle.json"


def _load_resources(resource_type: str) -> list[dict[str, Any]]:
    bundle = json.loads(FHIR_BUNDLE_PATH.read_text(encoding="utf-8"))
    return [
        entry["resource"]
        for entry in bundle.get("entry", [])
        if entry.get("resource", {}).get("resourceType") == resource_type
    ]


def get_patient_demographics() -> dict[str, Any]:
    patients = _load_resources("Patient")
    return patients[0] if patients else {}


def list_active_conditions() -> list[dict[str, Any]]:
    return [
        {
            "id": r["id"],
            "condition": r["code"]["text"],
            "onset": r.get("onsetDateTime"),
        }
        for r in _load_resources("Condition")
    ]


def list_medications() -> list[dict[str, Any]]:
    return [
        {
            "id": r["id"],
            "medication": r["medicationCodeableConcept"]["text"],
            "status": r.get("status"),
        }
        for r in _load_resources("MedicationRequest")
    ]


def get_recent_labs() -> list[dict[str, Any]]:
    return [
        {
            "id": r["id"],
            "test": r["code"]["text"],
            "value": r["valueQuantity"]["value"],
            "unit": r["valueQuantity"]["unit"],
            "date": r.get("effectiveDateTime"),
        }
        for r in _load_resources("Observation")
    ]


FHIR_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_patient_demographics",
            "description": "Read synthetic FHIR Patient resource (demographics).",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_active_conditions",
            "description": "List active FHIR Condition resources for the synthetic patient.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_medications",
            "description": "List active FHIR MedicationRequest resources.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_recent_labs",
            "description": "Read recent FHIR Observation labs (eGFR, creatinine, HbA1c, K+).",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]

FHIR_DISPATCH = {
    "get_patient_demographics": get_patient_demographics,
    "list_active_conditions": list_active_conditions,
    "list_medications": list_medications,
    "get_recent_labs": get_recent_labs,
}

DEFAULT_TASK = (
    "Use the FHIR tools to review this synthetic patient's demographics, active conditions, "
    "active medications, and recent labs. Produce a concise structured clinical handoff "
    "summary (Demographics, Active Problems, Medications, Key Labs, and Safety Flags for "
    "Clinician Review — specifically checking renal dosing vs. recent eGFR)."
)


def run_workflow(
    client: MedGemmaClient, task: str = DEFAULT_TASK, max_turns: int = 4
) -> dict[str, Any]:
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": CLINICAL_SYSTEM_GUARDRAIL},
        {"role": "user", "content": task},
    ]

    called_tools: list[str] = []
    resource_ids_read: list[str] = []
    summary = ""

    for _ in range(max_turns):
        res = client.chat(
            messages=messages,
            tools=FHIR_TOOLS,
            tool_choice="auto",
            temperature=0.0,
            max_tokens=1024,
        )
        if not res.tool_calls:
            summary = res.content
            break

        assistant_tcs = []
        tool_msgs = []
        for tc in res.tool_calls:
            name = tc["name"]
            fn = FHIR_DISPATCH.get(name)
            result = fn() if fn else {"error": f"Unknown tool: {name}"}
            called_tools.append(name)
            if isinstance(result, dict) and "id" in result:
                resource_ids_read.append(result["id"])
            elif isinstance(result, list):
                resource_ids_read.extend(item["id"] for item in result if "id" in item)

            raw_args = tc["arguments"]
            assistant_tcs.append(
                {
                    "id": tc["id"],
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": (
                            raw_args if isinstance(raw_args, str) else json.dumps(raw_args)
                        ),
                    },
                }
            )
            tool_msgs.append(
                {
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "name": name,
                    "content": json.dumps(result),
                }
            )
        messages.append(
            {"role": "assistant", "content": res.content or "", "tool_calls": assistant_tcs}
        )
        messages.extend(tool_msgs)
    else:
        final_res = client.chat(messages=messages, temperature=0.0, max_tokens=1024)
        summary = final_res.content

    unique_ids = sorted(set(resource_ids_read))
    gate = HITLGate(
        verification_checklist=[
            f"FHIR tools invoked ({len(called_tools)}): {called_tools}",
            f"FHIR resources audited ({len(unique_ids)}): {unique_ids}",
            "Clinician must verify medication-renal flags against source EHR chart before action.",
        ]
    )
    return {
        "workflow": "ehr_summary",
        "passed": len(set(called_tools)) >= 3 and bool(summary),
        "tools_invoked": called_tools,
        "fhir_resources_read": unique_ids,
        "summary": summary,
        "hitl_gate": gate.model_dump(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Workflow 3: Synthetic FHIR EHR summarization.")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--task", default=DEFAULT_TASK)
    args = parser.parse_args()

    client = MedGemmaClient(base_url=args.base_url, model=args.model)
    out = run_workflow(client, args.task)
    print(json.dumps(out, indent=2))
    return 0 if out["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
