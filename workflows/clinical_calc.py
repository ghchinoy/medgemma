#!/usr/bin/env python3
"""Workflow 1 (SOC-2018 29-1000): Deterministic clinical score calculation with HITL gate.

Demonstrates MedGemma 2 native tool calling over three deterministic clinical calculators:
- CHA2DS2-VASc (non-valvular atrial fibrillation stroke risk)
- CURB-65 (community-acquired pneumonia severity)
- CKD-EPI 2021 (race-free eGFR estimation)

Never relies on LLM arithmetic: MedGemma 2 extracts structured inputs from a synthetic
clinical vignette, invokes the deterministic Python tool, and synthesizes a preliminary
summary wrapped in an explicit Clinician-in-the-Loop (HITL) verification gate.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from workflows.client import MedGemmaClient

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_BASE_URL = "http://127.0.0.1:9379/v1"
DEFAULT_MODEL = "medgemma-2-e4b-it"
CLINICAL_SYSTEM_GUARDRAIL = (
    "You are MedGemma 2, a clinical AI research and development assistant operating "
    "under clinician oversight. Your outputs are preliminary, non-diagnostic, and must "
    "be independently verified by a qualified clinician before any patient care action. "
    "Be concise, structured, and call provided deterministic tools when calculations "
    "or guideline lookups are needed."
)


class HITLGate(BaseModel):
    requires_clinician_signoff: bool = True
    soc_2018_group: str = "29-1000 Healthcare Diagnosing or Treating Practitioners"
    non_diagnostic_notice: str = (
        "HAI-DEF research prototype only. Independent clinician verification of all "
        "extracted inputs, deterministic tool outputs, and clinical context is mandatory."
    )
    verification_checklist: list[str] = Field(default_factory=list)


def calculate_cha2ds2_vasc(
    *,
    age: int,
    sex: str,
    chf: bool,
    hypertension: bool,
    diabetes: bool,
    stroke_tia_te: bool,
    vascular_disease: bool,
) -> dict[str, Any]:
    score = (
        int(chf)
        + int(hypertension)
        + (2 if age >= 75 else (1 if age >= 65 else 0))
        + int(diabetes)
        + (2 if stroke_tia_te else 0)
        + int(vascular_disease)
        + (1 if sex.lower() == "female" else 0)
    )
    return {"calculator": "CHA2DS2-VASc", "score": score, "max_score": 9}


def calculate_curb65(
    *,
    confusion: bool,
    bun_mg_dl: float,
    respiratory_rate: int,
    sbp_mmhg: int,
    dbp_mmhg: int,
    age: int,
) -> dict[str, Any]:
    score = (
        int(confusion)
        + int(bun_mg_dl > 19.0)
        + int(respiratory_rate >= 30)
        + int(sbp_mmhg < 90 or dbp_mmhg <= 60)
        + int(age >= 65)
    )
    tier = "low (0-1)" if score <= 1 else ("moderate (2)" if score == 2 else "severe (3-5)")
    return {"calculator": "CURB-65", "score": score, "max_score": 5, "severity_tier": tier}


def calculate_ckd_epi_egfr(*, serum_creatinine_mg_dl: float, age: int, sex: str) -> dict[str, Any]:
    """2021 CKD-EPI Creatinine (race-free) equation in mL/min/1.73m2."""
    is_female = sex.lower() == "female"
    kappa = 0.7 if is_female else 0.9
    alpha = -0.241 if is_female else -0.302
    sex_factor = 1.012 if is_female else 1.0
    ratio = serum_creatinine_mg_dl / kappa
    egfr = 142.0 * (min(ratio, 1.0) ** alpha) * (max(ratio, 1.0) ** -1.200) * (0.9938**age)
    egfr = round(egfr * sex_factor, 1)
    return {
        "calculator": "CKD-EPI 2021 eGFR",
        "egfr_ml_min_1_73m2": egfr,
        "formula": "2021 race-free CKD-EPI",
    }


TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "calculate_cha2ds2_vasc",
            "description": "Deterministically calculate CHA2DS2-VASc stroke risk score for AFib.",
            "parameters": {
                "type": "object",
                "properties": {
                    "age": {"type": "integer"},
                    "sex": {"type": "string", "enum": ["male", "female"]},
                    "chf": {"type": "boolean"},
                    "hypertension": {"type": "boolean"},
                    "diabetes": {"type": "boolean"},
                    "stroke_tia_te": {"type": "boolean"},
                    "vascular_disease": {"type": "boolean"},
                },
                "required": [
                    "age",
                    "sex",
                    "chf",
                    "hypertension",
                    "diabetes",
                    "stroke_tia_te",
                    "vascular_disease",
                ],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_curb65",
            "description": "Deterministically calculate CURB-65 pneumonia severity score.",
            "parameters": {
                "type": "object",
                "properties": {
                    "confusion": {"type": "boolean"},
                    "bun_mg_dl": {"type": "number"},
                    "respiratory_rate": {"type": "integer"},
                    "sbp_mmhg": {"type": "integer"},
                    "dbp_mmhg": {"type": "integer"},
                    "age": {"type": "integer"},
                },
                "required": [
                    "confusion",
                    "bun_mg_dl",
                    "respiratory_rate",
                    "sbp_mmhg",
                    "dbp_mmhg",
                    "age",
                ],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_ckd_epi_egfr",
            "description": "Deterministically compute 2021 race-free CKD-EPI eGFR.",
            "parameters": {
                "type": "object",
                "properties": {
                    "serum_creatinine_mg_dl": {"type": "number"},
                    "age": {"type": "integer"},
                    "sex": {"type": "string", "enum": ["male", "female"]},
                },
                "required": ["serum_creatinine_mg_dl", "age", "sex"],
            },
        },
    },
]

TOOL_DISPATCH = {
    "calculate_cha2ds2_vasc": calculate_cha2ds2_vasc,
    "calculate_curb65": calculate_curb65,
    "calculate_ckd_epi_egfr": calculate_ckd_epi_egfr,
}

DEFAULT_VIGNETTE = (
    "Synthetic vignette: A 72-year-old male arrives in the emergency department with "
    "community-acquired pneumonia. He is alert and oriented (no confusion), BUN is 24 mg/dL, "
    "respiratory rate is 32 breaths/min, blood pressure is 110/68 mmHg. Use the appropriate "
    "clinical calculator tool to compute his CURB-65 severity score and summarize."
)


def run_workflow(client: MedGemmaClient, vignette: str = DEFAULT_VIGNETTE) -> dict[str, Any]:
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": CLINICAL_SYSTEM_GUARDRAIL},
        {"role": "user", "content": vignette},
    ]
    turn1 = client.chat(
        messages=messages,
        tools=TOOLS,
        tool_choice="auto",
        temperature=0.0,
        max_tokens=1024,
    )

    executed: list[dict[str, Any]] = []
    synthesis = turn1.content

    if turn1.tool_calls:
        assistant_tcs = []
        tool_msgs = []
        for tc in turn1.tool_calls:
            name = tc["name"]
            raw_args = tc["arguments"]
            args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            fn = TOOL_DISPATCH.get(name)
            result = fn(**args) if fn else {"error": f"Unknown tool: {name}"}
            executed.append({"tool": name, "arguments": args, "result": result})
            assistant_tcs.append(
                {
                    "id": tc["id"],
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": raw_args if isinstance(raw_args, str) else json.dumps(args),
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
            {"role": "assistant", "content": turn1.content or "", "tool_calls": assistant_tcs}
        )
        messages.extend(tool_msgs)
        turn2 = client.chat(messages=messages, temperature=0.0, max_tokens=1024)
        synthesis = turn2.content

    gate = HITLGate(
        verification_checklist=[
            f"Verify extracted inputs for {e['tool']}: {e['arguments']}" for e in executed
        ]
        or ["WARNING: Model did not invoke a deterministic calculator tool."]
    )
    return {
        "workflow": "clinical_calc",
        "passed": bool(executed and synthesis),
        "vignette": vignette,
        "tool_executions": executed,
        "synthesis": synthesis,
        "hitl_gate": gate.model_dump(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Workflow 1: Deterministic clinical calculator.")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--vignette", default=DEFAULT_VIGNETTE)
    args = parser.parse_args()

    from workflows.client import MedGemmaClient

    client = MedGemmaClient(base_url=args.base_url, model=args.model)
    out = run_workflow(client, args.vignette)
    print(json.dumps(out, indent=2))
    return 0 if out["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
