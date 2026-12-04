#!/usr/bin/env python3
"""First-light smoke test for MedGemma 2 E4B over an OpenAI-compatible local server.

Verifies two core capabilities against a local MedGemma 2 endpoint
(default: `litert-lm serve` at http://127.0.0.1:9379/v1, or LocalMgr at :4891):
1. Clinical text prompt (synthetic, non-diagnostic educational query).
2. Native structured tool-calling round-trip (deterministic CHA2DS2-VASc score
   calculator executed locally, followed by clinician-in-the-loop synthesis).

Saves a timestamped JSON receipt under benchmarks/results/.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.panel import Panel

from workflows.client import (
    CLINICAL_SYSTEM_GUARDRAIL,
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    MedGemmaClient,
)

CALC_TOOL_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "calculate_cha2ds2_vasc",
            "description": (
                "Deterministically calculate the CHA2DS2-VASc stroke risk score "
                "for non-valvular atrial fibrillation."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "age": {"type": "integer", "description": "Patient age in years"},
                    "sex": {
                        "type": "string",
                        "enum": ["male", "female"],
                        "description": "Biological sex",
                    },
                    "chf": {"type": "boolean", "description": "Congestive heart failure"},
                    "hypertension": {"type": "boolean", "description": "Hypertension"},
                    "diabetes": {"type": "boolean", "description": "Diabetes mellitus"},
                    "stroke_tia_te": {
                        "type": "boolean",
                        "description": "Prior stroke, TIA, or thromboembolism",
                    },
                    "vascular_disease": {
                        "type": "boolean",
                        "description": "Prior MI, PAD, or aortic plaque",
                    },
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
    }
]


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
    """Deterministic CHA2DS2-VASc score calculation."""
    score = 0
    if chf:
        score += 1
    if hypertension:
        score += 1
    if age >= 75:
        score += 2
    elif age >= 65:
        score += 1
    if diabetes:
        score += 1
    if stroke_tia_te:
        score += 2
    if vascular_disease:
        score += 1
    if sex.lower() == "female":
        score += 1
    return {
        "score": score,
        "max_score": 9,
        "hitl_notice": (
            "Deterministic score only; clinician must verify inputs and clinical context."
        ),
    }


def run_smoke_test(base_url: str, model: str, output_dir: Path) -> dict[str, Any]:
    console = Console()
    client = MedGemmaClient(base_url=base_url, model=model)

    available_models = client.list_models()
    console.print(f"[cyan]Connected to[/cyan] {base_url} | Models: {available_models}")

    # Test 1: Clinical text prompt (synthetic educational query)
    text_prompt = (
        "In 3 concise bullet points, summarize key renal dosing considerations for "
        "metformin in patients with chronic kidney disease (eGFR thresholds). "
        "Include a brief non-diagnostic clinician verification reminder."
    )
    text_result = client.chat(
        messages=[
            {"role": "system", "content": CLINICAL_SYSTEM_GUARDRAIL},
            {"role": "user", "content": text_prompt},
        ],
        temperature=0.0,
        max_tokens=320,
    )
    console.print(
        Panel(
            text_result.content or "(empty)",
            title=f"Test 1: Clinical Text ({text_result.latency_s}s)",
            border_style="green",
        )
    )

    # Test 2: Native structured tool-calling round-trip
    vignette = (
        "Synthetic vignette: A 76-year-old female with non-valvular atrial fibrillation, "
        "hypertension, and type 2 diabetes mellitus. No congestive heart failure, no prior "
        "stroke/TIA, and no known vascular disease. Use the calculate_cha2ds2_vasc tool "
        "to compute her CHA2DS2-VASc score."
    )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": CLINICAL_SYSTEM_GUARDRAIL},
        {"role": "user", "content": vignette},
    ]
    tool_turn1 = client.chat(
        messages=messages,
        tools=CALC_TOOL_SCHEMA,
        tool_choice="auto",
        temperature=0.0,
        max_tokens=256,
    )

    tool_execution: dict[str, Any] | None = None
    tool_turn2_dict: dict[str, Any] | None = None
    tool_call_passed = False

    if tool_turn1.tool_calls:
        tc = tool_turn1.tool_calls[0]
        raw_args = tc["arguments"]
        parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        if tc["name"] == "calculate_cha2ds2_vasc":
            tool_execution = calculate_cha2ds2_vasc(**parsed_args)
            tool_call_passed = tool_execution["score"] == 5
            console.print(
                f"[cyan]Turn 1 tool call ({tool_turn1.latency_s}s):[/cyan] "
                f"{tc['name']}({parsed_args}) -> {tool_execution}"
            )

            messages.append(
                {
                    "role": "assistant",
                    "content": tool_turn1.content or "",
                    "tool_calls": [
                        {
                            "id": tc["id"],
                            "type": "function",
                            "function": {
                                "name": tc["name"],
                                "arguments": (
                                    raw_args
                                    if isinstance(raw_args, str)
                                    else json.dumps(raw_args)
                                ),
                            },
                        }
                    ],
                }
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "name": tc["name"],
                    "content": json.dumps(tool_execution),
                }
            )
            try:
                tool_turn2 = client.chat(
                    messages=messages,
                    temperature=0.0,
                    max_tokens=256,
                )
                tool_turn2_dict = asdict(tool_turn2)
                turn2_summary = f"Model synthesis ({tool_turn2.latency_s}s):\n{tool_turn2.content}"
            except Exception as exc:  # noqa: BLE001
                tool_turn2_dict = {"error": f"{type(exc).__name__}: {exc}"}
                turn2_summary = f"Turn 2 error: {type(exc).__name__}: {exc}"

            console.print(
                Panel(
                    f"Tool called: {tc['name']}({parsed_args})\n"
                    f"Tool result: {tool_execution}\n\n"
                    f"{turn2_summary}",
                    title=f"Test 2: Tool-Calling Round-Trip (PASS={tool_call_passed})",
                    border_style="green" if tool_call_passed else "yellow",
                )
            )
    else:
        console.print(
            Panel(
                f"No structured tool_calls returned.\nContent: {tool_turn1.content}",
                title="Test 2: Tool-Calling Round-Trip (NO TOOL CALL)",
                border_style="yellow",
            )
        )

    ts = datetime.now(timezone.utc)
    receipt = {
        "timestamp_utc": ts.isoformat(),
        "base_url": base_url,
        "requested_model": model,
        "available_models": available_models,
        "hai_def_framing": "Synthetic non-diagnostic smoke test; HITL verification required.",
        "test_1_clinical_text": {
            "prompt": text_prompt,
            "passed": bool(text_result.content),
            "result": asdict(text_result),
        },
        "test_2_tool_calling": {
            "vignette": vignette,
            "expected_score": 5,
            "passed": tool_call_passed,
            "turn_1": asdict(tool_turn1),
            "tool_execution": tool_execution,
            "turn_2": tool_turn2_dict,
        },
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    out_file = output_dir / f"smoke_e4b_{ts.strftime('%Y%m%dT%H%M%SZ')}.json"
    out_file.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    console.print(f"[bold green]Saved receipt:[/bold green] {out_file}")
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description="MedGemma 2 E4B first-light smoke test.")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="OpenAI-compatible base URL.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Model ID to query.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("benchmarks/results"),
        help="Directory to store JSON smoke-test receipt.",
    )
    args = parser.parse_args()

    receipt = run_smoke_test(args.base_url, args.model, args.output_dir)
    ok = receipt["test_1_clinical_text"]["passed"] and receipt["test_2_tool_calling"]["passed"]
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
