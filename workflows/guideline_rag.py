#!/usr/bin/env python3
"""Workflow 2 (SOC-2018 29-1000): Structured clinical guideline lookup with citation gate.

Demonstrates MedGemma 2 grounded clinical Q&A over a local guideline corpus:
1. Model calls `search_clinical_guidelines(query)` to retrieve curated passages.
2. Model synthesizes an answer citing `[Source: <source_id>]`.
3. A deterministic citation-grounding gate verifies every cited source ID exists
   in the retrieved passages (catching hallucinated citations) before clinician review.
"""

from __future__ import annotations

import argparse
import json
import re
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

GUIDELINES_PATH = Path(__file__).resolve().parent / "fixtures" / "guidelines.json"


def search_clinical_guidelines(query: str, max_results: int = 2) -> list[dict[str, Any]]:
    """Deterministic keyword-overlap retrieval over the local guideline fixture."""
    corpus = json.loads(GUIDELINES_PATH.read_text(encoding="utf-8"))
    tokens = {t for t in re.findall(r"[a-z0-9]+", query.lower()) if len(t) > 2}
    scored: list[tuple[int, dict[str, Any]]] = []
    for doc in corpus:
        haystack = f"{doc['topic']} {doc['title']} {doc['passage']}".lower()
        doc_tokens = set(re.findall(r"[a-z0-9]+", haystack))
        score = len(tokens & doc_tokens)
        if score > 0:
            scored.append((score, doc))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [doc for _, doc in scored[:max_results]]


def verify_citations(response_text: str, retrieved_ids: set[str]) -> dict[str, Any]:
    """Verify every [Source: ...] citation in response_text came from retrieved passages."""
    cited = re.findall(r"\[Source:\s*([A-Za-z0-9_-]+)\]", response_text)
    cited_set = set(cited)
    ungrounded = sorted(cited_set - retrieved_ids)
    grounded = sorted(cited_set & retrieved_ids)
    return {
        "cited_ids": sorted(cited_set),
        "grounded_ids": grounded,
        "ungrounded_ids": ungrounded,
        "citation_gate_passed": bool(grounded) and not ungrounded,
    }


TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_clinical_guidelines",
            "description": (
                "Search the local institutional clinical guideline corpus and return "
                "passages with source_id tags for mandatory citation."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Clinical topic keywords"},
                    "max_results": {"type": "integer", "default": 2},
                },
                "required": ["query"],
            },
        },
    }
]

DEFAULT_QUESTION = (
    "Look up our local clinical guideline for metformin dosing in chronic kidney disease "
    "(eGFR 30-44 vs <30) and summarize the action thresholds. You MUST cite the exact "
    "source_id using the format [Source: <source_id>]."
)


def run_workflow(client: MedGemmaClient, question: str = DEFAULT_QUESTION) -> dict[str, Any]:
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": CLINICAL_SYSTEM_GUARDRAIL},
        {"role": "user", "content": question},
    ]
    turn1 = client.chat(
        messages=messages,
        tools=TOOLS,
        tool_choice="auto",
        temperature=0.0,
        max_tokens=1024,
    )

    retrieved_docs: list[dict[str, Any]] = []
    answer = turn1.content

    if turn1.tool_calls:
        tc = turn1.tool_calls[0]
        raw_args = tc["arguments"]
        args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        if tc["name"] == "search_clinical_guidelines":
            retrieved_docs = search_clinical_guidelines(
                query=args.get("query", question),
                max_results=int(args.get("max_results", 2)),
            )
        messages.append(
            {
                "role": "assistant",
                "content": turn1.content or "",
                "tool_calls": [
                    {
                        "id": tc["id"],
                        "type": "function",
                        "function": {
                            "name": tc["name"],
                            "arguments": (
                                raw_args if isinstance(raw_args, str) else json.dumps(args)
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
                "content": json.dumps(retrieved_docs),
            }
        )
        turn2 = client.chat(messages=messages, temperature=0.0, max_tokens=1024)
        answer = turn2.content

    retrieved_ids = {d["source_id"] for d in retrieved_docs}
    citation_audit = verify_citations(answer, retrieved_ids)
    gate = HITLGate(
        verification_checklist=[
            f"Retrieved guideline IDs: {sorted(retrieved_ids)}",
            f"Grounded citations verified: {citation_audit['grounded_ids']}",
            f"Ungrounded citations detected: {citation_audit['ungrounded_ids']}",
            "Clinician must confirm applicability to local formulary and patient context.",
        ]
    )
    return {
        "workflow": "guideline_rag",
        "passed": bool(retrieved_docs) and citation_audit["citation_gate_passed"],
        "question": question,
        "retrieved_ids": sorted(retrieved_ids),
        "citation_audit": citation_audit,
        "answer": answer,
        "hitl_gate": gate.model_dump(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Workflow 2: Grounded guideline lookup.")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--question", default=DEFAULT_QUESTION)
    args = parser.parse_args()

    client = MedGemmaClient(base_url=args.base_url, model=args.model)
    out = run_workflow(client, args.question)
    print(json.dumps(out, indent=2))
    return 0 if out["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
