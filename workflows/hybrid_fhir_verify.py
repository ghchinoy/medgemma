#!/usr/bin/env python3
"""Hybrid FHIR R4 + Unstructured Clinical Note Verification Workflow (medgemma-p4f.4).

Demonstrates how production clinical informatics teams minimize LLM hallucination surface
area by combining deterministic FHIR R4 extraction with grounded MedGemma 2 reading:
1. Structured FHIR R4 Reader (Zero-LLM): Deterministically resolves structured criteria
   (e.g., recent eGFR Observation + exact ISO `effectiveDateTime` date math; active
   MedicationRequest inventory) with explicit `ResourceType/id` provenance.
2. Minimal-Scope MedGemma 2 Extractor: Invokes MedGemma 2 ONLY for unstructured narrative
   criteria absent from FHIR (e.g., clinical indication, narrative allergy reconciliation,
   peri-procedural medication hold plan).
3. Cross-Source Contradiction Detector: Flags discrepancies between structured FHIR active
   medications (e.g., `MedicationRequest/syn-med-metformin`) and copy-forward prose in the
   clinical note (e.g., "not taking metformin") as `conflicting` -> `CLINICIAN_REVIEW`.
4. Unified VerificationResult + HITLGate + Standalone Offline HTML Clinician Audit Report.

100% synthetic FHIR R4 bundle & synthetic clinical notes (zero real PHI). Preserves
HAI-DEF non-diagnostic framing under SOC-2018 29-1000 clinician oversight.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from workflows.extract_verify import (  # noqa: E402
    CHECKLISTS_DIR,
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    ChecklistSpec,
    ExtractedFact,
    VerificationResult,
    evaluate_checklist,
    load_checklist,
    run_split_extraction,
)
from workflows.report_html import render_html_report  # noqa: E402

if TYPE_CHECKING:
    from workflows.client import MedGemmaClient

DEFAULT_FHIR_PATH = Path(__file__).resolve().parent / "fixtures" / "synthetic_fhir_bundle.json"
DEFAULT_CHECKLIST_PATH = CHECKLISTS_DIR / "preop_iv_contrast.json"

DEFAULT_SYNTHETIC_NOTE = (
    "PRE-IMAGING ORDERING NOTE (SYNTHETIC)\n"
    "Indication: Multiphasic CT abdomen/pelvis with IV iodinated contrast to evaluate "
    "progressive right upper quadrant pain and unexplained weight loss.\n"
    "Allergies: Patient explicitly denies any drug allergies and denies prior reaction to "
    "IV iodinated contrast.\n"
    "Peri-Procedural Medication Plan: Instructed patient to hold metformin on the morning of "
    "contrast CT and for 48 hours post-procedure pending repeat renal function panel."
)

_NOT_TAKING_METFORMIN_RE = re.compile(
    r"\b(not\s+taking\s+metformin|no\s+metformin|denies\s+metformin|discontinued\s+metformin)\b",
    flags=re.IGNORECASE,
)


def load_fhir_bundle(path: Path | str = DEFAULT_FHIR_PATH) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def extract_structured_fhir_context(
    bundle: dict[str, Any],
    *,
    reference_date: date,
) -> tuple[dict[str, ExtractedFact], str, list[str], dict[str, Any]]:
    """Deterministically extract structured FHIR facts, provenance text block, and resource IDs.

    Returns:
        (fhir_facts_by_criterion_id, fhir_provenance_text, resource_ids_read, fhir_metadata)
    """
    entries = [e.get("resource", {}) for e in bundle.get("entry", []) if isinstance(e, dict)]
    lines = ["=== STRUCTURED FHIR R4 EXTRACT (DETERMINISTIC — ZERO LLM) ==="]
    resource_ids: list[str] = []
    fhir_facts: dict[str, ExtractedFact] = {}
    active_metformin_ref: str | None = None
    active_metformin_line: str | None = None

    # Patient header
    for res in entries:
        if res.get("resourceType") == "Patient":
            rid = f"Patient/{res.get('id', 'unknown')}"
            resource_ids.append(rid)
            lines.append(
                f"[{rid}] gender={res.get('gender', 'unknown')}, "
                f"birthDate={res.get('birthDate', 'unknown')}"
            )

    # Observations -> deterministic eGFR extraction with exact ISO effectiveDateTime
    egfr_candidates: list[tuple[str, float, str, str]] = []
    for res in entries:
        if res.get("resourceType") != "Observation":
            continue
        rid = f"Observation/{res.get('id', 'unknown')}"
        code_text = str(res.get("code", {}).get("text") or "")
        vq = res.get("valueQuantity") or {}
        val = vq.get("value")
        unit = str(vq.get("unit") or "")
        eff_date = str(res.get("effectiveDateTime") or "")
        if "egfr" in code_text.lower() and isinstance(val, (int, float)):
            resource_ids.append(rid)
            span_line = f"[{rid}] {code_text}: {val:g} {unit} (effectiveDateTime={eff_date})"
            lines.append(span_line)
            egfr_candidates.append((eff_date, float(val), span_line, rid))

    if egfr_candidates:
        # Pick most recent Observation by ISO date string
        egfr_candidates.sort(key=lambda item: item[0], reverse=True)
        eff_date, val, span_line, rid = egfr_candidates[0]
        obs_days: float | None = None
        if len(eff_date) >= 10:
            try:
                obs_days = float((reference_date - date.fromisoformat(eff_date[:10])).days)
            except ValueError:
                obs_days = None
        fhir_facts["recent_egfr_value"] = ExtractedFact(
            criterion_id="recent_egfr_value",
            status="present",
            value=val,
            evidence_span=span_line,
            evidence_spans=[span_line],
            supporting_spans=[span_line],
            observed_days_ago=obs_days,
            observed_date=eff_date[:10] if len(eff_date) >= 10 else None,
            confidence=1.0,
            notes=f"Deterministic FHIR R4 read from {rid} (zero LLM extraction).",
        )

    # Active MedicationRequests -> detect active metformin for cross-source safety check
    for res in entries:
        if res.get("resourceType") != "MedicationRequest":
            continue
        status = str(res.get("status") or "").lower()
        med_text = str(res.get("medicationCodeableConcept", {}).get("text") or "")
        if status == "active" and "metformin" in med_text.lower():
            rid = f"MedicationRequest/{res.get('id', 'unknown')}"
            resource_ids.append(rid)
            line = f"[{rid}] Active medication: {med_text}"
            lines.append(line)
            active_metformin_ref = rid
            active_metformin_line = line

    lines.append("=== END STRUCTURED FHIR R4 EXTRACT ===")
    metadata = {
        "bundle_id": bundle.get("id", "unknown"),
        "reference_date": reference_date.isoformat(),
        "active_metformin_resource": active_metformin_ref,
        "active_metformin_span": active_metformin_line,
        "fhir_resolved_criteria": sorted(fhir_facts.keys()),
    }
    return fhir_facts, "\n".join(lines), sorted(set(resource_ids)), metadata


def build_narrative_subchecklist(
    full_checklist: ChecklistSpec,
    fhir_resolved_ids: set[str],
) -> ChecklistSpec:
    """Return a reduced checklist containing ONLY criteria not resolved deterministically."""
    remaining = [c for c in full_checklist.criteria if c.criterion_id not in fhir_resolved_ids]
    return full_checklist.model_copy(update={"criteria": remaining})


def merge_and_evaluate_hybrid(
    *,
    full_checklist: ChecklistSpec,
    bundle: dict[str, Any],
    clinical_note: str,
    narrative_facts: list[ExtractedFact],
    reference_date: date,
    enforce_span_gate: bool = True,
) -> tuple[VerificationResult, str, dict[str, Any]]:
    """Merge deterministic FHIR facts + narrative LLM facts and evaluate full policy pack."""
    fhir_facts, fhir_block, resource_ids, fhir_meta = extract_structured_fhir_context(
        bundle, reference_date=reference_date
    )
    combined_chart = f"{fhir_block}\n\n=== UNSTRUCTURED CLINICAL NOTE ===\n{clinical_note.strip()}"

    merged: dict[str, ExtractedFact] = dict(fhir_facts)
    cross_source_conflicts: list[str] = []

    active_met_span = fhir_meta.get("active_metformin_span")
    for nf in narrative_facts:
        if nf.criterion_id in fhir_facts:
            # Structured FHIR takes precedence for structured lab criteria
            continue
        fact_to_store = nf

        # Cross-source safety check: FHIR shows active Metformin, but note claims "not taking"
        if nf.criterion_id == "metformin_hold_addressed" and active_met_span:
            note_claims_no_metformin = any(
                _NOT_TAKING_METFORMIN_RE.search(sp)
                for sp in [*nf.evidence_spans, *nf.supporting_spans, nf.evidence_span]
                if sp
            ) or bool(_NOT_TAKING_METFORMIN_RE.search(clinical_note))
            if note_claims_no_metformin:
                m = _NOT_TAKING_METFORMIN_RE.search(clinical_note)
                contradicting_quote = (
                    nf.evidence_spans[0]
                    if nf.evidence_spans
                    else (m.group(0) if m else "not taking metformin")
                )
                fact_to_store = nf.model_copy(
                    update={
                        "status": "conflicting",
                        "supporting_spans": [active_met_span],
                        "contradicting_spans": [contradicting_quote],
                        "evidence_spans": [active_met_span, contradicting_quote],
                        "evidence_span": f"{active_met_span} ... {contradicting_quote}",
                        "notes": (
                            "Cross-source contradiction: FHIR lists active Metformin while "
                            "clinical note states patient is not taking metformin."
                        ),
                    }
                )
                cross_source_conflicts.append("metformin_hold_addressed")

        merged[nf.criterion_id] = fact_to_store

    verdict = evaluate_checklist(
        full_checklist,
        combined_chart,
        merged,
        enforce_span_gate=enforce_span_gate,
        reference_date=reference_date,
    )

    verdict.hitl_gate.verification_checklist.insert(
        1,
        f"FHIR R4 deterministic resources ({len(resource_ids)}): {resource_ids}",
    )
    verdict.hitl_gate.verification_checklist.insert(
        2,
        f"Criteria resolved deterministically from FHIR (zero LLM): "
        f"{fhir_meta['fhir_resolved_criteria']}",
    )
    if cross_source_conflicts:
        verdict.hitl_gate.verification_checklist.insert(
            3,
            f"Cross-source FHIR vs. note contradictions flagged: {cross_source_conflicts}",
        )

    hybrid_meta = {
        **fhir_meta,
        "fhir_resources_read": resource_ids,
        "llm_criteria_requested": [
            c.criterion_id for c in full_checklist.criteria if c.criterion_id not in fhir_facts
        ],
        "cross_source_conflicts": cross_source_conflicts,
    }
    return verdict, combined_chart, hybrid_meta


def run_hybrid_workflow(
    client: MedGemmaClient,
    *,
    checklist_path: Path | str = DEFAULT_CHECKLIST_PATH,
    fhir_path: Path | str = DEFAULT_FHIR_PATH,
    clinical_note: str = DEFAULT_SYNTHETIC_NOTE,
    reference_date: date | None = None,
    max_tokens: int = 2048,
    use_json_schema: bool = False,
    enable_thinking: bool | None = None,
    html_report: Path | None = None,
) -> dict[str, Any]:
    """Run end-to-end Hybrid FHIR R4 + MedGemma 2 unstructured note verification."""
    ref_date = reference_date or date.today()
    full_checklist = load_checklist(checklist_path)
    bundle = load_fhir_bundle(fhir_path)

    fhir_facts, _, _, _ = extract_structured_fhir_context(bundle, reference_date=ref_date)
    sub_checklist = build_narrative_subchecklist(full_checklist, set(fhir_facts.keys()))

    parse_error: str | None = None
    llm_latency_s = 0.0
    narrative_facts: list[ExtractedFact] = []

    if sub_checklist.criteria:
        split_out = run_split_extraction(
            client,
            sub_checklist,
            clinical_note,
            max_tokens=max_tokens,
            use_json_schema=use_json_schema,
            enable_thinking=enable_thinking,
        )
        parse_error = split_out["parse_error"]
        llm_latency_s = float(split_out["latency_s"])
        narrative_facts = [ExtractedFact.model_validate(f) for f in split_out["extracted_facts"]]

    verdict, combined_chart, hybrid_meta = merge_and_evaluate_hybrid(
        full_checklist=full_checklist,
        bundle=bundle,
        clinical_note=clinical_note,
        narrative_facts=narrative_facts,
        reference_date=ref_date,
        enforce_span_gate=True,
    )
    if parse_error is not None:
        verdict.decision = "PARSE_ERROR"

    if html_report is not None:
        html_report.parent.mkdir(parents=True, exist_ok=True)
        html_report.write_text(
            render_html_report(verdict, combined_chart, full_checklist),
            encoding="utf-8",
        )

    return {
        "workflow": "hybrid_fhir_verify",
        "passed": parse_error is None,
        "parse_error": parse_error,
        "llm_latency_s": llm_latency_s,
        "hybrid_provenance": hybrid_meta,
        "verification_result": verdict.model_dump(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Hybrid FHIR R4 (deterministic) + MedGemma 2 (narrative) clinical verifier."
    )
    parser.add_argument("--checklist", default=str(DEFAULT_CHECKLIST_PATH))
    parser.add_argument("--fhir-bundle", default=str(DEFAULT_FHIR_PATH))
    parser.add_argument("--note-file", help="Optional synthetic unstructured clinical note file.")
    parser.add_argument(
        "--reference-date",
        default="2026-12-19",
        help="ISO YYYY-MM-DD reference date for deterministic FHIR lab recency checks.",
    )
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument(
        "--json-schema",
        action="store_true",
        help="Send strict OpenAI response_format json_schema (llama-server GBNF).",
    )
    parser.add_argument(
        "--no-thinking",
        action="store_true",
        help="Pass chat_template_kwargs.enable_thinking=false (recommended with --json-schema).",
    )
    parser.add_argument("--html-report", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    from workflows.client import MedGemmaClient

    note_text = (
        Path(args.note_file).read_text(encoding="utf-8")
        if args.note_file
        else DEFAULT_SYNTHETIC_NOTE
    )
    client = MedGemmaClient(base_url=args.base_url, model=args.model)
    out = run_hybrid_workflow(
        client,
        checklist_path=args.checklist,
        fhir_path=args.fhir_bundle,
        clinical_note=note_text,
        reference_date=date.fromisoformat(args.reference_date),
        max_tokens=args.max_tokens,
        use_json_schema=args.json_schema,
        enable_thinking=False if args.no_thinking else None,
        html_report=args.html_report,
    )
    rendered = json.dumps(out, indent=2)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    return 0 if out["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
