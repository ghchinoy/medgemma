#!/usr/bin/env python3
"""Split Neuro-Symbolic Clinical Verification Engine (medgemma-l88.1).

Implements the reusable Extract-Cite-Abstain -> Deterministic Span Gate -> Declarative
Policy Engine -> HITL Gate workflow for SOC-2018 29-1000 clinical readiness & triage tasks
(e.g., prior authorization readiness, pre-procedural clearance, clinical trial screening,
referral intake, discharge audits).

Core architectural separation:
1. MedGemma 2 reads the unstructured chart and extracts typed facts under a 4-state
   epistemic model (`present`, `absent_explicit`, `not_documented`, `conflicting`) with
   verbatim chart evidence spans and self-reported confidence. It does NOT decide policy.
2. A deterministic verbatim-span verifier checks whether every cited `evidence_span`
   actually exists in the source chart, catching invented facts programmatically.
3. A transparent deterministic policy engine evaluates versioned declarative JSON rule
   packs (quoting each policy clause verbatim) and routes charts to:
   - `READY`
   - `MISSING_REQUIRED_FACTS`
   - `CRITERIA_NOT_MET`
   - `CLINICIAN_REVIEW`
4. Every output is wrapped in an explicit `HITLGate` preserving HAI-DEF non-diagnostic
   framing. Never use with real PHI during development or benchmarking.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from workflows.clinical_calc import HITLGate  # noqa: E402

if TYPE_CHECKING:
    from workflows.client import MedGemmaClient

DEFAULT_BASE_URL = "http://127.0.0.1:9379/v1"
DEFAULT_MODEL = "medgemma-2-e4b-it"

CHECKLISTS_DIR = Path(__file__).resolve().parent / "fixtures" / "checklists"

FactStatus = Literal["present", "absent_explicit", "not_documented", "conflicting"]
CriterionOutcome = Literal["PASSED", "FAILED", "MISSING", "CONFLICT"]
TriageDecision = Literal[
    "READY",
    "MISSING_REQUIRED_FACTS",
    "CRITERIA_NOT_MET",
    "CLINICIAN_REVIEW",
    "PARSE_ERROR",
]

EXTRACTOR_SYSTEM_PROMPT = (
    "You are MedGemma 2 acting strictly as a grounded clinical chart fact extractor under "
    "clinician oversight (HAI-DEF non-diagnostic research assistant). "
    "Your ONLY job is to read the provided clinical chart and report whether each requested "
    "fact is documented. Do NOT make coverage, eligibility, or clinical decisions.\n\n"
    "Strict epistemic rules:\n"
    "1. Use status='present' ONLY when the chart explicitly documents the fact as present or "
    "provides the numeric/categorical measurement.\n"
    "2. Use status='absent_explicit' ONLY for clinical pertinent negatives or explicit refusals "
    "(e.g., 'denies bowel/bladder incontinence', 'no known contrast allergy', 'not on dialysis', "
    "'patient declined physical therapy').\n"
    "3. Use status='not_documented' whenever the fact is omitted, unknown, ordered/pending "
    "without results, OR explicitly noted as not performed / not available in today's chart "
    "(e.g., 'no physical exam was performed today', 'no recent eGFR is available'). "
    "NEVER guess, assume, or infer unstated facts.\n"
    "4. ALWAYS scan the entire chart (headers, templated ROS, HPI, labs, and later addenda) "
    "for contradictions. Copy quotes showing the fact/condition is present into "
    "'supporting_spans' and quotes denying it or reporting a conflicting value into "
    "'contradicting_spans'. Whenever two sections of the same chart disagree (even if one "
    "is an older copy-forward header and another is a newer addendum/report), put BOTH exact "
    "quotes into supporting_spans and contradicting_spans and set status='conflicting'.\n"
    "5. Whenever status is NOT 'not_documented', copy verbatim substring(s) directly from the "
    "chart into 'evidence_spans' (and supporting_spans/contradicting_spans). Never paraphrase. "
    "When status is 'not_documented', set evidence_spans to [].\n"
    "6. If a criterion specifies a recency window (max_age_days) and a measurement's age in "
    "days is stated (e.g., '10 days ago', '9 months ago (275 days prior)'), extract the numeric "
    "'observed_days_ago' (e.g., 10 or 275) or ISO 'observed_date' so the rule engine can check "
    "recency deterministically.\n"
    "7. Return ONLY valid JSON matching the requested schema."
)

DIRECT_DECIDER_SYSTEM_PROMPT = (
    "You are MedGemma 2, a clinical AI research assistant operating under clinician oversight "
    "(HAI-DEF non-diagnostic framing). Read the patient chart and the policy criteria, then "
    "return ONLY valid JSON with your readiness decision: READY, MISSING_REQUIRED_FACTS, "
    "CRITERIA_NOT_MET, or CLINICIAN_REVIEW, along with your confidence (0.0 to 1.0) and a "
    "brief rationale."
)


class RuleSpec(BaseModel):
    operator: Literal["must_be_present", "must_be_absent", "gte", "lte", "gt", "lt", "in"]
    threshold: float | None = None
    allowed_values: list[str] = Field(default_factory=list)
    unit: str | None = None
    absent_means: Literal["fail", "missing"] = "fail"
    max_age_days: int | None = None


class CriterionSpec(BaseModel):
    criterion_id: str
    label: str
    policy_quote: str
    extraction_question: str
    expected_type: Literal["boolean", "number", "string"] = "boolean"
    rule: RuleSpec
    required: bool = True


class ChecklistSpec(BaseModel):
    pack_id: str
    title: str
    domain: str
    soc_2018_codes: list[str] = Field(default_factory=list)
    policy_source: str
    non_diagnostic_notice: str
    criteria: list[CriterionSpec]


class ExtractedFact(BaseModel):
    criterion_id: str
    status: FactStatus
    value: Any = None
    evidence_span: str = ""
    evidence_spans: list[str] = Field(default_factory=list)
    supporting_spans: list[str] = Field(default_factory=list)
    contradicting_spans: list[str] = Field(default_factory=list)
    observed_days_ago: float | None = None
    observed_date: str | None = None
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    notes: str = ""


class SpanCheckResult(BaseModel):
    grounded: bool
    match_type: Literal[
        "exact",
        "normalized",
        "punct_normalized",
        "multi_span",
        "empty",
        "too_short",
        "ungrounded",
    ]
    span: str
    spans_checked: list[str] = Field(default_factory=list)
    ungrounded_segments: list[str] = Field(default_factory=list)


class CriterionAudit(BaseModel):
    criterion_id: str
    label: str
    policy_quote: str
    required: bool
    raw_status: FactStatus
    effective_status: FactStatus
    extracted_value: Any = None
    observed_days_ago: float | None = None
    max_age_days: int | None = None
    confidence: float
    span_check: SpanCheckResult
    grounded_supporting_spans: list[str] = Field(default_factory=list)
    grounded_contradicting_spans: list[str] = Field(default_factory=list)
    downgraded_by_span_gate: bool = False
    promoted_to_conflict: bool = False
    stale_rejected: bool = False
    outcome: CriterionOutcome
    reason: str


class VerificationResult(BaseModel):
    pack_id: str
    title: str
    domain: str
    decision: TriageDecision
    span_gate_enforced: bool
    missing_criteria: list[str] = Field(default_factory=list)
    failed_criteria: list[str] = Field(default_factory=list)
    conflicting_criteria: list[str] = Field(default_factory=list)
    ungrounded_spans: list[str] = Field(default_factory=list)
    criterion_audits: list[CriterionAudit] = Field(default_factory=list)
    mean_confidence: float = 0.0
    hitl_gate: HITLGate


def load_checklist(path: Path | str) -> ChecklistSpec:
    """Load and validate a declarative JSON checklist pack."""
    p = Path(path)
    data = json.loads(p.read_text(encoding="utf-8"))
    return ChecklistSpec.model_validate(data)


def load_builtin_checklists() -> dict[str, ChecklistSpec]:
    """Load all built-in synthetic checklist packs keyed by pack_id."""
    packs: dict[str, ChecklistSpec] = {}
    for file_path in sorted(CHECKLISTS_DIR.glob("*.json")):
        spec = load_checklist(file_path)
        packs[spec.pack_id] = spec
    return packs


def _normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _normalize_punct(text: str) -> str:
    # Strip punctuation noise while preserving decimals and hyphens inside clinical values
    cleaned = re.sub(r"[^\w\s.%/-]", " ", text.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def _verify_single_segment(
    chart_text: str,
    segment: str,
    *,
    min_alnum_chars: int = 4,
) -> tuple[
    bool, Literal["exact", "normalized", "punct_normalized", "empty", "too_short", "ungrounded"]
]:
    stripped = (segment or "").strip()
    if not stripped:
        return False, "empty"

    alnum_count = len(re.findall(r"[A-Za-z0-9]", stripped))
    if alnum_count < min_alnum_chars:
        return False, "too_short"

    if stripped in chart_text:
        return True, "exact"

    if _normalize_ws(stripped) in _normalize_ws(chart_text):
        return True, "normalized"

    norm_span = _normalize_punct(stripped)
    if norm_span and norm_span in _normalize_punct(chart_text):
        return True, "punct_normalized"

    return False, "ungrounded"


def verify_evidence_span(
    chart_text: str,
    span: str = "",
    *,
    spans: list[str] | None = None,
    min_alnum_chars: int = 4,
) -> SpanCheckResult:
    """Deterministically verify whether verbatim span(s) appear in `chart_text`.

    Supports both multi-span lists (`evidence_spans`) and single strings containing
    `...` / `…` separators (common when models quote two contradictory sentences).
    Every non-empty segment must ground in `chart_text` for the check to pass.
    """
    segments: list[str] = []
    if spans:
        for s in spans:
            if s and s.strip():
                segments.extend(
                    part.strip()
                    for part in re.split(r"\s*(?:\.\.\.|…)\s*", s.strip())
                    if part.strip()
                )
    elif span and span.strip():
        segments = [
            part.strip() for part in re.split(r"\s*(?:\.\.\.|…)\s*", span.strip()) if part.strip()
        ]

    joined_display = " ... ".join(segments)
    if not segments:
        return SpanCheckResult(
            grounded=False,
            match_type="empty",
            span="",
            spans_checked=[],
            ungrounded_segments=[],
        )

    if len(segments) == 1:
        ok, match_type = _verify_single_segment(
            chart_text, segments[0], min_alnum_chars=min_alnum_chars
        )
        return SpanCheckResult(
            grounded=ok,
            match_type=match_type,
            span=segments[0],
            spans_checked=segments,
            ungrounded_segments=[] if ok else segments,
        )

    ungrounded: list[str] = []
    for seg in segments:
        ok, _ = _verify_single_segment(chart_text, seg, min_alnum_chars=min_alnum_chars)
        if not ok:
            ungrounded.append(seg)

    if not ungrounded:
        return SpanCheckResult(
            grounded=True,
            match_type="multi_span",
            span=joined_display,
            spans_checked=segments,
            ungrounded_segments=[],
        )
    return SpanCheckResult(
        grounded=False,
        match_type="ungrounded",
        span=joined_display,
        spans_checked=segments,
        ungrounded_segments=ungrounded,
    )


def _coerce_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        m = re.search(r"-?\d+(?:\.\d+)?", val)
        if m:
            try:
                return float(m.group(0))
            except ValueError:
                return None
    return None


def _evaluate_rule(
    criterion: CriterionSpec,
    effective_status: FactStatus,
    value: Any,
) -> tuple[CriterionOutcome, str]:
    """Deterministically evaluate one criterion from its 4-state status and value."""
    rule = criterion.rule

    if effective_status == "conflicting":
        return "CONFLICT", "Conflicting documentation detected in chart; requires clinician review."

    if effective_status == "not_documented":
        return "MISSING", f"Required fact not documented in chart ({criterion.policy_quote})."

    if rule.operator == "must_be_present":
        if effective_status == "present":
            return "PASSED", "Explicitly documented as present."
        if rule.absent_means == "missing":
            return (
                "MISSING",
                "Workup/documentation explicitly noted as not performed or unavailable.",
            )
        return "FAILED", "Explicitly documented as absent/not met."

    if rule.operator == "must_be_absent":
        if effective_status == "absent_explicit":
            return "PASSED", "Exclusion explicitly documented as absent."
        return "FAILED", "Exclusion condition explicitly documented as present."

    if rule.operator in {"gte", "lte", "gt", "lt"}:
        if effective_status == "absent_explicit" and _coerce_float(value) is None:
            if rule.absent_means == "missing":
                return (
                    "MISSING",
                    "Required measurement explicitly noted as unavailable/not obtained.",
                )
            return "FAILED", "Explicitly documented as absent/not performed."
        num = _coerce_float(value)
        if num is None or rule.threshold is None:
            return "MISSING", "Numeric measurement missing or unparseable from extracted fact."
        unit_suffix = f" {rule.unit}" if rule.unit else ""
        op_map = {
            "gte": (num >= rule.threshold, ">="),
            "lte": (num <= rule.threshold, "<="),
            "gt": (num > rule.threshold, ">"),
            "lt": (num < rule.threshold, "<"),
        }
        passed, sym = op_map[rule.operator]
        if passed:
            return (
                "PASSED",
                f"Measured {num:g}{unit_suffix} satisfies {sym} {rule.threshold:g}{unit_suffix}.",
            )
        return (
            "FAILED",
            f"Measured {num:g}{unit_suffix} fails required {sym} {rule.threshold:g}{unit_suffix}.",
        )

    if rule.operator == "in":
        if effective_status == "absent_explicit":
            return "FAILED", "Explicitly documented as absent/outside allowed categories."
        allowed_norm = {v.strip().lower() for v in rule.allowed_values}
        val_str = str(value).strip().lower() if value is not None else ""
        if val_str in allowed_norm:
            return (
                "PASSED",
                f"Documented value '{value}' is within allowed set {rule.allowed_values}.",
            )
        if not val_str:
            return "MISSING", "Categorical value not extracted."
        return "FAILED", f"Documented value '{value}' is outside allowed set {rule.allowed_values}."

    return "MISSING", f"Unsupported rule operator: {rule.operator}"


def _resolve_age_days(
    fact: ExtractedFact,
    reference_date: date | None = None,
) -> float | None:
    """Resolve measurement age in days from explicit observed_days_ago or ISO observed_date."""
    if fact.observed_days_ago is not None:
        return float(fact.observed_days_ago)
    if fact.observed_date and reference_date is not None:
        try:
            obs = date.fromisoformat(fact.observed_date.strip()[:10])
            return float((reference_date - obs).days)
        except ValueError:
            return None
    return None


def _grounded_list(chart_text: str, spans: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for s in spans:
        chk = verify_evidence_span(chart_text, s)
        if chk.grounded:
            norm = _normalize_ws(chk.span)
            if norm not in seen:
                seen.add(norm)
                out.append(chk.span)
    return out


def evaluate_checklist(
    checklist: ChecklistSpec,
    chart_text: str,
    extracted_facts: dict[str, ExtractedFact] | list[ExtractedFact],
    *,
    enforce_span_gate: bool = True,
    reference_date: date | None = None,
) -> VerificationResult:
    """Deterministically verify spans, conflicts, recency windows, and checklist rules."""
    fact_map: dict[str, ExtractedFact]
    if isinstance(extracted_facts, list):
        fact_map = {f.criterion_id: f for f in extracted_facts}
    else:
        fact_map = dict(extracted_facts)

    audits: list[CriterionAudit] = []
    missing_ids: list[str] = []
    failed_ids: list[str] = []
    conflict_ids: list[str] = []
    ungrounded_ids: list[str] = []
    confidences: list[float] = []

    for crit in checklist.criteria:
        fact = fact_map.get(crit.criterion_id)
        if fact is None:
            fact = ExtractedFact(
                criterion_id=crit.criterion_id,
                status="not_documented",
                value=None,
                evidence_span="",
                confidence=0.0,
                notes="Omitted from extractor output; treated as not_documented.",
            )

        grounded_sup = _grounded_list(chart_text, fact.supporting_spans)
        grounded_con = _grounded_list(chart_text, fact.contradicting_spans)

        combined_spans = list(fact.evidence_spans)
        if not combined_spans:
            combined_spans = [*fact.supporting_spans, *fact.contradicting_spans]

        span_check = verify_evidence_span(
            chart_text,
            fact.evidence_span,
            spans=combined_spans or None,
        )
        effective_status: FactStatus = fact.status
        downgraded = False
        promoted_conflict = False
        stale_rejected = False
        age_days = _resolve_age_days(fact, reference_date=reference_date)

        # 1. Deterministic cross-section conflict promotion:
        # If BOTH supporting and contradicting quotes ground distinctly in the chart,
        # promote to 'conflicting' -> CLINICIAN_REVIEW regardless of raw_status.
        sup_norms = {_normalize_ws(s) for s in grounded_sup}
        con_norms = {_normalize_ws(s) for s in grounded_con}
        if grounded_sup and grounded_con and (sup_norms != con_norms):
            if effective_status != "conflicting":
                promoted_conflict = True
            effective_status = "conflicting"
            # Re-verify span_check over the grounded pair so conflict provenance is grounded
            span_check = verify_evidence_span(
                chart_text,
                spans=[*grounded_sup, *grounded_con],
            )

        # 2. Deterministic verbatim-span gate
        if effective_status != "not_documented" and not span_check.grounded:
            ungrounded_ids.append(crit.criterion_id)
            if enforce_span_gate and effective_status in {"present", "absent_explicit"}:
                effective_status = "not_documented"
                downgraded = True

        # 3. Deterministic temporal / recency gate (RuleSpec.max_age_days)
        if (
            crit.rule.max_age_days is not None
            and effective_status == "present"
            and age_days is not None
            and age_days > crit.rule.max_age_days
        ):
            effective_status = "not_documented"
            stale_rejected = True

        outcome, reason = _evaluate_rule(crit, effective_status, fact.value)
        if promoted_conflict:
            reason = (
                "Deterministic conflict detector promoted criterion to 'conflicting' "
                f"(grounded supporting={len(grounded_sup)}, "
                f"contradicting={len(grounded_con)})."
            )
        elif stale_rejected:
            reason = (
                f"Stale measurement rejected deterministically ({age_days:g} days old > "
                f"max allowed {crit.rule.max_age_days} days)."
            )
        elif downgraded:
            reason = (
                f"Span gate downgraded raw '{fact.status}' to 'not_documented' "
                f"(ungrounded span: {span_check.match_type})."
            )

        if crit.required:
            if outcome == "CONFLICT":
                conflict_ids.append(crit.criterion_id)
            elif outcome == "FAILED":
                failed_ids.append(crit.criterion_id)
            elif outcome == "MISSING":
                missing_ids.append(crit.criterion_id)

        confidences.append(fact.confidence)
        audits.append(
            CriterionAudit(
                criterion_id=crit.criterion_id,
                label=crit.label,
                policy_quote=crit.policy_quote,
                required=crit.required,
                raw_status=fact.status,
                effective_status=effective_status,
                extracted_value=fact.value,
                observed_days_ago=age_days,
                max_age_days=crit.rule.max_age_days,
                confidence=fact.confidence,
                span_check=span_check,
                grounded_supporting_spans=grounded_sup,
                grounded_contradicting_spans=grounded_con,
                downgraded_by_span_gate=downgraded,
                promoted_to_conflict=promoted_conflict,
                stale_rejected=stale_rejected,
                outcome=outcome,
                reason=reason,
            )
        )

    if conflict_ids:
        decision: TriageDecision = "CLINICIAN_REVIEW"
    elif failed_ids:
        decision = "CRITERIA_NOT_MET"
    elif missing_ids:
        decision = "MISSING_REQUIRED_FACTS"
    else:
        decision = "READY"

    checklist_lines = [
        f"Policy pack: {checklist.pack_id} ({checklist.policy_source})",
        f"Deterministic routing decision: {decision} (span_gate_enforced={enforce_span_gate})",
        f"Missing required facts ({len(missing_ids)}): {missing_ids}",
        f"Failed criteria ({len(failed_ids)}): {failed_ids}",
        f"Conflicting documentation ({len(conflict_ids)}): {conflict_ids}",
        f"Ungrounded spans flagged ({len(ungrounded_ids)}): {ungrounded_ids}",
        "Clinician/staff must verify cited chart spans against the source EHR before action.",
    ]
    mean_conf = round(sum(confidences) / len(confidences), 4) if confidences else 0.0

    return VerificationResult(
        pack_id=checklist.pack_id,
        title=checklist.title,
        domain=checklist.domain,
        decision=decision,
        span_gate_enforced=enforce_span_gate,
        missing_criteria=missing_ids,
        failed_criteria=failed_ids,
        conflicting_criteria=conflict_ids,
        ungrounded_spans=ungrounded_ids,
        criterion_audits=audits,
        mean_confidence=mean_conf,
        hitl_gate=HITLGate(verification_checklist=checklist_lines),
    )


def parse_json_payload(raw_text: str) -> dict[str, Any]:
    """Robustly extract a JSON object from LLM output (handles fenced blocks / preamble)."""
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("Empty model response; expected JSON object.")

    # Strip fenced markdown blocks if present
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fenced:
        return json.loads(fenced.group(1))

    # Try direct parse
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # Fallback: locate outermost braces
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return json.loads(text[start : end + 1])

    raise ValueError(f"Could not locate JSON object in response: {text[:240]!r}")


def build_extraction_prompt(checklist: ChecklistSpec, chart_text: str) -> str:
    """Build the grounded fact-extraction prompt for MedGemma 2."""
    criteria_lines = []
    for c in checklist.criteria:
        recency_line = (
            f"\n  max_age_days: {c.rule.max_age_days} (extract observed_days_ago if age is stated)"
            if c.rule.max_age_days is not None
            else ""
        )
        criteria_lines.append(
            f'- criterion_id: "{c.criterion_id}"\n'
            f"  expected_type: {c.expected_type}{recency_line}\n"
            f"  question: {c.extraction_question}"
        )
    criteria_block = "\n".join(criteria_lines)
    return (
        f"Checklist: {checklist.title}\n\n"
        f"=== CLINICAL CHART (SYNTHETIC) ===\n{chart_text.strip()}\n=== END CHART ===\n\n"
        f"Extract ONLY what is explicitly documented in the chart for each criterion below:\n"
        f"{criteria_block}\n\n"
        "Respond with ONLY a single JSON object in this exact shape:\n"
        "{\n"
        '  "facts": [\n'
        "    {\n"
        '      "criterion_id": "<id>",\n'
        '      "status": "present" | "absent_explicit" | "not_documented" | "conflicting",\n'
        '      "value": <boolean | number | string | null>,\n'
        '      "observed_days_ago": <number | null>,\n'
        '      "evidence_spans": ["<verbatim quote(s) from chart>"],\n'
        '      "supporting_spans": ["<verbatim quote(s) showing fact/condition is present>"],\n'
        '      "contradicting_spans": ["<verbatim quote(s) denying or contradicting it>"],\n'
        '      "confidence": <float 0.0 to 1.0>,\n'
        '      "notes": "<brief note>"\n'
        "    }\n"
        "  ]\n"
        "}\n"
        "Remember: scan BOTH earlier copied headers/ROS AND later addenda/reports. If two "
        "sections disagree about the same criterion, include BOTH exact quotes in "
        "supporting_spans and contradicting_spans and set status='conflicting'. If omitted, "
        "ordered/pending, stale, or not performed today, set status='not_documented', "
        "value=null, and empty span lists []."
    )


def build_direct_decision_prompt(checklist: ChecklistSpec, chart_text: str) -> str:
    """Build the end-to-end direct decision prompt (baseline comparison)."""
    policy_lines = [f"- [{c.criterion_id}] {c.label}: {c.policy_quote}" for c in checklist.criteria]
    return (
        f"Policy: {checklist.title}\n"
        f"Policy Criteria:\n" + "\n".join(policy_lines) + "\n\n"
        f"=== CLINICAL CHART (SYNTHETIC) ===\n{chart_text.strip()}\n=== END CHART ===\n\n"
        "Decide whether this chart is READY, MISSING_REQUIRED_FACTS, CRITERIA_NOT_MET, or "
        "CLINICIAN_REVIEW (use CLINICIAN_REVIEW if the chart contradicts itself).\n"
        "Respond with ONLY a single JSON object:\n"
        "{\n"
        '  "decision": "READY | MISSING_REQUIRED_FACTS | CRITERIA_NOT_MET | CLINICIAN_REVIEW",\n'
        '  "confidence": <float 0.0 to 1.0>,\n'
        '  "missing_criteria": ["<criterion_id>"],\n'
        '  "rationale": "<brief explanation>"\n'
        "}"
    )


def parse_extracted_facts(
    raw_text: str,
    checklist: ChecklistSpec,
) -> tuple[list[ExtractedFact], str | None]:
    """Parse MedGemma 2 JSON extraction output into validated ExtractedFact records."""
    valid_statuses = {"present", "absent_explicit", "not_documented", "conflicting"}
    valid_ids = {c.criterion_id for c in checklist.criteria}
    try:
        payload = parse_json_payload(raw_text)
    except Exception as exc:  # noqa: BLE001
        return [], f"JSON parse error: {exc}"

    raw_facts = payload.get("facts")
    if not isinstance(raw_facts, list):
        return [], "Missing 'facts' list in JSON output."

    parsed: list[ExtractedFact] = []
    for item in raw_facts:
        if not isinstance(item, dict):
            continue
        cid = str(item.get("criterion_id", "")).strip()
        if cid not in valid_ids:
            continue
        raw_status = str(item.get("status", "not_documented")).strip().lower()
        status: FactStatus = raw_status if raw_status in valid_statuses else "not_documented"  # type: ignore[assignment]
        conf_val = _coerce_float(item.get("confidence"))
        conf = max(0.0, min(1.0, conf_val)) if conf_val is not None else 0.5

        def _str_list(val: Any) -> list[str]:
            if isinstance(val, list):
                return [str(s).strip() for s in val if s is not None and str(s).strip()]
            if isinstance(val, str) and val.strip():
                return [val.strip()]
            return []

        spans_list = _str_list(item.get("evidence_spans"))
        sup_list = _str_list(item.get("supporting_spans"))
        con_list = _str_list(item.get("contradicting_spans"))
        single_span = str(item.get("evidence_span") or "").strip()

        if not spans_list and (sup_list or con_list):
            spans_list = [*sup_list, *con_list]
        if not single_span and spans_list:
            single_span = " ... ".join(spans_list)
        elif single_span and not spans_list:
            spans_list = [single_span]

        obs_days = _coerce_float(item.get("observed_days_ago"))
        raw_obs_date = item.get("observed_date")
        obs_date = str(raw_obs_date).strip() if raw_obs_date else None

        parsed.append(
            ExtractedFact(
                criterion_id=cid,
                status=status,
                value=item.get("value"),
                evidence_span=single_span,
                evidence_spans=spans_list,
                supporting_spans=sup_list,
                contradicting_spans=con_list,
                observed_days_ago=obs_days,
                observed_date=obs_date,
                confidence=conf,
                notes=str(item.get("notes") or ""),
            )
        )
    return parsed, None


def build_extraction_json_schema(checklist: ChecklistSpec) -> dict[str, Any]:
    """Build a strict JSON Schema for OpenAI-compatible GBNF / structured decoding."""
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


def build_extraction_response_format(checklist: ChecklistSpec) -> dict[str, Any]:
    """Return an OpenAI-compatible `response_format` json_schema block for a checklist."""
    return {
        "type": "json_schema",
        "json_schema": {
            "name": f"extract_{checklist.pack_id}",
            "strict": True,
            "schema": build_extraction_json_schema(checklist),
        },
    }


def run_split_extraction(
    client: MedGemmaClient,
    checklist: ChecklistSpec,
    chart_text: str,
    *,
    max_tokens: int = 2048,
    temperature: float = 0.0,
    use_json_schema: bool = False,
    enable_thinking: bool | None = None,
) -> dict[str, Any]:
    """Run MedGemma 2 grounded extraction and compute both raw and span-gated verdicts."""
    prompt = build_extraction_prompt(checklist, chart_text)
    chat_kwargs: dict[str, Any] = {}
    if use_json_schema:
        chat_kwargs["response_format"] = build_extraction_response_format(checklist)
    if enable_thinking is not None:
        chat_kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": enable_thinking}}
    res = client.chat(
        messages=[
            {"role": "system", "content": EXTRACTOR_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
        **chat_kwargs,
    )
    facts, parse_error = parse_extracted_facts(res.content, checklist)
    raw_result = evaluate_checklist(checklist, chart_text, facts, enforce_span_gate=False)
    gated_result = evaluate_checklist(checklist, chart_text, facts, enforce_span_gate=True)
    if parse_error is not None:
        raw_result.decision = "PARSE_ERROR"
        gated_result.decision = "PARSE_ERROR"

    return {
        "parse_error": parse_error,
        "latency_s": res.latency_s,
        "prompt_tokens": res.prompt_tokens,
        "completion_tokens": res.completion_tokens,
        "finish_reason": res.finish_reason,
        "raw_response": res.content,
        "extracted_facts": [f.model_dump() for f in facts],
        "split_raw": raw_result.model_dump(),
        "split_span_gated": gated_result.model_dump(),
    }


def run_direct_decision(
    client: MedGemmaClient,
    checklist: ChecklistSpec,
    chart_text: str,
    *,
    max_tokens: int = 2048,
    temperature: float = 0.0,
    enable_thinking: bool | None = None,
) -> dict[str, Any]:
    """Run direct end-to-end decision baseline against MedGemma 2."""
    prompt = build_direct_decision_prompt(checklist, chart_text)
    chat_kwargs: dict[str, Any] = {}
    if enable_thinking is not None:
        chat_kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": enable_thinking}}
    res = client.chat(
        messages=[
            {"role": "system", "content": DIRECT_DECIDER_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
        **chat_kwargs,
    )
    valid_decisions = {
        "READY",
        "MISSING_REQUIRED_FACTS",
        "CRITERIA_NOT_MET",
        "CLINICIAN_REVIEW",
    }
    decision: str = "PARSE_ERROR"
    confidence: float = 0.5
    rationale: str = ""
    parse_error: str | None = None

    try:
        payload = parse_json_payload(res.content)
        raw_dec = str(payload.get("decision", "")).strip().upper()
        if raw_dec in valid_decisions:
            decision = raw_dec
        else:
            parse_error = f"Unexpected decision value: {raw_dec!r}"
        conf_val = _coerce_float(payload.get("confidence"))
        if conf_val is not None:
            confidence = max(0.0, min(1.0, conf_val))
        rationale = str(payload.get("rationale") or "")
    except Exception as exc:  # noqa: BLE001
        parse_error = f"JSON parse error: {exc}"

    return {
        "decision": decision,
        "confidence": confidence,
        "rationale": rationale,
        "parse_error": parse_error,
        "latency_s": res.latency_s,
        "prompt_tokens": res.prompt_tokens,
        "completion_tokens": res.completion_tokens,
        "finish_reason": res.finish_reason,
        "raw_response": res.content,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Split neuro-symbolic clinical chart extractor + declarative policy checker."
    )
    parser.add_argument(
        "--checklist",
        default=str(CHECKLISTS_DIR / "prior_auth_lumbar_mri.json"),
        help="Path to declarative JSON checklist pack.",
    )
    parser.add_argument("--chart-file", help="Path to synthetic plain-text chart file.")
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
    parser.add_argument(
        "--html-report",
        help="Optional path to write a standalone offline HTML clinician audit report.",
    )
    args = parser.parse_args()

    checklist = load_checklist(args.checklist)
    if args.chart_file:
        chart_text = Path(args.chart_file).read_text(encoding="utf-8")
    else:
        chart_text = (
            "SYNTHETIC CLINIC NOTE: 58-year-old adult with 3 months of low back pain radiating "
            "down the right posterior thigh into the lateral calf with tingling. Completed 8 weeks "
            "of outpatient physical therapy and scheduled naproxen without meaningful relief. "
            "Focused lumbar exam: positive right straight-leg raise at 40 degrees, 4+/5 right EHL "
            "strength, intact bilateral patellar reflexes. Patient explicitly denies saddle "
            "anesthesia and denies any bowel or bladder incontinence."
        )

    from workflows.client import MedGemmaClient

    client = MedGemmaClient(base_url=args.base_url, model=args.model)
    out = run_split_extraction(
        client,
        checklist,
        chart_text,
        max_tokens=args.max_tokens,
        use_json_schema=args.json_schema,
        enable_thinking=False if args.no_thinking else None,
    )
    print(json.dumps(out["split_span_gated"], indent=2))
    if args.html_report:
        from workflows.report_html import render_html_report

        gated_model = VerificationResult.model_validate(out["split_span_gated"])
        report_path = Path(args.html_report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            render_html_report(gated_model, chart_text, checklist),
            encoding="utf-8",
        )
    return 0 if out["parse_error"] is None else 1


if __name__ == "__main__":
    sys.exit(main())
