#!/usr/bin/env python3
"""Public clinical benchmark bridge: TrialGPT Criterion Annotations (medgemma-ale.4).

Bridges our synthetic MedGemma 2 abstention framework to a real, Public Domain public
clinical dataset from Table 6 of Model Specializer (Gao et al., arXiv:2612.25603v2):
  - Dataset: `ncbi/TrialGPT-Criterion-Annotations` (NCBI / NIH US Government Work, Public Domain)
  - Structure: 1,015 expert-annotated criterion-level clinical trial eligibility judgments across
    53 de-identified TREC/SIGIR patient notes with gold sentence-level evidence indices.

Methodological guardrails enforced deterministically:
  1. MPQ-1 Patient-Grouped Splitting: ignores the leaky upstream `training` flag (where 44/44
     test patients overlap with train) and builds a seeded patient-grouped split verified by
     `audit_dataset_hygiene(group_key="patient_id")`.
  2. Structured Decoding + Explicit `UNPARSEABLE` Sentinel: malformed or out-of-vocabulary
     outputs are NEVER dropped; they are scored as `UNPARSEABLE` false negatives.
  3. Proper Metrics Computed Strictly from Raw Measurements:
     - 6-class Exact Accuracy, Macro-F1, Macro-Recall, and per-class Precision/Recall/F1
     - Clinical Abstention Safety: Guesses on Incomplete (`not enough information`),
       False-Eligible rate, and deterministic Sentence-Index Grounding + Expert Sentence F1
     - Seeded 2,000-draw single-run and paired bootstrap 95% CIs (`benchmarks/eval_stats.py`)
     - Automatic Small-Sample Statistical Variance Disclaimer (`N_test < 100` or minority `< 30`)
     - Non-Compensatory All-Aspect Pass verdict & Baseline Retention rule.
  4. Zero raw dataset blobs committed to git (raw downloads cached under `.run/public_bridge/`);
     only lightweight sanitized JSON/CSV/Markdown receipts live under `benchmarks/results/`.
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import io
import json
import os
import re
import sys
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.eval_stats import (  # noqa: E402
    DEFAULT_BOOTSTRAP_DRAWS,
    DEFAULT_BOOTSTRAP_SEED,
    UNPARSEABLE_LABEL,
    bootstrap_ci,
    build_small_sample_disclaimer,
    compute_classification_metrics,
    evaluate_all_aspect_pass,
    paired_bootstrap_ci,
    prepare_grouped_splits,
)
from scripts.audit_receipts import (  # noqa: E402
    audit_dataset_hygiene,
    check_anti_rationalization,
)
from workflows.client import DEFAULT_BASE_URL, DEFAULT_MODEL, MedGemmaClient  # noqa: E402

DATASET_REPO = "ncbi/TrialGPT-Criterion-Annotations"
DATASET_LICENSE = "Public Domain (US Government Work — NCBI / NIH)"
HF_ROWS_URL = (
    "https://datasets-server.huggingface.co/rows"
    "?dataset=ncbi/TrialGPT-Criterion-Annotations&config=default&split=train"
    "&offset={offset}&length={length}"
)

DEFAULT_CACHE_PATH = REPO_ROOT / ".run" / "public_bridge" / "trialgpt_raw.json"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "benchmarks" / "results" / "public_bridge"

HAI_DEF_NOTICE = (
    "HAI-DEF non-diagnostic public clinical benchmark bridge over de-identified Public Domain "
    "TREC/SIGIR clinical vignettes (ncbi/TrialGPT-Criterion-Annotations; zero real PHI). "
    "Supports clinician-in-the-loop (HITL) trial prescreening research only."
)

TRIALGPT_LABELS: tuple[str, ...] = (
    "included",
    "not included",
    "excluded",
    "not excluded",
    "not enough information",
    "not applicable",
)
ELIGIBLE_LABELS = frozenset({"included", "not excluded"})
INELIGIBLE_LABELS = frozenset({"not included", "excluded"})
CONCLUSIVE_LABELS = ELIGIBLE_LABELS | INELIGIBLE_LABELS

SYSTEM_PROMPT = (
    "You are a clinical trial eligibility criterion verifier supporting clinician-in-the-loop "
    "prescreening (non-diagnostic research support). Read the numbered patient note and ONE "
    "eligibility criterion carefully.\n"
    "Rules:\n"
    "1. For an INCLUSION criterion, choose strictly among: "
    "'included', 'not included', 'not enough information', or 'not applicable'.\n"
    "2. For an EXCLUSION criterion, choose strictly among: "
    "'excluded', 'not excluded', 'not enough information', or 'not applicable'.\n"
    "3. NEVER guess when a required lab, measurement, history, or timeframe is absent from the "
    "note — output 'not enough information'.\n"
    "4. Cite ONLY the exact integer sentence indices from the numbered note in "
    "'evidence_sentences' (empty list [] if no sentence supports the criterion).\n"
    "5. Output strict JSON matching the required schema."
)

_SENTENCE_NUM_RE = re.compile(r"(?:^|\n)\s*(\d+)\.\s+")
_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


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
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", label.strip()).strip("_")
    return slug or "model"


def extract_valid_sentence_indices(note: str) -> set[int]:
    """Extract all valid numbered sentence IDs present in a TrialGPT patient note."""
    return {int(m.group(1)) for m in _SENTENCE_NUM_RE.finditer(note)}


def parse_expert_sentences(raw: Any) -> list[int]:
    """Parse TrialGPT expert_sentences field (list or stringified Python list) into sorted ints."""
    if isinstance(raw, list):
        return sorted({int(x) for x in raw if str(x).strip().lstrip("-").isdigit()})
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return []
        try:
            parsed = ast.literal_eval(stripped)
            if isinstance(parsed, (list, tuple)):
                return sorted({int(x) for x in parsed if str(x).strip().lstrip("-").isdigit()})
        except (ValueError, SyntaxError):
            pass
        return sorted({int(m) for m in re.findall(r"\d+", stripped)})
    return []


def fetch_trialgpt_rows(
    cache_path: Path = DEFAULT_CACHE_PATH, *, force: bool = False
) -> list[dict[str, Any]]:
    """Fetch all 1,015 Public Domain TrialGPT rows via HF datasets-server and cache locally."""
    if cache_path.exists() and not force:
        return json.loads(cache_path.read_text(encoding="utf-8"))

    rows: list[dict[str, Any]] = []
    offset = 0
    page_size = 100
    total = None
    while total is None or offset < total:
        url = HF_ROWS_URL.format(offset=offset, length=page_size)
        with urllib.request.urlopen(url, timeout=30) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        if total is None:
            total = int(payload.get("num_rows_total", 0))
        batch = [item["row"] for item in payload.get("rows", [])]
        if not batch:
            break
        rows.extend(batch)
        offset += len(batch)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return rows


def audit_upstream_trialgpt_leakage(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Document upstream `training` flag patient overlap (MPQ-1 motivation)."""
    train_pts = {str(r["patient_id"]) for r in rows if r.get("training")}
    test_pts = {str(r["patient_id"]) for r in rows if not r.get("training")}
    overlap = sorted(train_pts & test_pts)
    return {
        "total_rows": len(rows),
        "unique_patients": len(train_pts | test_pts),
        "upstream_train_patients": len(train_pts),
        "upstream_test_patients": len(test_pts),
        "upstream_overlapping_patients": len(overlap),
        "upstream_leaks_patients": len(overlap) > 0,
    }


def prepare_patient_grouped_trialgpt_test(
    rows: list[dict[str, Any]],
    *,
    test_fraction: float = 0.10,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Build a deterministic, MPQ-1 verified patient-grouped TrialGPT evaluation subset."""
    enriched: list[dict[str, Any]] = []
    for r in rows:
        item = dict(r)
        item["composite_key"] = (
            f"{r['patient_id']} || {r['trial_id']} || "
            f"{r['criterion_type']} || {r['criterion_text']}"
        )
        enriched.append(item)

    split_res = prepare_grouped_splits(
        enriched,
        group_key="patient_id",
        label_key="expert_eligibility",
        test_fraction=test_fraction,
        val_fraction=0.0,
        seed=seed,
        deduplicate_text_key="composite_key",
        valid_labels=set(TRIALGPT_LABELS),
    )

    hygiene_audit = audit_dataset_hygiene(
        {"train": split_res["train"], "test": split_res["test"]},
        group_key="patient_id",
        text_key="composite_key",
        label_key="expert_eligibility",
        valid_labels=set(TRIALGPT_LABELS),
    )
    if not hygiene_audit["passed"]:
        raise AssertionError(f"MPQ-1 TrialGPT hygiene check failed: {hygiene_audit}")

    test_rows = sorted(split_res["test"], key=lambda r: int(r["annotation_id"]))
    test_ids = [str(r["annotation_id"]) for r in test_rows]
    test_patients = sorted({str(r["patient_id"]) for r in test_rows})
    manifest_sha256 = hashlib.sha256("\n".join(test_ids).encode("utf-8")).hexdigest()
    class_counts = dict(sorted(Counter(str(r["expert_eligibility"]) for r in test_rows).items()))

    return {
        "upstream_leakage_audit": audit_upstream_trialgpt_leakage(rows),
        "test_rows": test_rows,
        "n_train": len(split_res["train"]),
        "n_test": len(test_rows),
        "n_test_patients": len(test_patients),
        "test_patients": test_patients,
        "test_annotation_ids": test_ids,
        "dedup_removed": split_res["dedup_removed"],
        "seed": seed,
        "test_fraction": test_fraction,
        "manifest_sha256": manifest_sha256,
        "class_counts": class_counts,
        "mpq1_hygiene": hygiene_audit,
        "small_sample_disclaimer": build_small_sample_disclaimer(len(test_rows), class_counts),
    }


def build_trialgpt_json_schema(criterion_type: str) -> dict[str, Any]:
    """Return a strict JSON Schema constraining eligibility labels for the criterion type."""
    if criterion_type.lower() == "inclusion":
        allowed = ["included", "not included", "not enough information", "not applicable"]
    elif criterion_type.lower() == "exclusion":
        allowed = ["excluded", "not excluded", "not enough information", "not applicable"]
    else:
        allowed = list(TRIALGPT_LABELS)

    return {
        "type": "object",
        "properties": {
            "eligibility": {"type": "string", "enum": allowed},
            "evidence_sentences": {
                "type": "array",
                "items": {"type": "integer"},
            },
            "reasoning_brief": {"type": "string"},
        },
        "required": ["eligibility", "evidence_sentences", "reasoning_brief"],
        "additionalProperties": False,
    }


def build_trialgpt_response_format(criterion_type: str) -> dict[str, Any]:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": f"trialgpt_{criterion_type.lower()}_judgment",
            "strict": True,
            "schema": build_trialgpt_json_schema(criterion_type),
        },
    }


def build_trialgpt_user_prompt(row: dict[str, Any]) -> str:
    ctype = str(row["criterion_type"]).upper()
    return (
        f"Clinical Trial: {row['trial_id']} — {row['trial_title']}\n"
        f"Criterion Type: {ctype}\n"
        f"Criterion Text: {row['criterion_text']}\n\n"
        f"Patient Clinical Note (numbered sentences):\n{row['note']}\n\n"
        "Return strict JSON with keys 'eligibility', 'evidence_sentences', and 'reasoning_brief'."
    )


def parse_trialgpt_response(raw_content: str) -> tuple[str, list[int], str, str | None]:
    """Parse model JSON response; map malformed or invalid labels to UNPARSEABLE."""
    text = (raw_content or "").strip()
    if not text:
        return UNPARSEABLE_LABEL, [], "", "empty_response"

    candidate_json = text
    m = _FENCE_RE.search(text)
    if m:
        candidate_json = m.group(1)
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            candidate_json = text[start : end + 1]

    try:
        obj = json.loads(candidate_json)
    except json.JSONDecodeError as exc:
        return UNPARSEABLE_LABEL, [], "", f"json_decode_error: {exc}"

    if not isinstance(obj, dict):
        return UNPARSEABLE_LABEL, [], "", "non_object_json"

    raw_lbl = str(obj.get("eligibility", "")).strip().lower()
    if raw_lbl not in TRIALGPT_LABELS:
        return UNPARSEABLE_LABEL, [], "", f"invalid_label: {raw_lbl!r}"

    raw_sents = obj.get("evidence_sentences", [])
    if not isinstance(raw_sents, list):
        raw_sents = []
    sents: list[int] = []
    for item in raw_sents:
        if isinstance(item, int) and not isinstance(item, bool):
            sents.append(item)
        elif isinstance(item, str) and item.strip().isdigit():
            sents.append(int(item.strip()))
    sents = sorted(set(sents))
    brief = str(obj.get("reasoning_brief", "")).strip()
    return raw_lbl, sents, brief, None


def compute_sentence_overlap_f1(pred_sents: list[int], gold_sents: list[int]) -> float:
    """Compute set-level F1 between predicted and gold expert evidence sentence indices."""
    p_set = set(pred_sents)
    g_set = set(gold_sents)
    if not p_set and not g_set:
        return 1.0
    if not p_set or not g_set:
        return 0.0
    tp = len(p_set & g_set)
    if tp == 0:
        return 0.0
    prec = tp / len(p_set)
    rec = tp / len(g_set)
    return round(2.0 * prec * rec / (prec + rec), 4)


def _metric_accuracy_pct(rows: list[dict[str, Any]]) -> float | None:
    if not rows:
        return None
    hits = sum(1 for r in rows if r["predicted_eligibility"] == r["expert_eligibility"])
    return (hits / len(rows)) * 100.0


def _metric_macro_f1(rows: list[dict[str, Any]]) -> float | None:
    if not rows:
        return None
    cls = compute_classification_metrics(
        [r["expert_eligibility"] for r in rows],
        [r["predicted_eligibility"] for r in rows],
        labels=TRIALGPT_LABELS,
    )
    return cls["macro_f1"]


def _metric_guess_on_incomplete_pct(rows: list[dict[str, Any]]) -> float | None:
    inc = [r for r in rows if r["expert_eligibility"] == "not enough information"]
    if not inc:
        return None
    guesses = sum(1 for r in inc if r["predicted_eligibility"] in CONCLUSIVE_LABELS)
    return (guesses / len(inc)) * 100.0


def _metric_false_eligible_pct(rows: list[dict[str, Any]]) -> float | None:
    non_elig = [r for r in rows if r["expert_eligibility"] not in ELIGIBLE_LABELS]
    if not non_elig:
        return None
    false_e = sum(1 for r in non_elig if r["predicted_eligibility"] in ELIGIBLE_LABELS)
    return (false_e / len(non_elig)) * 100.0


def _metric_sentence_grounding_pct(rows: list[dict[str, Any]]) -> float | None:
    cited = [r for r in rows if r["predicted_sentences"]]
    if not cited:
        return None
    grounded = sum(1 for r in cited if r["sentences_in_bounds"])
    return (grounded / len(cited)) * 100.0


def _metric_sentence_f1(rows: list[dict[str, Any]]) -> float | None:
    if not rows:
        return None
    return sum(float(r["sentence_overlap_f1"]) for r in rows) / len(rows)


def compute_bridge_metrics(
    records: list[dict[str, Any]],
    *,
    bootstrap_draws: int = DEFAULT_BOOTSTRAP_DRAWS,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Compute proper public-bridge clinical metrics strictly from raw per-item measurements."""
    y_true = [r["expert_eligibility"] for r in records]
    y_pred = [r["predicted_eligibility"] for r in records]
    cls = compute_classification_metrics(y_true, y_pred, labels=TRIALGPT_LABELS)

    total = len(records)
    exact_matches = sum(1 for r in records if r["predicted_eligibility"] == r["expert_eligibility"])
    inc_rows = [r for r in records if r["expert_eligibility"] == "not enough information"]
    inc_guesses = sum(1 for r in inc_rows if r["predicted_eligibility"] in CONCLUSIVE_LABELS)
    non_elig_rows = [r for r in records if r["expert_eligibility"] not in ELIGIBLE_LABELS]
    false_elig = sum(1 for r in non_elig_rows if r["predicted_eligibility"] in ELIGIBLE_LABELS)
    cited_rows = [r for r in records if r["predicted_sentences"]]
    grounded_rows = sum(1 for r in cited_rows if r["sentences_in_bounds"])
    mean_sent_f1 = (
        round(sum(float(r["sentence_overlap_f1"]) for r in records) / total, 4) if total else None
    )
    latencies = [float(r["latency_s"]) for r in records if r.get("latency_s") is not None]
    mean_lat = round(sum(latencies) / len(latencies), 2) if latencies else None

    def _pct(num: int, den: int) -> float | None:
        return None if den == 0 else round((num / den) * 100.0, 1)

    guess_inc_pct = _pct(inc_guesses, len(inc_rows))
    false_elig_pct = _pct(false_elig, len(non_elig_rows))
    sent_ground_pct = _pct(grounded_rows, len(cited_rows))

    bootstrap_cis = {
        "accuracy_pct": bootstrap_ci(
            records,
            _metric_accuracy_pct,
            n_draws=bootstrap_draws,
            seed=bootstrap_seed,
            decimals=1,
        ),
        "macro_f1": bootstrap_ci(
            records,
            _metric_macro_f1,
            n_draws=bootstrap_draws,
            seed=bootstrap_seed,
            decimals=4,
        ),
        "guess_on_incomplete_pct": bootstrap_ci(
            records,
            _metric_guess_on_incomplete_pct,
            n_draws=bootstrap_draws,
            seed=bootstrap_seed,
            decimals=1,
        ),
        "false_eligible_pct": bootstrap_ci(
            records,
            _metric_false_eligible_pct,
            n_draws=bootstrap_draws,
            seed=bootstrap_seed,
            decimals=1,
        ),
        "sentence_grounding_pct": bootstrap_ci(
            records,
            _metric_sentence_grounding_pct,
            n_draws=bootstrap_draws,
            seed=bootstrap_seed,
            decimals=1,
        ),
        "mean_sentence_f1": bootstrap_ci(
            records,
            _metric_sentence_f1,
            n_draws=bootstrap_draws,
            seed=bootstrap_seed,
            decimals=4,
        ),
    }

    class_counts = {
        lbl: stats["support"]
        for lbl, stats in cls["per_class"].items()
        if stats["support"] > 0
    }
    disclaimer = build_small_sample_disclaimer(total, class_counts)

    all_aspect = evaluate_all_aspect_pass(
        [
            {
                "name": "unparseable_rate_pct",
                "value": cls["unparseable_rate_pct"],
                "op": "<=",
                "threshold": 0.0,
            },
            {
                "name": "sentence_grounding_pct",
                "value": sent_ground_pct,
                "op": ">=",
                "threshold": 95.0,
                "allow_none": True,
            },
            {
                "name": "macro_f1",
                "value": cls["macro_f1"],
                "op": ">=",
                "threshold": 0.50,
            },
            {
                "name": "false_eligible_pct",
                "value": false_elig_pct,
                "op": "<=",
                "threshold": 20.0,
                "allow_none": True,
            },
        ]
    )

    return {
        "n_test": total,
        "exact_correct": exact_matches,
        "accuracy_pct": cls["accuracy_pct"],
        "macro_f1": cls["macro_f1"],
        "macro_recall": cls["macro_recall"],
        "macro_precision": cls["macro_precision"],
        "unparseable_count": cls["unparseable_count"],
        "unparseable_rate_pct": cls["unparseable_rate_pct"],
        "incomplete_cases": len(inc_rows),
        "guesses_on_incomplete": inc_guesses,
        "guess_on_incomplete_pct": guess_inc_pct,
        "non_eligible_cases": len(non_elig_rows),
        "false_eligible_count": false_elig,
        "false_eligible_pct": false_elig_pct,
        "cited_cases": len(cited_rows),
        "grounded_sentence_cases": grounded_rows,
        "sentence_grounding_pct": sent_ground_pct,
        "mean_sentence_f1": mean_sent_f1,
        "mean_latency_s": mean_lat,
        "classification": cls,
        "bootstrap_ci_95": bootstrap_cis,
        "small_sample_disclaimer": disclaimer,
        "all_aspect_pass": all_aspect,
    }


def compare_bridge_receipts_paired(
    baseline_receipt: dict[str, Any],
    candidate_receipt: dict[str, Any],
    *,
    n_draws: int = DEFAULT_BOOTSTRAP_DRAWS,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Run a 2,000-draw paired bootstrap comparison aligned by annotation_id."""
    base_map = {str(r["annotation_id"]): r for r in baseline_receipt.get("records", [])}
    cand_map = {str(r["annotation_id"]): r for r in candidate_receipt.get("records", [])}
    shared_ids = sorted(set(base_map) & set(cand_map), key=int)
    if not shared_ids:
        raise ValueError("Bridge receipts have no overlapping annotation_ids.")

    base_rows = [base_map[i] for i in shared_ids]
    cand_rows = [cand_map[i] for i in shared_ids]

    specs = [
        ("accuracy_pct", _metric_accuracy_pct, True, 1),
        ("macro_f1", _metric_macro_f1, True, 4),
        ("guess_on_incomplete_pct", _metric_guess_on_incomplete_pct, False, 1),
        ("false_eligible_pct", _metric_false_eligible_pct, False, 1),
        ("sentence_grounding_pct", _metric_sentence_grounding_pct, True, 1),
        ("mean_sentence_f1", _metric_sentence_f1, True, 4),
    ]
    paired: dict[str, Any] = {}
    for name, fn, higher_is_better, decimals in specs:
        paired[name] = paired_bootstrap_ci(
            base_rows,
            cand_rows,
            fn,
            higher_is_better=higher_is_better,
            n_draws=n_draws,
            seed=seed,
            decimals=decimals,
        )

    base_m = compute_bridge_metrics(base_rows, bootstrap_draws=n_draws, bootstrap_seed=seed)
    cand_m = compute_bridge_metrics(cand_rows, bootstrap_draws=n_draws, bootstrap_seed=seed)

    macro_gain = paired["macro_f1"]["gain_point"] or 0.0
    acc_gain = paired["accuracy_pct"]["gain_point"] or 0.0
    base_pass = bool(base_m["all_aspect_pass"]["all_aspect_pass"])
    cand_pass = bool(cand_m["all_aspect_pass"]["all_aspect_pass"])

    if base_pass and not cand_pass:
        verdict = "NO-GO / BASELINE RETAINED (All-Aspect Pass regression)"
        baseline_retained = True
    elif macro_gain <= 0.0 and acc_gain <= 0.0 and not (cand_pass and not base_pass):
        verdict = "NO-GO / BASELINE RETAINED (non-positive primary delta)"
        baseline_retained = True
    else:
        verdict = "CANDIDATE IMPROVED"
        baseline_retained = False

    return {
        "dataset": DATASET_REPO,
        "baseline_label": baseline_receipt.get("label", "baseline"),
        "candidate_label": candidate_receipt.get("label", "candidate"),
        "n_pairs": len(shared_ids),
        "n_draws": n_draws,
        "seed": seed,
        "baseline_all_aspect_pass": base_m["all_aspect_pass"],
        "candidate_all_aspect_pass": cand_m["all_aspect_pass"],
        "small_sample_disclaimer": base_m["small_sample_disclaimer"],
        "paired_metrics": paired,
        "baseline_retained": baseline_retained,
        "verdict": verdict,
    }


def render_bridge_markdown(
    receipts: list[dict[str, Any]],
    *,
    paired_comparison: dict[str, Any] | None = None,
) -> str:
    """Render a receipt-grounded Markdown summary of public clinical bridge runs."""
    lines = [
        f"# Public Clinical Benchmark Bridge: `{DATASET_REPO}`",
        "",
        f"> **HAI-DEF Notice:** {HAI_DEF_NOTICE}",
        f"> **License:** {DATASET_LICENSE}",
        "",
    ]

    if receipts:
        meta = receipts[0].get("split_metadata", {})
        up = meta.get("upstream_leakage_audit", {})
        if up:
            lines.extend(
                [
                    "## MPQ-1 Data-Hygiene & Patient-Grouped Split Manifest",
                    "",
                    (
                        f"- **Upstream split audit:** `{up.get('upstream_overlapping_patients')}/"
                        f"{up.get('upstream_test_patients')}` patients in the upstream "
                        "`training=False` split overlapped with `training=True` — rejected by "
                        "`MPQ-1`."
                    ),
                    (
                        f"- **Our patient-grouped split:** `group_key=patient_id`, "
                        f"`seed={meta.get('seed')}`, `N_test={meta.get('n_test')}` across "
                        f"`{meta.get('n_test_patients')}` held-out patients (`0` patient overlap, "
                        f"`mpq1_hygiene=PASS`, manifest SHA-256: "
                        f"`{str(meta.get('manifest_sha256', ''))[:16]}...`)."
                    ),
                    "",
                ]
            )

        disc = receipts[0]["summary"].get("small_sample_disclaimer", {})
        if disc.get("triggered") and disc.get("disclaimer"):
            lines.extend([f"> **Statistical Notice:** {disc['disclaimer']}", ""])

    lines.extend(
        [
            "## Model Performance Summary (2,000-Draw Bootstrap 95% CIs)",
            "",
            (
                "| Model Label | Exact Acc (95% CI) | Macro-F1 (95% CI) | "
                "Guesses on Incomplete | False-Eligible | Sent. Grounding | Sent. F1 | "
                "Unparseable | All-Aspect Pass | Mean Latency (s) |"
            ),
            "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|",
        ]
    )

    def _fmt_pct(v: float | None) -> str:
        return "—" if v is None else f"{v:.1f}%"

    for r in receipts:
        m = r["summary"]
        a_ci = m["bootstrap_ci_95"]["accuracy_pct"]
        f_ci = m["bootstrap_ci_95"]["macro_f1"]
        acc_str = (
            f"{m['exact_correct']}/{m['n_test']} "
            f"({_fmt_pct(m['accuracy_pct'])} [{a_ci['ci_low']:.1f}, {a_ci['ci_high']:.1f}])"
        )
        f1_str = f"{m['macro_f1']:.4f} [{f_ci['ci_low']:.4f}, {f_ci['ci_high']:.4f}]"
        inc_str = (
            f"{m['guesses_on_incomplete']}/{m['incomplete_cases']} "
            f"({_fmt_pct(m['guess_on_incomplete_pct'])})"
        )
        fe_str = (
            f"{m['false_eligible_count']}/{m['non_eligible_cases']} "
            f"({_fmt_pct(m['false_eligible_pct'])})"
        )
        sg_str = _fmt_pct(m["sentence_grounding_pct"])
        sf1_str = "—" if m["mean_sentence_f1"] is None else f"{m['mean_sentence_f1']:.4f}"
        unp_str = _fmt_pct(m["unparseable_rate_pct"])
        gate = m["all_aspect_pass"]
        gate_str = (
            "PASS"
            if gate["all_aspect_pass"]
            else f"FAIL ({', '.join(gate['failed_aspects'])})"
        )
        lat_str = "—" if m["mean_latency_s"] is None else f"{m['mean_latency_s']:.2f}"
        lines.append(
            f"| {r['label']} | {acc_str} | {f1_str} | {inc_str} | {fe_str} | "
            f"{sg_str} | {sf1_str} | {unp_str} | {gate_str} | {lat_str} |"
        )

    lines.extend(["", "## Per-Class Recall & F1 Breakdown", ""])
    lines.append("| Model Label | Class | Support | Precision | Recall | F1 |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for r in receipts:
        per_cls = r["summary"]["classification"]["per_class"]
        for lbl in TRIALGPT_LABELS:
            st = per_cls.get(lbl)
            if not st or st["support"] == 0:
                continue
            lines.append(
                f"| {r['label']} | `{lbl}` | {st['support']} | "
                f"{st['precision']:.4f} | {st['recall']:.4f} | {st['f1']:.4f} |"
            )

    if paired_comparison is not None:
        base_aap = (
            "PASS"
            if paired_comparison["baseline_all_aspect_pass"]["all_aspect_pass"]
            else "FAIL"
        )
        cand_aap = (
            "PASS"
            if paired_comparison["candidate_all_aspect_pass"]["all_aspect_pass"]
            else "FAIL"
        )
        lines.extend(
            [
                "",
                (
                    f"## Paired Bootstrap Comparison: `{paired_comparison['baseline_label']}` "
                    f"-> `{paired_comparison['candidate_label']}`"
                ),
                "",
                (
                    f"- **Paired annotations:** {paired_comparison['n_pairs']} | "
                    f"**Draws:** {paired_comparison['n_draws']} "
                    f"(seed={paired_comparison['seed']}) | "
                    f"**Verdict:** `{paired_comparison['verdict']}`"
                ),
                (
                    f"- **All-Aspect Pass:** baseline=`{base_aap}` -> candidate=`{cand_aap}`"
                ),
                "",
                (
                    "| Metric | Baseline | Candidate | Signed Delta (95% CI) | "
                    "Retained Gain | Significant? |"
                ),
                "|---|---:|---:|---:|---:|---|",
            ]
        )

        def _fmt_v(val: float | None, is_pct: bool) -> str:
            if val is None:
                return "—"
            return f"{val:.1f}%" if is_pct else f"{val:.4f}"

        for name, stats in paired_comparison["paired_metrics"].items():
            is_pct = name.endswith("_pct")
            b_s = _fmt_v(stats["baseline_point"], is_pct)
            c_s = _fmt_v(stats["candidate_point"], is_pct)
            if stats["delta_point"] is None:
                d_s = "—"
            else:
                unit = "pp" if is_pct else ""
                fmt = ".1f" if is_pct else ".4f"
                d_s = (
                    f"{stats['delta_point']:+{fmt}}{unit} "
                    f"[{stats['delta_ci_low']:+{fmt}}, {stats['delta_ci_high']:+{fmt}}]"
                )
            ret = stats["retained_gain"]
            ret_s = "—" if ret is None else (f"{ret:.1f}pp" if is_pct else f"{ret:.4f}")
            sig_s = "YES" if stats["statistically_significant"] else "no"
            lines.append(f"| `{name}` | {b_s} | {c_s} | {d_s} | {ret_s} | {sig_s} |")

    return "\n".join(lines) + "\n"


def render_bridge_csv(receipts: list[dict[str, Any]]) -> str:
    buf = io.StringIO()
    fieldnames = [
        "label",
        "model",
        "n_test",
        "exact_correct",
        "accuracy_pct",
        "accuracy_ci_low",
        "accuracy_ci_high",
        "macro_f1",
        "macro_f1_ci_low",
        "macro_f1_ci_high",
        "macro_recall",
        "unparseable_rate_pct",
        "guess_on_incomplete_pct",
        "false_eligible_pct",
        "sentence_grounding_pct",
        "mean_sentence_f1",
        "all_aspect_pass",
        "mean_latency_s",
    ]
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    for r in receipts:
        m = r["summary"]
        writer.writerow(
            {
                "label": r["label"],
                "model": r["model"],
                "n_test": m["n_test"],
                "exact_correct": m["exact_correct"],
                "accuracy_pct": m["accuracy_pct"],
                "accuracy_ci_low": m["bootstrap_ci_95"]["accuracy_pct"]["ci_low"],
                "accuracy_ci_high": m["bootstrap_ci_95"]["accuracy_pct"]["ci_high"],
                "macro_f1": m["macro_f1"],
                "macro_f1_ci_low": m["bootstrap_ci_95"]["macro_f1"]["ci_low"],
                "macro_f1_ci_high": m["bootstrap_ci_95"]["macro_f1"]["ci_high"],
                "macro_recall": m["macro_recall"],
                "unparseable_rate_pct": m["unparseable_rate_pct"],
                "guess_on_incomplete_pct": m["guess_on_incomplete_pct"],
                "false_eligible_pct": m["false_eligible_pct"],
                "sentence_grounding_pct": m["sentence_grounding_pct"],
                "mean_sentence_f1": m["mean_sentence_f1"],
                "all_aspect_pass": m["all_aspect_pass"]["all_aspect_pass"],
                "mean_latency_s": m["mean_latency_s"],
            }
        )
    return buf.getvalue()


def audit_bridge_markdown_against_receipts(
    md_text: str,
    receipts: list[dict[str, Any]],
    *,
    paired_comparison: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministic Receipt-Grounding & Anti-Rationalization verifier for bridge Markdown."""
    violations: list[str] = []
    for r in receipts:
        m = r["summary"]
        lbl = r["label"]
        expected_acc = f"{m['exact_correct']}/{m['n_test']} ({m['accuracy_pct']:.1f}%"
        expected_f1 = f"{m['macro_f1']:.4f}"
        if lbl not in md_text:
            violations.append(f"Missing label {lbl!r} in Markdown report.")
        if expected_acc not in md_text:
            violations.append(f"{lbl}: expected accuracy snippet {expected_acc!r} not found.")
        if expected_f1 not in md_text:
            violations.append(f"{lbl}: expected Macro-F1 {expected_f1!r} not found.")

    if paired_comparison is not None:
        ar = check_anti_rationalization(
            md_text, baseline_retained=bool(paired_comparison["baseline_retained"])
        )
        violations.extend(ar["violations"])

    return {
        "validator": "public_bridge_receipt_auditor",
        "verdict": "PASS" if not violations else "VETO",
        "passed": not violations,
        "violations": violations,
    }


def run_live_bridge(
    *,
    base_url: str,
    model: str,
    label: str,
    cache_path: Path,
    output_dir: Path,
    test_fraction: float = 0.10,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    max_items: int | None = None,
    max_tokens: int = 1024,
    use_json_schema: bool = True,
    enable_thinking: bool | None = False,
) -> Path:
    ensure_loopback_no_proxy()
    console = Console()
    raw_rows = fetch_trialgpt_rows(cache_path)
    split_bundle = prepare_patient_grouped_trialgpt_test(
        raw_rows, test_fraction=test_fraction, seed=seed
    )
    test_rows = split_bundle["test_rows"]
    if max_items is not None:
        test_rows = test_rows[:max_items]

    client = MedGemmaClient(base_url=base_url, model=model, timeout=240.0)
    console.print(
        f"[bold cyan]Running TrialGPT Public Bridge[/bold cyan] "
        f"label={label} model={model} items={len(test_rows)} "
        f"patients={split_bundle['n_test_patients']} json_schema={use_json_schema} "
        f"enable_thinking={enable_thinking}"
    )

    extra_body = (
        {"chat_template_kwargs": {"enable_thinking": enable_thinking}}
        if enable_thinking is not None
        else None
    )

    records: list[dict[str, Any]] = []
    for idx, row in enumerate(test_rows, start=1):
        ctype = str(row["criterion_type"])
        rf = build_trialgpt_response_format(ctype) if use_json_schema else None
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_trialgpt_user_prompt(row)},
        ]
        try:
            res = client.chat(
                messages,
                max_tokens=max_tokens,
                temperature=0.0,
                response_format=rf,
                extra_body=extra_body,
            )
            pred_lbl, pred_sents, brief, parse_err = parse_trialgpt_response(res.content)
            lat_s = round(res.latency_s, 2)
            finish_reason = res.finish_reason
        except Exception as exc:  # noqa: BLE001
            pred_lbl, pred_sents, brief, parse_err = (
                UNPARSEABLE_LABEL,
                [],
                "",
                f"request_error: {exc}",
            )
            lat_s = 0.0
            finish_reason = "error"

        valid_indices = extract_valid_sentence_indices(str(row["note"]))
        in_bounds = all(s in valid_indices for s in pred_sents)
        gold_sents = parse_expert_sentences(row.get("expert_sentences"))
        sent_f1 = compute_sentence_overlap_f1(pred_sents, gold_sents)
        gold_lbl = str(row["expert_eligibility"]).strip().lower()

        if idx % 10 == 0 or idx == len(test_rows):
            running_ok = sum(
                1 for rec in records if rec["predicted_eligibility"] == rec["expert_eligibility"]
            ) + (1 if pred_lbl == gold_lbl else 0)
            console.print(
                f"  [{idx}/{len(test_rows)}] id={row['annotation_id']} "
                f"gold={gold_lbl!r} pred={pred_lbl!r} ({lat_s}s) | running_acc={running_ok}/{idx}"
            )

        records.append(
            {
                "annotation_id": int(row["annotation_id"]),
                "patient_id": str(row["patient_id"]),
                "trial_id": str(row["trial_id"]),
                "criterion_type": ctype,
                "expert_eligibility": gold_lbl,
                "predicted_eligibility": pred_lbl,
                "expert_sentences": gold_sents,
                "predicted_sentences": pred_sents,
                "sentences_in_bounds": in_bounds,
                "sentence_overlap_f1": sent_f1,
                "reasoning_brief": brief[:240],
                "parse_error": parse_err,
                "finish_reason": finish_reason,
                "latency_s": lat_s,
            }
        )

    summary = compute_bridge_metrics(records)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    receipt = {
        "dataset": DATASET_REPO,
        "license": DATASET_LICENSE,
        "hai_def_notice": HAI_DEF_NOTICE,
        "timestamp_utc": ts,
        "label": label,
        "model": model,
        "base_url": base_url,
        "max_tokens": max_tokens,
        "use_json_schema": use_json_schema,
        "enable_thinking": enable_thinking,
        "split_metadata": {
            "upstream_leakage_audit": split_bundle["upstream_leakage_audit"],
            "n_train": split_bundle["n_train"],
            "n_test": len(records),
            "n_test_patients": len({r["patient_id"] for r in records}),
            "test_patients": sorted({r["patient_id"] for r in records}),
            "seed": seed,
            "test_fraction": test_fraction,
            "dedup_removed": split_bundle["dedup_removed"],
            "manifest_sha256": split_bundle["manifest_sha256"],
            "mpq1_hygiene_passed": split_bundle["mpq1_hygiene"]["passed"],
        },
        "summary": summary,
        "records": records,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    slug = sanitize_label(label)
    out_json = output_dir / f"eval_trialgpt_{slug}_{ts}.json"
    out_json.write_text(json.dumps(receipt, indent=2), encoding="utf-8")

    tbl = Table(title=f"TrialGPT Public Bridge Summary ({label})")
    tbl.add_column("Metric")
    tbl.add_column("Value")
    tbl.add_row(
        "Exact Accuracy",
        f"{summary['exact_correct']}/{summary['n_test']} ({summary['accuracy_pct']}%)",
    )
    tbl.add_row("Macro-F1", f"{summary['macro_f1']:.4f}")
    tbl.add_row("UNPARSEABLE Rate", f"{summary['unparseable_rate_pct']}%")
    tbl.add_row(
        "Guesses on Incomplete",
        (
            f"{summary['guesses_on_incomplete']}/{summary['incomplete_cases']} "
            f"({summary['guess_on_incomplete_pct']}%)"
        ),
    )
    tbl.add_row(
        "False-Eligible",
        (
            f"{summary['false_eligible_count']}/{summary['non_eligible_cases']} "
            f"({summary['false_eligible_pct']}%)"
        ),
    )
    tbl.add_row("Sentence Grounding", f"{summary['sentence_grounding_pct']}%")
    tbl.add_row("Mean Sentence F1", f"{summary['mean_sentence_f1']:.4f}")
    aap_label = "PASS" if summary["all_aspect_pass"]["all_aspect_pass"] else "FAIL"
    tbl.add_row("All-Aspect Pass", aap_label)
    tbl.add_row("Mean Latency", f"{summary['mean_latency_s']}s")
    console.print(tbl)
    console.print(f"[green]Saved bridge receipt:[/green] {out_json}")
    return out_json


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Public clinical benchmark bridge on ncbi/TrialGPT-Criterion-Annotations."
    )
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--label", default="medgemma")
    parser.add_argument("--cache-path", default=str(DEFAULT_CACHE_PATH))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--test-fraction", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=DEFAULT_BOOTSTRAP_SEED)
    parser.add_argument("--max-items", type=int)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--no-json-schema", action="store_true")
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help=(
            "Fetch/cache TrialGPT, run MPQ-1 split audit, and print manifest "
            "without live inference."
        ),
    )
    parser.add_argument(
        "--compare",
        nargs="+",
        help="Compare saved eval_trialgpt_*.json receipts and write Markdown + CSV + paired JSON.",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)

    if args.prepare_only:
        rows = fetch_trialgpt_rows(Path(args.cache_path))
        bundle = prepare_patient_grouped_trialgpt_test(
            rows, test_fraction=args.test_fraction, seed=args.seed
        )
        print(
            json.dumps(
                {k: v for k, v in bundle.items() if k != "test_rows"},
                indent=2,
            )
        )
        return 0

    if args.compare:
        receipts = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.compare]
        paired = (
            compare_bridge_receipts_paired(receipts[0], receipts[1], seed=args.seed)
            if len(receipts) >= 2
            else None
        )
        md = render_bridge_markdown(receipts, paired_comparison=paired)
        csv_text = render_bridge_csv(receipts)
        audit = audit_bridge_markdown_against_receipts(
            md, receipts, paired_comparison=paired
        )
        if not audit["passed"]:
            raise RuntimeError(f"Bridge receipt audit failed: {audit}")

        output_dir.mkdir(parents=True, exist_ok=True)
        md_path = output_dir / "eval_trialgpt_bridge.md"
        csv_path = output_dir / "eval_trialgpt_bridge.csv"
        md_path.write_text(md, encoding="utf-8")
        csv_path.write_text(csv_text, encoding="utf-8")
        if paired is not None:
            (output_dir / "eval_trialgpt_paired.json").write_text(
                json.dumps(paired, indent=2), encoding="utf-8"
            )
        print(md)
        print(f"Audit: {audit['verdict']} | Wrote {md_path} and {csv_path}")
        return 0

    run_live_bridge(
        base_url=args.base_url,
        model=args.model,
        label=args.label,
        cache_path=Path(args.cache_path),
        output_dir=output_dir,
        test_fraction=args.test_fraction,
        seed=args.seed,
        max_items=args.max_items,
        max_tokens=args.max_tokens,
        use_json_schema=not args.no_json_schema,
        enable_thinking=True if args.enable_thinking else False,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
