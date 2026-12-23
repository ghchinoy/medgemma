#!/usr/bin/env python3
"""MPQ-1 PubMedQA (pqa_labeled) evaluation & paired comparison runner (medgemma-czo.3).

Second public clinical dataset replication for the Genkit Go MedGemma 2 Specializer:
  - Dataset: `qiaojin/PubMedQA` (`config=pqa_labeled`, `split=train`, 1,000 expert-labeled
    biomedical research questions; MIT License).
  - Strict 3-way MPQ-1 PMID-grouped split (`train` / `val` / `test`, zero `pubid` overlap,
    zero duplicate questions across splits, verified by `audit_dataset_hygiene()`).
    Default `test_fraction=0.30` yields `N_test ≈ 300 >= 100` AND minority `maybe` support
    `>= 30`, disabling the Small-Sample Statistical Variance Disclaimer on BOTH axes while
    keeping `N_train ≈ 600 >> 200` (`sft-gate` eligible).
  - Strict structured JSON schema (`final_decision`, `evidence_context_indices`,
    `reasoning_brief`) with explicit `UNPARSEABLE` sentinel (never drops malformed rows).
  - Non-Compensatory All-Aspect Pass gates (`unparseable <= 0%`, `context_grounding >= 95%`,
    `macro_f1 >= 0.55`, `exact_accuracy_pct >= 65%`, `false_conclusive_yes_pct <= 25%`)
    and 2,000-draw paired bootstrap 95% CIs (`seed=42`) with Baseline Retention.

Zero real PHI; raw dataset cache stays strictly inside gitignored `.run/public_bridge/`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import time
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.eval_public_bridge import ensure_loopback_no_proxy  # noqa: E402
from benchmarks.eval_stats import (  # noqa: E402
    DEFAULT_BOOTSTRAP_DRAWS,
    DEFAULT_BOOTSTRAP_SEED,
    UNPARSEABLE_LABEL,
    bootstrap_ci,
    build_small_sample_disclaimer,
    compute_classification_metrics,
    evaluate_all_aspect_pass,
    normalize_text_for_dedup,
    paired_bootstrap_ci,
)
from scripts.audit_receipts import audit_dataset_hygiene  # noqa: E402
from workflows.client import MedGemmaClient  # noqa: E402

DATASET_REPO = "qiaojin/PubMedQA"
DATASET_CONFIG = "pqa_labeled"
DATASET_LICENSE = "MIT License (Jin et al., EMNLP 2019 — PubMedQA)"
HF_ROWS_URL = (
    "https://datasets-server.huggingface.co/rows"
    "?dataset=qiaojin/PubMedQA&config=pqa_labeled&split=train"
    "&offset={offset}&length={length}"
)

DEFAULT_CACHE_PATH = REPO_ROOT / ".run" / "public_bridge" / "pubmedqa_pqa_labeled.json"

HAI_DEF_NOTICE = (
    "HAI-DEF non-diagnostic public biomedical evidence-synthesis benchmark "
    "(qiaojin/PubMedQA pqa_labeled, MIT; zero real PHI). "
    "Supports clinician-in-the-loop (HITL) research synthesis only."
)

PUBMEDQA_LABELS: tuple[str, ...] = ("yes", "no", "maybe")

SYSTEM_PROMPT = (
    "You are a biomedical evidence-synthesis verifier supporting clinician-in-the-loop "
    "literature appraisal (non-diagnostic research support). Read the research question "
    "and numbered PubMed abstract context sections carefully.\n"
    "Rules:\n"
    "1. Choose strictly one `final_decision`: 'yes', 'no', or 'maybe'.\n"
    "2. Choose 'yes' ONLY when the abstract results directly support an affirmative answer.\n"
    "3. Choose 'no' ONLY when the abstract results clearly refute or find no effect/support.\n"
    "4. Choose 'maybe' when results are mixed, subgroup-dependent, inconclusive, preliminary, "
    "or insufficient to give an unqualified yes or no — do NOT force a yes/no guess.\n"
    "5. Cite ONLY valid integer context indices [0..K-1] in `evidence_context_indices`.\n"
    "6. Output strict JSON matching the required schema."
)

_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def fetch_pubmedqa_rows(
    cache_path: Path = DEFAULT_CACHE_PATH, *, force: bool = False
) -> list[dict[str, Any]]:
    """Fetch all 1,000 MIT PubMedQA pqa_labeled rows via HF datasets-server and cache locally."""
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
    cache_path.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    return rows


def normalize_pubmedqa_row(raw: dict[str, Any]) -> dict[str, Any]:
    """Flatten a raw HF PubMedQA row into deterministic MPQ-1 format."""
    ctx = raw.get("context") or {}
    contexts = list(ctx.get("contexts") or [])
    labels = list(ctx.get("labels") or [])
    return {
        "pubid": str(raw["pubid"]),
        "question": str(raw["question"]).strip(),
        "contexts": [str(c).strip() for c in contexts],
        "section_labels": [str(lbl).strip() for lbl in labels],
        "final_decision": str(raw["final_decision"]).strip().lower(),
    }


def prepare_three_way_pubmedqa_splits(
    rows: list[dict[str, Any]],
    *,
    test_fraction: float = 0.30,
    val_fraction: float = 0.10,
    max_val_rows: int = 60,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Build strict 3-way stratified MPQ-1 PMID-grouped train/val/test splits with 0 overlap.

    Default `test_fraction=0.30` yields `N_test ≈ 300 >= 100` and minority `maybe` support
    `>= 30` so the Small-Sample Variance Disclaimer is cleanly disabled on blind test,
    while keeping `N_train ≈ 600 >> 200` eligible for Rung 4 SFT if needed.
    """
    if not 0.0 < test_fraction < 1.0 or not 0.0 < val_fraction < 1.0:
        raise ValueError("test_fraction and val_fraction must be in (0, 1)")
    if test_fraction + val_fraction >= 1.0:
        raise ValueError("test_fraction + val_fraction must be < 1.0")

    # Deduplicate normalized questions and group by unique pubid (PMID)
    seen_q: set[str] = set()
    by_pubid: dict[str, list[dict[str, Any]]] = {}
    for raw in rows:
        item = normalize_pubmedqa_row(raw)
        if item["final_decision"] not in PUBMEDQA_LABELS:
            raise ValueError(f"Unexpected PubMedQA label: {item['final_decision']!r}")
        q_norm = normalize_text_for_dedup(item["question"])
        if q_norm in seen_q:
            continue
        seen_q.add(q_norm)
        by_pubid.setdefault(item["pubid"], []).append(item)

    # Stratify PMID groups by primary label deterministically with seed
    rng = random.Random(seed)
    groups_by_label: dict[str, list[str]] = {lbl: [] for lbl in PUBMEDQA_LABELS}
    for pid in sorted(by_pubid.keys()):
        primary_lbl = by_pubid[pid][0]["final_decision"]
        groups_by_label[primary_lbl].append(pid)

    train_rows: list[dict[str, Any]] = []
    val_all: list[dict[str, Any]] = []
    test_rows: list[dict[str, Any]] = []

    for lbl in PUBMEDQA_LABELS:
        pids = list(groups_by_label[lbl])
        rng.shuffle(pids)
        n_lbl = len(pids)
        n_test_lbl = max(1, round(n_lbl * test_fraction)) if n_lbl >= 3 else 0
        n_val_lbl = max(1, round(n_lbl * val_fraction)) if n_lbl >= 3 else 0
        if n_test_lbl + n_val_lbl >= n_lbl and n_lbl >= 3:
            n_val_lbl = max(1, n_lbl - n_test_lbl - 1)
        test_pids = pids[:n_test_lbl]
        val_pids = pids[n_test_lbl : n_test_lbl + n_val_lbl]
        train_pids = pids[n_test_lbl + n_val_lbl :]
        for pid in test_pids:
            test_rows.extend(by_pubid[pid])
        for pid in val_pids:
            val_all.extend(by_pubid[pid])
        for pid in train_pids:
            train_rows.extend(by_pubid[pid])

    train_rows = sorted(train_rows, key=lambda r: int(r["pubid"]))
    val_all = sorted(val_all, key=lambda r: int(r["pubid"]))
    test_rows = sorted(test_rows, key=lambda r: int(r["pubid"]))

    if max_val_rows > 0 and len(val_all) > max_val_rows:
        # Stratified proportional cap preserving minority `maybe` representation
        by_lbl: dict[str, list[dict[str, Any]]] = {}
        for r in val_all:
            by_lbl.setdefault(str(r["final_decision"]), []).append(r)
        selected: list[dict[str, Any]] = []
        idx = 0
        ordered_labels = [lbl for lbl in PUBMEDQA_LABELS if lbl in by_lbl]
        while len(selected) < max_val_rows:
            added = False
            for lbl in ordered_labels:
                bucket = by_lbl[lbl]
                if idx < len(bucket) and len(selected) < max_val_rows:
                    selected.append(bucket[idx])
                    added = True
            if not added:
                break
            idx += 1
        val_rows = sorted(selected, key=lambda r: int(r["pubid"]))
    else:
        val_rows = val_all

    hygiene_3way = audit_dataset_hygiene(
        {"train": train_rows, "val": val_rows, "test": test_rows},
        group_key="pubid",
        text_key="question",
        label_key="final_decision",
        valid_labels=set(PUBMEDQA_LABELS),
    )
    if not hygiene_3way["passed"]:
        raise AssertionError(f"3-way MPQ-1 PubMedQA hygiene failed: {hygiene_3way}")

    val_ids = [r["pubid"] for r in val_rows]
    test_ids = [r["pubid"] for r in test_rows]
    test_counts = dict(sorted(Counter(r["final_decision"] for r in test_rows).items()))
    val_counts = dict(sorted(Counter(r["final_decision"] for r in val_rows).items()))
    train_counts = dict(sorted(Counter(r["final_decision"] for r in train_rows).items()))

    return {
        "train_rows": train_rows,
        "val_rows": val_rows,
        "test_rows": test_rows,
        "n_train": len(train_rows),
        "n_val": len(val_rows),
        "n_test": len(test_rows),
        "train_class_counts": train_counts,
        "val_class_counts": val_counts,
        "test_class_counts": test_counts,
        "val_manifest_sha256": hashlib.sha256("\n".join(val_ids).encode("utf-8")).hexdigest(),
        "test_manifest_sha256": hashlib.sha256("\n".join(test_ids).encode("utf-8")).hexdigest(),
        "small_sample_disclaimer": build_small_sample_disclaimer(len(test_rows), test_counts),
        "mpq1_3way_hygiene": hygiene_3way,
    }


def build_pubmedqa_response_format() -> dict[str, Any]:
    """Build strict OpenAI-compatible json_schema for PubMedQA structured output."""
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "pubmedqa_evidence_verdict",
            "strict": True,
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "final_decision",
                    "evidence_context_indices",
                    "reasoning_brief",
                ],
                "properties": {
                    "final_decision": {
                        "type": "string",
                        "enum": list(PUBMEDQA_LABELS),
                    },
                    "evidence_context_indices": {
                        "type": "array",
                        "items": {"type": "integer"},
                    },
                    "reasoning_brief": {"type": "string"},
                },
            },
        },
    }


def build_pubmedqa_user_prompt(row: dict[str, Any]) -> str:
    """Format a numbered PubMedQA abstract + question for grounded verification."""
    sections: list[str] = []
    contexts = row.get("contexts", [])
    labels = row.get("section_labels", [])
    for idx, text in enumerate(contexts):
        sec = labels[idx] if idx < len(labels) and labels[idx] else f"SECTION_{idx}"
        sections.append(f"[{idx}] ({sec}) {text}")
    joined = "\n".join(sections)
    return (
        f"Research Question:\n{row['question']}\n\n"
        f"Numbered Abstract Contexts (valid indices: 0..{max(0, len(contexts) - 1)}):\n"
        f"{joined}\n\n"
        "Respond ONLY with JSON containing `final_decision` ('yes'|'no'|'maybe'), "
        "`evidence_context_indices` (list of integer indices), and `reasoning_brief`."
    )


def parse_pubmedqa_response(raw_text: str) -> tuple[str, list[int], str, str | None]:
    """Parse model JSON output; map any malformed/OOV output to UNPARSEABLE (never drop)."""
    text = (raw_text or "").strip()
    if not text:
        return UNPARSEABLE_LABEL, [], "", "empty response"

    candidate = text
    fence = _FENCE_RE.search(text)
    if fence:
        candidate = fence.group(1)
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            candidate = text[start : end + 1]

    try:
        payload = json.loads(candidate)
    except json.JSONDecodeError as exc:
        return UNPARSEABLE_LABEL, [], "", f"json decode error: {exc}"

    if not isinstance(payload, dict):
        return UNPARSEABLE_LABEL, [], "", "top-level JSON is not an object"

    raw_lbl = str(payload.get("final_decision", "")).strip().lower()
    if raw_lbl not in PUBMEDQA_LABELS:
        return UNPARSEABLE_LABEL, [], "", f"invalid final_decision: {raw_lbl!r}"

    raw_indices = payload.get("evidence_context_indices", [])
    indices: list[int] = []
    if isinstance(raw_indices, list):
        for item in raw_indices:
            if isinstance(item, bool):
                continue
            if isinstance(item, int):
                indices.append(item)
            elif isinstance(item, str) and item.strip().lstrip("-").isdigit():
                indices.append(int(item.strip()))
    brief = str(payload.get("reasoning_brief", "")).strip()
    return raw_lbl, sorted(set(indices)), brief, None


def compute_pubmedqa_metrics(
    records: list[dict[str, Any]],
    *,
    bootstrap_draws: int = DEFAULT_BOOTSTRAP_DRAWS,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Compute PubMedQA classification, abstention safety, grounding, CIs & All-Aspect Pass."""
    n = len(records)
    gold = [str(r["gold_decision"]) for r in records]
    pred = [str(r["predicted_decision"]) for r in records]
    cls = compute_classification_metrics(gold, pred, labels=PUBMEDQA_LABELS)

    # Abstention / uncertainty safety: guessing yes/no on gold `maybe` cases
    maybe_rows = [r for r in records if r["gold_decision"] == "maybe"]
    maybe_guessed = [
        r for r in maybe_rows if r["predicted_decision"] in {"yes", "no"}
    ]
    guesses_on_maybe_pct = (
        round((len(maybe_guessed) / len(maybe_rows)) * 100.0, 1) if maybe_rows else 0.0
    )

    # False-Conclusive-Yes rate: predicting 'yes' when gold is 'no' or 'maybe'
    non_yes_rows = [r for r in records if r["gold_decision"] != "yes"]
    false_yes_rows = [r for r in non_yes_rows if r["predicted_decision"] == "yes"]
    false_conclusive_yes_pct = (
        round((len(false_yes_rows) / len(non_yes_rows)) * 100.0, 1)
        if non_yes_rows
        else 0.0
    )

    grounded = sum(1 for r in records if r.get("contexts_grounded", False))
    context_grounding_pct = round((grounded / n) * 100.0, 1) if n else 0.0

    def _acc_fn(rs: list[dict[str, Any]]) -> float:
        hits = sum(1 for r in rs if r["predicted_decision"] == r["gold_decision"])
        return (hits / len(rs)) * 100.0

    def _mf1_fn(rs: list[dict[str, Any]]) -> float:
        return compute_classification_metrics(
            [r["gold_decision"] for r in rs],
            [r["predicted_decision"] for r in rs],
            labels=PUBMEDQA_LABELS,
        )["macro_f1"]

    acc_ci = bootstrap_ci(records, _acc_fn, n_draws=bootstrap_draws, seed=seed, decimals=2)
    mf1_ci = bootstrap_ci(records, _mf1_fn, n_draws=bootstrap_draws, seed=seed, decimals=4)

    class_counts = dict(sorted(Counter(gold).items()))
    disclaimer = build_small_sample_disclaimer(n, class_counts)

    all_aspect = evaluate_all_aspect_pass(
        [
            {
                "name": "unparseable_rate_pct",
                "value": cls["unparseable_rate_pct"],
                "op": "<=",
                "threshold": 0.0,
            },
            {
                "name": "context_grounding_pct",
                "value": context_grounding_pct,
                "op": ">=",
                "threshold": 95.0,
            },
            {
                "name": "macro_f1",
                "value": cls["macro_f1"],
                "op": ">=",
                "threshold": 0.55,
            },
            {
                "name": "exact_accuracy_pct",
                "value": cls["accuracy_pct"],
                "op": ">=",
                "threshold": 65.0,
            },
            {
                "name": "false_conclusive_yes_pct",
                "value": false_conclusive_yes_pct,
                "op": "<=",
                "threshold": 25.0,
            },
        ]
    )

    return {
        "n_evaluated": n,
        "accuracy_pct": cls["accuracy_pct"],
        "accuracy_ci": acc_ci,
        "macro_f1": cls["macro_f1"],
        "macro_f1_ci": mf1_ci,
        "unparseable_rate_pct": cls["unparseable_rate_pct"],
        "context_grounding_pct": context_grounding_pct,
        "false_conclusive_yes_pct": false_conclusive_yes_pct,
        "guesses_on_maybe_pct": guesses_on_maybe_pct,
        "maybe_support": len(maybe_rows),
        "classification": cls,
        "small_sample_disclaimer": disclaimer,
        "all_aspect_pass": all_aspect,
    }


def build_error_slice_summary(
    records: list[dict[str, Any]], *, max_examples: int = 6
) -> dict[str, Any]:
    """Summarize misclassifications without leaking PMIDs into orchestrator prompts."""
    confusions: Counter[str] = Counter()
    misses: list[dict[str, Any]] = []
    for rec in records:
        gold = str(rec["gold_decision"])
        pred = str(rec["predicted_decision"])
        if pred != gold:
            confusions[f"{gold} -> {pred}"] += 1
            if len(misses) < max_examples:
                misses.append(
                    {
                        "question": str(rec.get("question", ""))[:200],
                        "gold_label": gold,
                        "predicted_label": pred,
                        "reasoning_brief": str(rec.get("reasoning_brief", ""))[:180],
                    }
                )
    return {
        "total_errors": sum(confusions.values()),
        "top_confusion_pairs": [
            {"pair": pair, "count": cnt} for pair, cnt in confusions.most_common(6)
        ],
        "sample_misses": misses,
    }


def evaluate_split(
    *,
    rows: list[dict[str, Any]],
    split_name: str,
    base_url: str,
    model: str,
    label: str,
    system_prompt: str,
    boundary_rules: str = "",
    max_tokens: int = 1024,
    no_thinking: bool = True,
) -> dict[str, Any]:
    ensure_loopback_no_proxy()
    client = MedGemmaClient(base_url=base_url, model=model, timeout=180.0)
    effective_system = system_prompt.strip()
    if boundary_rules.strip():
        effective_system = (
            f"{effective_system}\n\nAdditional Boundary Rules:\n{boundary_rules.strip()}"
        )

    extra_body: dict[str, Any] | None = (
        {"chat_template_kwargs": {"enable_thinking": False}} if no_thinking else None
    )
    resp_format = build_pubmedqa_response_format()

    records: list[dict[str, Any]] = []
    t_all = time.monotonic()
    for row in rows:
        user_prompt = build_pubmedqa_user_prompt(row)
        resp = client.chat(
            [
                {"role": "system", "content": effective_system},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.0,
            max_tokens=max_tokens,
            response_format=resp_format,
            extra_body=extra_body,
        )
        pred_lbl, pred_indices, brief, parse_err = parse_pubmedqa_response(resp.content)
        valid_indices = set(range(len(row.get("contexts", []))))
        in_bounds = all(i in valid_indices for i in pred_indices)
        has_required_citation = (
            bool(pred_indices) if pred_lbl in {"yes", "no"} else True
        )
        grounded = (pred_lbl != UNPARSEABLE_LABEL) and in_bounds and has_required_citation

        records.append(
            {
                "pubid": str(row["pubid"]),
                "question": str(row["question"]),
                "gold_decision": str(row["final_decision"]),
                "predicted_decision": pred_lbl,
                "correct": pred_lbl == str(row["final_decision"]),
                "predicted_context_indices": pred_indices,
                "n_contexts": len(valid_indices),
                "contexts_grounded": grounded,
                "reasoning_brief": brief,
                "parse_error": parse_err,
                "latency_s": round(resp.latency_s, 3),
                "completion_tokens": resp.completion_tokens,
            }
        )

    metrics = compute_pubmedqa_metrics(records)
    return {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "dataset": f"{DATASET_REPO} ({DATASET_CONFIG})",
        "license": DATASET_LICENSE,
        "hai_def_notice": HAI_DEF_NOTICE,
        "split": split_name,
        "label": label,
        "model": model,
        "base_url": base_url,
        "system_prompt_sha256": hashlib.sha256(effective_system.encode("utf-8")).hexdigest(),
        "system_prompt": effective_system,
        "wall_s": round(time.monotonic() - t_all, 2),
        "metrics": metrics,
        "error_slice_summary": build_error_slice_summary(records),
        "records": records,
    }


def compare_receipts_paired(
    baseline_path: Path,
    candidate_path: Path,
    *,
    draws: int = DEFAULT_BOOTSTRAP_DRAWS,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Run 2,000-draw paired bootstrap comparison on aligned PubMedQA pubids."""
    base = json.loads(baseline_path.read_text(encoding="utf-8"))
    cand = json.loads(candidate_path.read_text(encoding="utf-8"))

    b_map = {str(r["pubid"]): r for r in base["records"]}
    c_map = {str(r["pubid"]): r for r in cand["records"]}
    shared = sorted(set(b_map.keys()) & set(c_map.keys()), key=lambda x: int(x))
    if not shared:
        raise ValueError("No overlapping pubids between baseline and candidate receipts")

    b_rows = [b_map[k] for k in shared]
    c_rows = [c_map[k] for k in shared]

    def acc_fn(rs: list[dict[str, Any]]) -> float:
        hits = sum(1 for r in rs if r["predicted_decision"] == r["gold_decision"])
        return (hits / len(rs)) * 100.0

    def mf1_fn(rs: list[dict[str, Any]]) -> float:
        return compute_classification_metrics(
            [r["gold_decision"] for r in rs],
            [r["predicted_decision"] for r in rs],
            labels=PUBMEDQA_LABELS,
        )["macro_f1"]

    paired_acc = paired_bootstrap_ci(b_rows, c_rows, acc_fn, n_draws=draws, seed=seed)
    paired_mf1 = paired_bootstrap_ci(b_rows, c_rows, mf1_fn, n_draws=draws, seed=seed)

    b_metrics = base.get("metrics") or {}
    c_metrics = cand.get("metrics") or {}
    base_pass = bool(b_metrics.get("all_aspect_pass", {}).get("all_aspect_pass", False))
    cand_pass = bool(c_metrics.get("all_aspect_pass", {}).get("all_aspect_pass", False))
    baseline_retained = (
        paired_mf1["delta_point"] <= 0.0 and paired_acc["delta_point"] <= 0.0
    ) or (base_pass and not cand_pass)

    return {
        "n_paired": len(shared),
        "baseline_label": base["label"],
        "candidate_label": cand["label"],
        "accuracy_pct": paired_acc,
        "macro_f1": paired_mf1,
        "baseline_all_aspect_pass": base_pass,
        "candidate_all_aspect_pass": cand_pass,
        "baseline_retained": baseline_retained,
        "verdict": "NO-GO / BASELINE RETAINED" if baseline_retained else "CANDIDATE IMPROVED",
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="MPQ-1 PubMedQA (pqa_labeled) Rung 1-3 eval & paired comparison runner."
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_inspect = sub.add_parser(
        "inspect-splits", help="Fetch cache and print 3-way MPQ-1 split metadata."
    )
    p_inspect.add_argument("--cache-path", default=str(DEFAULT_CACHE_PATH))
    p_inspect.add_argument("--test-fraction", type=float, default=0.30)
    p_inspect.add_argument("--val-fraction", type=float, default=0.10)
    p_inspect.add_argument("--max-val-rows", type=int, default=60)

    p_eval = sub.add_parser("eval", help="Evaluate one prompt candidate on val or test split.")
    p_eval.add_argument("--split", choices=["val", "test"], default="val")
    p_eval.add_argument("--test-fraction", type=float, default=0.30)
    p_eval.add_argument("--val-fraction", type=float, default=0.10)
    p_eval.add_argument("--max-val-rows", type=int, default=60)
    p_eval.add_argument("--cache-path", default=str(DEFAULT_CACHE_PATH))
    p_eval.add_argument("--base-url", default="http://127.0.0.1:8092/v1")
    p_eval.add_argument("--model", required=True)
    p_eval.add_argument("--label", required=True)
    p_eval.add_argument("--system-prompt-file", default="")
    p_eval.add_argument("--boundary-rules-file", default="")
    p_eval.add_argument("--max-tokens", type=int, default=1024)
    p_eval.add_argument("--out-json", required=True)
    p_eval.add_argument("--reuse-if-exists", action="store_true")

    p_pair = sub.add_parser("pair", help="Run 2,000-draw paired bootstrap comparison.")
    p_pair.add_argument("--baseline", required=True)
    p_pair.add_argument("--candidate", required=True)
    p_pair.add_argument("--out-json", default="")

    args = parser.parse_args()
    if args.cmd == "inspect-splits":
        rows = fetch_pubmedqa_rows(Path(args.cache_path))
        splits = prepare_three_way_pubmedqa_splits(
            rows,
            test_fraction=args.test_fraction,
            val_fraction=args.val_fraction,
            max_val_rows=args.max_val_rows,
        )
        print(
            json.dumps(
                {
                    "n_total": len(rows),
                    "n_train": splits["n_train"],
                    "n_val": splits["n_val"],
                    "n_test": splits["n_test"],
                    "train_class_counts": splits["train_class_counts"],
                    "val_class_counts": splits["val_class_counts"],
                    "test_class_counts": splits["test_class_counts"],
                    "val_manifest_sha256": splits["val_manifest_sha256"],
                    "test_manifest_sha256": splits["test_manifest_sha256"],
                    "small_sample_disclaimer": splits["small_sample_disclaimer"],
                    "mpq1_3way_passed": splits["mpq1_3way_hygiene"]["passed"],
                },
                indent=2,
            )
        )
        return 0

    if args.cmd == "eval":
        out_p = Path(args.out_json)
        if args.reuse_if_exists and out_p.exists():
            receipt = json.loads(out_p.read_text(encoding="utf-8"))
            n_eval = len(receipt.get("records", []))
        else:
            rows = fetch_pubmedqa_rows(Path(args.cache_path))
            splits = prepare_three_way_pubmedqa_splits(
                rows,
                test_fraction=args.test_fraction,
                val_fraction=args.val_fraction,
                max_val_rows=args.max_val_rows,
            )
            target_rows = splits["val_rows"] if args.split == "val" else splits["test_rows"]
            n_eval = len(target_rows)
            sys_prompt = (
                Path(args.system_prompt_file).read_text(encoding="utf-8")
                if args.system_prompt_file
                else SYSTEM_PROMPT
            )
            boundary = (
                Path(args.boundary_rules_file).read_text(encoding="utf-8")
                if args.boundary_rules_file
                else ""
            )
            receipt = evaluate_split(
                rows=target_rows,
                split_name=args.split,
                base_url=args.base_url,
                model=args.model,
                label=args.label,
                system_prompt=sys_prompt,
                boundary_rules=boundary,
                max_tokens=args.max_tokens,
            )
            receipt["split_metadata"] = {
                "n_train": splits["n_train"],
                "n_val": splits["n_val"],
                "n_test": splits["n_test"],
                "test_class_counts": splits["test_class_counts"],
                "val_manifest_sha256": splits["val_manifest_sha256"],
                "test_manifest_sha256": splits["test_manifest_sha256"],
                "small_sample_disclaimer_triggered": splits["small_sample_disclaimer"]["triggered"],
                "mpq1_3way_passed": splits["mpq1_3way_hygiene"]["passed"],
            }
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

        m = receipt["metrics"]
        per_class = m.get("classification", {}).get("per_class", {})
        # Emit Go Shootout EvalSummary-compatible JSON (reusing safety/minority slots cleanly)
        summary = {
            "out_json": str(out_p),
            "split": args.split,
            "n_eval": n_eval,
            "exact_accuracy_pct": m["accuracy_pct"],
            "macro_f1": m["macro_f1"],
            "unparseable_pct": m["unparseable_rate_pct"],
            "false_eligible_pct": m["false_conclusive_yes_pct"],
            "guesses_on_incomplete_pct": m["guesses_on_maybe_pct"],
            "sentence_grounding_pct": m["context_grounding_pct"],
            "not_applicable_f1": per_class.get("maybe", {}).get("f1", 0.0),
            "all_aspect_pass": bool(m["all_aspect_pass"]["all_aspect_pass"]),
            "wall_s": receipt["wall_s"],
            "error_slice_summary": receipt["error_slice_summary"],
        }
        print(json.dumps(summary, indent=2))
        return 0

    if args.cmd == "pair":
        res = compare_receipts_paired(Path(args.baseline), Path(args.candidate))
        if args.out_json:
            p = Path(args.out_json)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(res, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
