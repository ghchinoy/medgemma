#!/usr/bin/env python3
"""Prompt-configurable MPQ-1 TrialGPT evaluation & paired comparison runner (medgemma-ran.2).

Extends `benchmarks/eval_public_bridge.py` with:
  1. A strict 3-way MPQ-1 patient-grouped split (`train` / `val` / `test`) with ZERO
     patient overlap across all three splits:
       - `test`: exact locked N_test=72 split from `prepare_patient_grouped_trialgpt_test()`
         (never shown to the optimizer during search).
       - `val`: disjoint patient-grouped subset carved exclusively from `train` patients
         (used during closed-loop Rung 1-3 iterations).
  2. Custom `--system-prompt-file` and `--boundary-rules-file` overrides for Rung 1-3
     prompt & boundary optimization without modifying gold evaluation logic.
  3. Compact sanitized `error_slice_summary` (confusion pairs + sample misclassifications)
     for orchestrator/worker diagnosis, plus 2,000-draw paired bootstrap comparison against
     any baseline receipt.

Zero real PHI; raw TrialGPT data stays cached under gitignored `.run/public_bridge/`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.eval_public_bridge import (  # noqa: E402
    DATASET_LICENSE,
    DATASET_REPO,
    DEFAULT_CACHE_PATH,
    HAI_DEF_NOTICE,
    SYSTEM_PROMPT,
    TRIALGPT_LABELS,
    build_trialgpt_response_format,
    build_trialgpt_user_prompt,
    compute_bridge_metrics,
    compute_sentence_overlap_f1,
    ensure_loopback_no_proxy,
    extract_valid_sentence_indices,
    fetch_trialgpt_rows,
    parse_expert_sentences,
    parse_trialgpt_response,
    prepare_patient_grouped_trialgpt_test,
)
from benchmarks.eval_stats import (  # noqa: E402
    DEFAULT_BOOTSTRAP_DRAWS,
    DEFAULT_BOOTSTRAP_SEED,
    paired_bootstrap_ci,
    prepare_grouped_splits,
)
from scripts.audit_receipts import audit_dataset_hygiene  # noqa: E402
from workflows.client import MedGemmaClient  # noqa: E402


def prepare_three_way_trialgpt_splits(
    rows: list[dict[str, Any]],
    *,
    test_fraction: float = 0.10,
    val_patient_fraction: float = 0.12,
    max_val_rows: int = 48,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Build strict 3-way MPQ-1 patient-grouped train/val/test splits with 0 overlap.

    Preserves the exact locked `test` split from `prepare_patient_grouped_trialgpt_test()`
    so Spike 2 and Spike 4 results compare directly against committed `medgemma-ale.4`
    receipts, while carving a completely patient-disjoint `val` split from remaining train
    patients for closed-loop Rung 1-3 optimization.
    """
    locked = prepare_patient_grouped_trialgpt_test(
        rows, test_fraction=test_fraction, seed=seed
    )
    test_patients = set(locked["test_patients"])

    remaining: list[dict[str, Any]] = []
    for r in rows:
        if str(r["patient_id"]) in test_patients:
            continue
        item = dict(r)
        item["composite_key"] = (
            f"{r['patient_id']} || {r['trial_id']} || "
            f"{r['criterion_type']} || {r['criterion_text']}"
        )
        remaining.append(item)

    inner = prepare_grouped_splits(
        remaining,
        group_key="patient_id",
        label_key="expert_eligibility",
        test_fraction=val_patient_fraction,
        val_fraction=0.0,
        seed=seed + 1,
        deduplicate_text_key="composite_key",
        valid_labels=set(TRIALGPT_LABELS),
    )

    train_rows = sorted(inner["train"], key=lambda r: int(r["annotation_id"]))
    val_all = sorted(inner["test"], key=lambda r: int(r["annotation_id"]))
    # Stratified deterministic cap on val rows (preserving all 6 classes) for fast M5 iterations.
    if max_val_rows > 0 and len(val_all) > max_val_rows:
        by_lbl: dict[str, list[dict[str, Any]]] = {}
        for r in val_all:
            by_lbl.setdefault(str(r["expert_eligibility"]), []).append(r)
        selected: list[dict[str, Any]] = []
        # Round-robin across all labels to ensure minority classes (`not applicable`) are included
        idx = 0
        ordered_labels = [lbl for lbl in TRIALGPT_LABELS if lbl in by_lbl]
        while len(selected) < max_val_rows:
            added_any = False
            for lbl in ordered_labels:
                bucket = by_lbl[lbl]
                if idx < len(bucket) and len(selected) < max_val_rows:
                    selected.append(bucket[idx])
                    added_any = True
            if not added_any:
                break
            idx += 1
        val_rows = sorted(selected, key=lambda r: int(r["annotation_id"]))
    else:
        val_rows = val_all

    test_rows = locked["test_rows"]
    # Add composite_key to test_rows for 3-way hygiene audit
    test_for_audit = [
        {
            **r,
            "composite_key": (
                f"{r['patient_id']} || {r['trial_id']} || "
                f"{r['criterion_type']} || {r['criterion_text']}"
            ),
        }
        for r in test_rows
    ]

    hygiene_3way = audit_dataset_hygiene(
        {"train": train_rows, "val": val_rows, "test": test_for_audit},
        group_key="patient_id",
        text_key="composite_key",
        label_key="expert_eligibility",
        valid_labels=set(TRIALGPT_LABELS),
    )
    if not hygiene_3way["passed"]:
        raise AssertionError(f"3-way MPQ-1 TrialGPT hygiene failed: {hygiene_3way}")

    val_ids = [str(r["annotation_id"]) for r in val_rows]
    val_patients = sorted({str(r["patient_id"]) for r in val_rows})
    return {
        "train_rows": train_rows,
        "val_rows": val_rows,
        "test_rows": test_rows,
        "n_train": len(train_rows),
        "n_val": len(val_rows),
        "n_test": len(test_rows),
        "val_patients": val_patients,
        "test_patients": locked["test_patients"],
        "val_class_counts": dict(
            sorted(Counter(str(r["expert_eligibility"]) for r in val_rows).items())
        ),
        "test_class_counts": locked["class_counts"],
        "val_manifest_sha256": hashlib.sha256("\n".join(val_ids).encode("utf-8")).hexdigest(),
        "test_manifest_sha256": locked["manifest_sha256"],
        "mpq1_3way_hygiene": hygiene_3way,
    }


def build_error_slice_summary(
    records: list[dict[str, Any]],
    *,
    max_examples: int = 6,
) -> dict[str, Any]:
    """Summarize misclassifications without leaking patient IDs into orchestrator prompts."""
    confusions: Counter[str] = Counter()
    misses: list[dict[str, Any]] = []
    for rec in records:
        gold = str(rec["expert_eligibility"])
        pred = str(rec["predicted_eligibility"])
        if pred != gold:
            confusions[f"{gold} -> {pred}"] += 1
            if len(misses) < max_examples:
                misses.append(
                    {
                        "criterion_type": rec["criterion_type"],
                        "criterion_text": str(rec.get("criterion_text", ""))[:180],
                        "gold_label": gold,
                        "predicted_label": pred,
                        "reasoning_brief": str(rec.get("reasoning_brief", ""))[:180],
                    }
                )
    return {
        "total_errors": sum(confusions.values()),
        "top_confusion_pairs": [
            {"pair": pair, "count": cnt} for pair, cnt in confusions.most_common(8)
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

    records: list[dict[str, Any]] = []
    t_all = time.monotonic()
    for row in rows:
        ctype = str(row["criterion_type"])
        user_prompt = build_trialgpt_user_prompt(row)
        resp = client.chat(
            [
                {"role": "system", "content": effective_system},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.0,
            max_tokens=max_tokens,
            response_format=build_trialgpt_response_format(ctype),
            extra_body=extra_body,
        )
        pred_lbl, pred_sents, brief, parse_err = parse_trialgpt_response(resp.content)
        valid_indices = extract_valid_sentence_indices(str(row["note"]))
        in_bounds = all(s in valid_indices for s in pred_sents)
        gold_sents = parse_expert_sentences(row.get("expert_sentences", []))
        sent_f1 = compute_sentence_overlap_f1(pred_sents, gold_sents)
        records.append(
            {
                "annotation_id": str(row["annotation_id"]),
                "patient_id": str(row["patient_id"]),
                "trial_id": str(row["trial_id"]),
                "criterion_type": ctype,
                "criterion_text": str(row["criterion_text"]),
                "expert_eligibility": str(row["expert_eligibility"]),
                "predicted_eligibility": pred_lbl,
                "correct": pred_lbl == str(row["expert_eligibility"]),
                "expert_sentences": gold_sents,
                "predicted_sentences": pred_sents,
                "sentences_in_bounds": in_bounds,
                "sentence_overlap_f1": sent_f1,
                "reasoning_brief": brief,
                "parse_error": parse_err,
                "latency_s": round(resp.latency_s, 3),
                "completion_tokens": resp.completion_tokens,
            }
        )

    metrics = compute_bridge_metrics(records)
    return {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "dataset": DATASET_REPO,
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
    """Run 2,000-draw paired bootstrap comparison on aligned annotation_ids."""
    base = json.loads(baseline_path.read_text(encoding="utf-8"))
    cand = json.loads(candidate_path.read_text(encoding="utf-8"))

    b_map = {str(r["annotation_id"]): r for r in base["records"]}
    c_map = {str(r["annotation_id"]): r for r in cand["records"]}
    shared = sorted(set(b_map.keys()) & set(c_map.keys()), key=lambda x: int(x))
    if not shared:
        raise ValueError("No overlapping annotation_ids between baseline and candidate receipts")

    b_rows = [b_map[k] for k in shared]
    c_rows = [c_map[k] for k in shared]

    def acc_fn(rs: list[dict[str, Any]]) -> float:
        hits = sum(1 for r in rs if r["predicted_eligibility"] == r["expert_eligibility"])
        return (hits / len(rs)) * 100.0

    def mf1_fn(rs: list[dict[str, Any]]) -> float:
        from benchmarks.eval_stats import compute_classification_metrics

        return compute_classification_metrics(
            [r["expert_eligibility"] for r in rs],
            [r["predicted_eligibility"] for r in rs],
            labels=TRIALGPT_LABELS,
        )["macro_f1"]

    paired_acc = paired_bootstrap_ci(b_rows, c_rows, acc_fn, n_draws=draws, seed=seed)
    paired_mf1 = paired_bootstrap_ci(b_rows, c_rows, mf1_fn, n_draws=draws, seed=seed)

    b_metrics = base.get("metrics") or base.get("summary") or {}
    c_metrics = cand.get("metrics") or cand.get("summary") or {}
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
        description="MPQ-1 TrialGPT Rung 1-3 eval & paired comparison runner (medgemma-ran.2)."
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_eval = sub.add_parser("eval", help="Evaluate one prompt candidate on val or test split.")
    p_eval.add_argument("--split", choices=["val", "test"], default="val")
    p_eval.add_argument("--max-val-rows", type=int, default=48)
    p_eval.add_argument("--cache-path", default=str(DEFAULT_CACHE_PATH))
    p_eval.add_argument("--base-url", default="http://127.0.0.1:8092/v1")
    p_eval.add_argument("--model", required=True)
    p_eval.add_argument("--label", required=True)
    p_eval.add_argument("--system-prompt-file", default="")
    p_eval.add_argument("--boundary-rules-file", default="")
    p_eval.add_argument("--max-tokens", type=int, default=1024)
    p_eval.add_argument("--out-json", required=True)
    p_eval.add_argument(
        "--reuse-if-exists",
        action="store_true",
        help="If out-json already exists, emit its summary without re-running inference.",
    )

    p_pair = sub.add_parser("pair", help="Run 2,000-draw paired bootstrap comparison.")
    p_pair.add_argument("--baseline", required=True)
    p_pair.add_argument("--candidate", required=True)
    p_pair.add_argument("--out-json", default="")

    args = parser.parse_args()
    if args.cmd == "eval":
        out_p = Path(args.out_json)
        if args.reuse_if_exists and out_p.exists():
            receipt = json.loads(out_p.read_text(encoding="utf-8"))
            n_eval = len(receipt.get("records", []))
        else:
            rows = fetch_trialgpt_rows(Path(args.cache_path))
            splits = prepare_three_way_trialgpt_splits(rows, max_val_rows=args.max_val_rows)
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
                "val_manifest_sha256": splits["val_manifest_sha256"],
                "test_manifest_sha256": splits["test_manifest_sha256"],
                "mpq1_3way_passed": splits["mpq1_3way_hygiene"]["passed"],
            }
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        m = receipt["metrics"]
        per_class = m.get("classification", {}).get("per_class", {})
        summary = {
            "out_json": str(out_p),
            "split": args.split,
            "n_eval": n_eval,
            "exact_accuracy_pct": m["accuracy_pct"],
            "macro_f1": m["macro_f1"],
            "unparseable_pct": m["unparseable_rate_pct"],
            "false_eligible_pct": m["false_eligible_pct"],
            "guesses_on_incomplete_pct": m["guess_on_incomplete_pct"],
            "sentence_grounding_pct": m["sentence_grounding_pct"],
            "not_applicable_f1": per_class.get("not applicable", {}).get("f1", 0.0),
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
