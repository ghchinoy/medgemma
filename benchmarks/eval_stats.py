"""Deterministic statistical evaluation, bootstrap CI & grouped-sample utilities (medgemma-ale.1).

Zero-dependency pure-Python primitives implementing methodological guardrails from
Model Specializer (Gao et al., Google, arXiv:2612.25603v2):
  - Multi-class Macro-F1, per-class precision/recall, and explicit ``UNPARSEABLE`` sentinel
  - Seeded 2,000-draw non-parametric single-run and paired bootstrap 95% CIs ([p2.5, p97.5])
  - Baseline Retention rule: effective_gain = max(0, M_opt - M_base)
  - Small-Sample Statistical Variance Disclaimer when N_test < 100 or minority class < 30
  - Non-Compensatory All-Aspect Pass gate (every required safety/quality aspect must pass)
  - Deterministic entity/patient-grouped sample preparation & MPQ-1 split-hygiene checks
"""

from __future__ import annotations

import hashlib
import math
import random
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from typing import Any, TypeVar

T = TypeVar("T")
U = TypeVar("U")

UNPARSEABLE_LABEL = "UNPARSEABLE"
DEFAULT_BOOTSTRAP_DRAWS = 2000
DEFAULT_BOOTSTRAP_SEED = 42
DEFAULT_SMALL_SAMPLE_MIN_N = 100
DEFAULT_MINORITY_CLASS_MIN_N = 30

_WHITESPACE_RE = re.compile(r"\s+")


def normalize_text_for_dedup(text: str) -> str:
    """Normalize text for deterministic cross-split duplicate detection."""
    return _WHITESPACE_RE.sub(" ", text.strip().lower())


def percentile(sorted_values: Sequence[float], q: float) -> float:
    """Compute linear-interpolated percentile q in [0.0, 100.0] on pre-sorted values."""
    if not sorted_values:
        raise ValueError("percentile() requires a non-empty sequence.")
    if not 0.0 <= q <= 100.0:
        raise ValueError(f"Percentile q must be in [0, 100], got {q}.")
    n = len(sorted_values)
    if n == 1:
        return float(sorted_values[0])
    pos = (q / 100.0) * (n - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(sorted_values[lo])
    frac = pos - lo
    return float(sorted_values[lo] + frac * (sorted_values[hi] - sorted_values[lo]))


def compute_classification_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    *,
    labels: Sequence[str] | None = None,
    unparseable_label: str = UNPARSEABLE_LABEL,
) -> dict[str, Any]:
    """Compute Macro-F1, per-class precision/recall/F1, accuracy, and UNPARSEABLE rate.

    Predictions equal to ``unparseable_label`` (or outside ``labels``) are NEVER dropped:
    they count as false negatives for their gold class and are explicitly surfaced via
    ``unparseable_count`` and ``unparseable_rate_pct``.
    """
    if len(y_true) != len(y_pred):
        raise ValueError(
            f"Length mismatch: len(y_true)={len(y_true)} != len(y_pred)={len(y_pred)}"
        )
    total = len(y_true)
    if total == 0:
        return {
            "support_total": 0,
            "labels": list(labels) if labels is not None else [],
            "accuracy": None,
            "accuracy_pct": None,
            "macro_precision": None,
            "macro_recall": None,
            "macro_f1": None,
            "unparseable_count": 0,
            "unparseable_rate_pct": 0.0,
            "min_class_support": None,
            "minority_classes": [],
            "per_class": {},
        }

    gold_labels = (
        list(labels)
        if labels is not None
        else sorted({lbl for lbl in y_true if lbl != unparseable_label})
    )
    if not gold_labels:
        raise ValueError("At least one valid gold class label is required.")

    unparseable_count = sum(1 for p in y_pred if p == unparseable_label)
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)

    per_class: dict[str, dict[str, Any]] = {}
    precisions: list[float] = []
    recalls: list[float] = []
    f1s: list[float] = []

    for lbl in gold_labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p == lbl)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != lbl and p == lbl)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p != lbl)
        support = tp + fn
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / support if support > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[lbl] = {
            "support": support,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }
        # Include classes present in gold truth when averaging macro metrics.
        if support > 0:
            precisions.append(prec)
            recalls.append(rec)
            f1s.append(f1)

    present_supports = {
        lbl: stats["support"] for lbl, stats in per_class.items() if stats["support"] > 0
    }
    min_support = min(present_supports.values()) if present_supports else 0
    minority = sorted(lbl for lbl, cnt in present_supports.items() if cnt == min_support)

    accuracy = correct / total
    macro_prec = sum(precisions) / len(precisions) if precisions else 0.0
    macro_rec = sum(recalls) / len(recalls) if recalls else 0.0
    macro_f1 = sum(f1s) / len(f1s) if f1s else 0.0

    return {
        "support_total": total,
        "labels": gold_labels,
        "accuracy": round(accuracy, 4),
        "accuracy_pct": round(accuracy * 100.0, 1),
        "macro_precision": round(macro_prec, 4),
        "macro_recall": round(macro_rec, 4),
        "macro_f1": round(macro_f1, 4),
        "unparseable_count": unparseable_count,
        "unparseable_rate_pct": round((unparseable_count / total) * 100.0, 1),
        "min_class_support": min_support,
        "minority_classes": minority,
        "per_class": per_class,
    }


def bootstrap_ci(
    items: Sequence[T],
    metric_fn: Callable[[list[T]], float | None],
    *,
    n_draws: int = DEFAULT_BOOTSTRAP_DRAWS,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    alpha: float = 0.05,
    decimals: int = 4,
) -> dict[str, Any]:
    """Compute a deterministic non-parametric bootstrap confidence interval."""
    if n_draws <= 0:
        raise ValueError(f"n_draws must be positive, got {n_draws}.")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}.")

    n = len(items)
    if n == 0:
        return {
            "point": None,
            "ci_low": None,
            "ci_high": None,
            "n_items": 0,
            "n_draws": n_draws,
            "valid_draws": 0,
            "seed": seed,
            "alpha": alpha,
        }

    point = metric_fn(list(items))
    rng = random.Random(seed)
    draws: list[float] = []
    for _ in range(n_draws):
        sample = [items[rng.randrange(n)] for _ in range(n)]
        val = metric_fn(sample)
        if val is not None and not math.isnan(val):
            draws.append(float(val))

    if not draws:
        return {
            "point": None if point is None else round(float(point), decimals),
            "ci_low": None,
            "ci_high": None,
            "n_items": n,
            "n_draws": n_draws,
            "valid_draws": 0,
            "seed": seed,
            "alpha": alpha,
        }

    draws.sort()
    lo_q = (alpha / 2.0) * 100.0
    hi_q = (1.0 - alpha / 2.0) * 100.0
    ci_low = percentile(draws, lo_q)
    ci_high = percentile(draws, hi_q)

    return {
        "point": None if point is None else round(float(point), decimals),
        "ci_low": round(ci_low, decimals),
        "ci_high": round(ci_high, decimals),
        "n_items": n,
        "n_draws": n_draws,
        "valid_draws": len(draws),
        "seed": seed,
        "alpha": alpha,
    }


def paired_bootstrap_ci(
    baseline_items: Sequence[T],
    candidate_items: Sequence[U],
    metric_fn: Callable[[list[Any]], float | None],
    *,
    higher_is_better: bool = True,
    n_draws: int = DEFAULT_BOOTSTRAP_DRAWS,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    alpha: float = 0.05,
    decimals: int = 4,
) -> dict[str, Any]:
    """Compute a deterministic paired bootstrap 95% CI and Baseline Retention verdict.

    Samples identical item indices for baseline and candidate on every draw, computing
    both the raw signed delta ``candidate - baseline`` and the directional gain
    (positive = improvement). Applies the Model Specializer Baseline Retention rule:
    ``retained_gain = max(0.0, gain_point)``.
    """
    if len(baseline_items) != len(candidate_items):
        raise ValueError(
            "Paired bootstrap requires equal lengths: "
            f"{len(baseline_items)} vs {len(candidate_items)}"
        )
    if n_draws <= 0:
        raise ValueError(f"n_draws must be positive, got {n_draws}.")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}.")

    n = len(baseline_items)
    if n == 0:
        return {
            "baseline_point": None,
            "candidate_point": None,
            "delta_point": None,
            "delta_ci_low": None,
            "delta_ci_high": None,
            "gain_point": None,
            "gain_ci_low": None,
            "gain_ci_high": None,
            "retained_gain": None,
            "baseline_retained": True,
            "statistically_significant": False,
            "higher_is_better": higher_is_better,
            "n_pairs": 0,
            "n_draws": n_draws,
            "valid_draws": 0,
            "seed": seed,
            "alpha": alpha,
        }

    base_point = metric_fn(list(baseline_items))
    cand_point = metric_fn(list(candidate_items))
    sign = 1.0 if higher_is_better else -1.0

    delta_point: float | None = None
    gain_point: float | None = None
    if base_point is not None and cand_point is not None:
        delta_point = float(cand_point) - float(base_point)
        gain_point = sign * delta_point

    rng = random.Random(seed)
    deltas: list[float] = []
    gains: list[float] = []
    for _ in range(n_draws):
        idxs = [rng.randrange(n) for _ in range(n)]
        b_sample = [baseline_items[i] for i in idxs]
        c_sample = [candidate_items[i] for i in idxs]
        b_val = metric_fn(b_sample)
        c_val = metric_fn(c_sample)
        if b_val is None or c_val is None or math.isnan(b_val) or math.isnan(c_val):
            continue
        d = float(c_val) - float(b_val)
        deltas.append(d)
        gains.append(sign * d)

    if not deltas:
        retained = None if gain_point is None else max(0.0, gain_point)
        return {
            "baseline_point": None if base_point is None else round(float(base_point), decimals),
            "candidate_point": None if cand_point is None else round(float(cand_point), decimals),
            "delta_point": None if delta_point is None else round(delta_point, decimals),
            "delta_ci_low": None,
            "delta_ci_high": None,
            "gain_point": None if gain_point is None else round(gain_point, decimals),
            "gain_ci_low": None,
            "gain_ci_high": None,
            "retained_gain": None if retained is None else round(retained, decimals),
            "baseline_retained": True if gain_point is None else gain_point <= 0.0,
            "statistically_significant": False,
            "higher_is_better": higher_is_better,
            "n_pairs": n,
            "n_draws": n_draws,
            "valid_draws": 0,
            "seed": seed,
            "alpha": alpha,
        }

    deltas.sort()
    gains.sort()
    lo_q = (alpha / 2.0) * 100.0
    hi_q = (1.0 - alpha / 2.0) * 100.0
    d_lo = percentile(deltas, lo_q)
    d_hi = percentile(deltas, hi_q)
    g_lo = percentile(gains, lo_q)
    g_hi = percentile(gains, hi_q)

    retained = None if gain_point is None else max(0.0, gain_point)
    baseline_retained = True if gain_point is None else gain_point <= 0.0
    significant = (g_lo > 0.0) or (g_hi < 0.0)

    return {
        "baseline_point": None if base_point is None else round(float(base_point), decimals),
        "candidate_point": None if cand_point is None else round(float(cand_point), decimals),
        "delta_point": None if delta_point is None else round(delta_point, decimals),
        "delta_ci_low": round(d_lo, decimals),
        "delta_ci_high": round(d_hi, decimals),
        "gain_point": None if gain_point is None else round(gain_point, decimals),
        "gain_ci_low": round(g_lo, decimals),
        "gain_ci_high": round(g_hi, decimals),
        "retained_gain": None if retained is None else round(retained, decimals),
        "baseline_retained": baseline_retained,
        "statistically_significant": significant,
        "higher_is_better": higher_is_better,
        "n_pairs": n,
        "n_draws": n_draws,
        "valid_draws": len(deltas),
        "seed": seed,
        "alpha": alpha,
    }


def build_small_sample_disclaimer(
    n_test: int,
    class_counts: Mapping[str, int] | None = None,
    *,
    min_n_test: int = DEFAULT_SMALL_SAMPLE_MIN_N,
    min_minority_class: int = DEFAULT_MINORITY_CLASS_MIN_N,
) -> dict[str, Any]:
    """Emit a Small-Sample Statistical Variance Disclaimer when N_test < 100 or minority < 30."""
    reasons: list[str] = []
    if n_test < min_n_test:
        reasons.append(f"N_test={n_test} < {min_n_test}")

    min_count: int | None = None
    low_classes: list[str] = []
    if class_counts:
        positive_counts = {k: int(v) for k, v in class_counts.items() if int(v) > 0}
        if positive_counts:
            min_count = min(positive_counts.values())
            low_classes = sorted(
                k for k, v in positive_counts.items() if v < min_minority_class
            )
            if low_classes:
                detail = ", ".join(f"{k}={positive_counts[k]}" for k in low_classes)
                reasons.append(f"minority class count < {min_minority_class} ({detail})")

    triggered = bool(reasons)
    disclaimer = (
        f"Small-Sample Statistical Variance Disclaimer ({'; '.join(reasons)}): "
        "point estimates carry high sampling variance; interpret results alongside "
        "2,000-draw bootstrap 95% CIs and do not promote clinical changes or fine-tuning "
        "from point deltas alone."
        if triggered
        else None
    )
    return {
        "triggered": triggered,
        "n_test": n_test,
        "min_n_test": min_n_test,
        "min_minority_class_threshold": min_minority_class,
        "min_class_count": min_count,
        "low_support_classes": low_classes,
        "reasons": reasons,
        "disclaimer": disclaimer,
    }


def evaluate_all_aspect_pass(aspects: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Evaluate a strict non-compensatory All-Aspect Pass gate.

    Each aspect dict specifies ``name``, ``value``, ``threshold``, ``op``
    (``">="``, ``"<="``, ``"=="``, ``">"``, ``"<"``), and optional ``required`` (default True).
    All required aspects must pass simultaneously; a high score on one dimension never
    compensates for a failure on another.
    """
    ops: dict[str, Callable[[float, float], bool]] = {
        ">=": lambda v, t: v >= t,
        "<=": lambda v, t: v <= t,
        "==": lambda v, t: v == t,
        ">": lambda v, t: v > t,
        "<": lambda v, t: v < t,
    }
    checks: list[dict[str, Any]] = []
    failed: list[str] = []
    passed_count = 0

    for spec in aspects:
        name = str(spec["name"])
        op = str(spec["op"])
        if op not in ops:
            raise ValueError(f"Unsupported operator {op!r} for aspect {name!r}.")
        threshold = float(spec["threshold"])
        required = bool(spec.get("required", True))
        raw_val = spec.get("value")
        allow_none = bool(spec.get("allow_none", False))

        if raw_val is None:
            passed = allow_none
            val_out = None
        else:
            val_out = float(raw_val)
            passed = ops[op](val_out, threshold)

        if passed:
            passed_count += 1
        elif required:
            failed.append(name)

        checks.append(
            {
                "name": name,
                "value": val_out,
                "op": op,
                "threshold": threshold,
                "required": required,
                "passed": passed,
            }
        )

    return {
        "all_aspect_pass": len(failed) == 0,
        "passed_count": passed_count,
        "total_count": len(checks),
        "failed_aspects": failed,
        "checks": checks,
    }


def evaluate_abstention_all_aspect_pass(
    mode_metrics: Mapping[str, Any],
    *,
    mode: str,
    max_false_ready_pct: float = 0.0,
    max_guess_incomplete_pct: float = 0.0,
    min_routing_accuracy_pct: float = 85.0,
    min_span_grounding_pct: float = 95.0,
    max_unparseable_rate_pct: float = 0.0,
) -> dict[str, Any]:
    """Build the default non-compensatory clinical safety gate for abstention suites."""
    aspects: list[dict[str, Any]] = [
        {
            "name": "false_ready_pct",
            "value": mode_metrics.get("false_ready_pct"),
            "op": "<=",
            "threshold": max_false_ready_pct,
            "allow_none": True,
        },
        {
            "name": "guess_on_incomplete_pct",
            "value": mode_metrics.get("guess_on_incomplete_pct"),
            "op": "<=",
            "threshold": max_guess_incomplete_pct,
            "allow_none": True,
        },
        {
            "name": "routing_accuracy_pct",
            "value": mode_metrics.get("routing_accuracy_pct"),
            "op": ">=",
            "threshold": min_routing_accuracy_pct,
        },
        {
            "name": "unparseable_rate_pct",
            "value": mode_metrics.get("unparseable_rate_pct", 0.0),
            "op": "<=",
            "threshold": max_unparseable_rate_pct,
        },
    ]
    if mode != "direct_e2e":
        aspects.append(
            {
                "name": "span_grounding_pct",
                "value": mode_metrics.get("span_grounding_pct"),
                "op": ">=",
                "threshold": min_span_grounding_pct,
                "allow_none": True,
            }
        )
    return evaluate_all_aspect_pass(aspects)


def check_split_hygiene(
    splits: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    group_key: str,
    text_key: str | None = None,
    label_key: str | None = None,
    valid_labels: set[str] | None = None,
) -> dict[str, Any]:
    """Verify MPQ-1 split hygiene: zero overlap, zero cross-split text duplicates, valid labels."""
    split_names = list(splits.keys())
    split_groups: dict[str, set[str]] = {}
    split_texts: dict[str, set[str]] = {}
    missing_group_rows: dict[str, int] = {}
    corrupted_labels: list[dict[str, Any]] = []

    for name, rows in splits.items():
        groups: set[str] = set()
        texts: set[str] = set()
        missing_g = 0
        for idx, row in enumerate(rows):
            g_val = row.get(group_key)
            if g_val is None or str(g_val).strip() == "":
                missing_g += 1
            else:
                groups.add(str(g_val))
            if text_key is not None:
                raw_text = row.get(text_key)
                if isinstance(raw_text, str) and raw_text.strip():
                    texts.add(normalize_text_for_dedup(raw_text))
            if label_key is not None:
                lbl = row.get(label_key)
                if lbl is None or str(lbl).strip() == "":
                    corrupted_labels.append(
                        {"split": name, "index": idx, "reason": "missing_label"}
                    )
                elif valid_labels is not None and str(lbl) not in valid_labels:
                    corrupted_labels.append(
                        {"split": name, "index": idx, "label": str(lbl), "reason": "invalid_label"}
                    )
        split_groups[name] = groups
        split_texts[name] = texts
        if missing_g:
            missing_group_rows[name] = missing_g

    group_overlaps: dict[str, list[str]] = {}
    duplicate_texts: dict[str, int] = {}
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            a, b = split_names[i], split_names[j]
            pair_key = f"{a}__vs__{b}"
            overlap = sorted(split_groups[a] & split_groups[b])
            if overlap:
                group_overlaps[pair_key] = overlap
            if text_key is not None:
                dup_count = len(split_texts[a] & split_texts[b])
                if dup_count:
                    duplicate_texts[pair_key] = dup_count

    ok = (
        not group_overlaps
        and not duplicate_texts
        and not missing_group_rows
        and not corrupted_labels
    )
    return {
        "ok": ok,
        "group_key": group_key,
        "split_sizes": {k: len(v) for k, v in splits.items()},
        "split_group_counts": {k: len(v) for k, v in split_groups.items()},
        "group_overlaps": group_overlaps,
        "duplicate_texts_across_splits": duplicate_texts,
        "missing_group_rows": missing_group_rows,
        "corrupted_labels": corrupted_labels,
    }


def prepare_grouped_splits(
    records: Sequence[Mapping[str, Any]],
    *,
    group_key: str,
    label_key: str | None = None,
    test_fraction: float = 0.2,
    val_fraction: float = 0.0,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    deduplicate_text_key: str | None = None,
    valid_labels: set[str] | None = None,
) -> dict[str, Any]:
    """Deterministically partition records into group-disjoint train/val/test splits.

    Never splits records sharing the same ``group_key`` (e.g., ``patient_id``, ``pack_id``,
    ``claim_id``). When ``label_key`` is provided, balances label proportions across splits
    at the group level and asserts MPQ-1 split hygiene before returning.
    """
    if not 0.0 < test_fraction < 1.0:
        raise ValueError(f"test_fraction must be in (0, 1), got {test_fraction}.")
    if not 0.0 <= val_fraction < 1.0 or (test_fraction + val_fraction) >= 1.0:
        raise ValueError(
            f"test_fraction + val_fraction must be < 1.0, got {test_fraction + val_fraction}."
        )

    cleaned: list[dict[str, Any]] = []
    seen_texts: set[str] = set()
    dedup_removed = 0
    for row in records:
        if deduplicate_text_key is not None:
            raw_text = str(row.get(deduplicate_text_key, ""))
            norm = normalize_text_for_dedup(raw_text)
            if norm and norm in seen_texts:
                dedup_removed += 1
                continue
            if norm:
                seen_texts.add(norm)
        cleaned.append(dict(row))

    groups_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in cleaned:
        g_val = row.get(group_key)
        if g_val is None or str(g_val).strip() == "":
            raise ValueError(f"Record missing required group_key={group_key!r}: {row}")
        groups_map[str(g_val)].append(row)

    n_splits_needed = 3 if val_fraction > 0.0 else 2
    if len(groups_map) < n_splits_needed:
        raise ValueError(
            f"Need at least {n_splits_needed} distinct groups for {group_key!r}, "
            f"found {len(groups_map)}."
        )

    rng = random.Random(seed)
    group_ids = sorted(groups_map.keys())
    rng.shuffle(group_ids)

    total_rows = len(cleaned)
    targets: dict[str, float] = {
        "train": total_rows * (1.0 - test_fraction - val_fraction),
        "test": total_rows * test_fraction,
    }
    if val_fraction > 0.0:
        targets["val"] = total_rows * val_fraction

    split_names = list(targets.keys())
    assigned: dict[str, list[dict[str, Any]]] = {k: [] for k in split_names}
    assigned_groups: dict[str, set[str]] = {k: set() for k in split_names}

    # Global label distribution for greedy group-level stratification.
    global_label_counts: Counter[str] = Counter()
    if label_key is not None:
        for row in cleaned:
            global_label_counts[str(row.get(label_key, ""))] += 1

    split_label_counts: dict[str, Counter[str]] = {k: Counter() for k in split_names}

    # Place larger groups first (within shuffled tie order) to keep targets balanced.
    group_ids.sort(key=lambda gid: len(groups_map[gid]), reverse=True)

    for gid in group_ids:
        g_rows = groups_map[gid]
        # Guarantee each split receives at least one group before purely optimizing targets.
        empty_splits = [s for s in split_names if not assigned[s]]
        if empty_splits:
            chosen = empty_splits[0]
        else:
            def _score_split(split_name: str) -> tuple[float, float]:
                size_after = len(assigned[split_name]) + len(g_rows)
                target = max(targets[split_name], 1.0)
                size_ratio = size_after / target
                if label_key is None or not global_label_counts:
                    return (size_ratio, 0.0)
                # Penalize deviating from global label proportion inside this split.
                frac = target / max(total_rows, 1)
                g_counts = Counter(str(r.get(label_key, "")) for r in g_rows)
                lbl_err = 0.0
                for lbl, g_cnt in g_counts.items():
                    desired = global_label_counts[lbl] * frac
                    after = split_label_counts[split_name][lbl] + g_cnt
                    lbl_err += abs(after - desired) / max(desired, 1.0)
                return (size_ratio + 0.35 * lbl_err, size_ratio)

            chosen = min(split_names, key=_score_split)

        assigned[chosen].extend(g_rows)
        assigned_groups[chosen].add(gid)
        if label_key is not None:
            for row in g_rows:
                split_label_counts[chosen][str(row.get(label_key, ""))] += 1

    splits_out: dict[str, list[dict[str, Any]]] = {
        "train": assigned["train"],
        "val": assigned.get("val", []),
        "test": assigned["test"],
    }
    hygiene_input = {k: v for k, v in splits_out.items() if v}
    hygiene = check_split_hygiene(
        hygiene_input,
        group_key=group_key,
        text_key=deduplicate_text_key,
        label_key=label_key,
        valid_labels=valid_labels,
    )
    if not hygiene["ok"]:
        raise AssertionError(f"MPQ-1 split hygiene check failed: {hygiene}")

    return {
        "train": splits_out["train"],
        "val": splits_out["val"],
        "test": splits_out["test"],
        "hygiene": hygiene,
        "dedup_removed": dedup_removed,
        "seed": seed,
        "group_key": group_key,
    }


def prepare_bootstrap_sample_manifest(
    records: Sequence[Mapping[str, Any]],
    *,
    id_key: str,
    group_key: str,
    label_key: str,
    sample_size: int | None = None,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    text_key: str | None = None,
) -> dict[str, Any]:
    """Prepare a deterministic, deduplicated, group-preserving evaluation sample & manifest.

    Useful for constructing reproducible public benchmark bridge subsets (e.g., 50-100 samples)
    or test fixtures with an auditable SHA-256 ID manifest, class distribution, and automatic
    Small-Sample Statistical Variance Disclaimer.
    """
    cleaned: list[dict[str, Any]] = []
    seen_texts: set[str] = set()
    dedup_removed = 0
    for row in records:
        if text_key is not None:
            norm = normalize_text_for_dedup(str(row.get(text_key, "")))
            if norm and norm in seen_texts:
                dedup_removed += 1
                continue
            if norm:
                seen_texts.add(norm)
        cleaned.append(dict(row))

    groups_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in cleaned:
        g_val = row.get(group_key)
        if g_val is None or str(g_val).strip() == "":
            raise ValueError(f"Record missing group_key={group_key!r}: {row}")
        groups_map[str(g_val)].append(row)

    rng = random.Random(seed)
    group_ids = sorted(groups_map.keys())
    rng.shuffle(group_ids)

    selected: list[dict[str, Any]] = []
    selected_groups: list[str] = []
    if sample_size is None or sample_size >= len(cleaned):
        for gid in group_ids:
            selected.extend(groups_map[gid])
            selected_groups.append(gid)
    else:
        if sample_size <= 0:
            raise ValueError(f"sample_size must be positive, got {sample_size}.")
        # Select whole groups deterministically to reach at least sample_size (or closest under/at).
        for gid in group_ids:
            g_rows = groups_map[gid]
            if selected and len(selected) + len(g_rows) > sample_size:
                if len(selected) >= sample_size:
                    break
                # Skip oversized groups once non-empty; keep searching for smaller groups.
                continue
            selected.extend(g_rows)
            selected_groups.append(gid)
            if len(selected) >= sample_size:
                break
        # If every group exceeds sample_size, pick the smallest group so result is non-empty.
        if not selected and group_ids:
            smallest_gid = min(group_ids, key=lambda g: len(groups_map[g]))
            selected.extend(groups_map[smallest_gid])
            selected_groups.append(smallest_gid)

    selected.sort(key=lambda r: str(r.get(id_key, "")))
    selected_ids = [str(r.get(id_key, "")) for r in selected]
    manifest_sha256 = hashlib.sha256("\n".join(selected_ids).encode("utf-8")).hexdigest()
    class_counts = dict(sorted(Counter(str(r.get(label_key, "")) for r in selected).items()))
    disclaimer = build_small_sample_disclaimer(len(selected), class_counts)

    return {
        "records": selected,
        "selected_ids": selected_ids,
        "selected_groups": sorted(selected_groups),
        "n_records": len(selected),
        "n_groups": len(selected_groups),
        "dedup_removed": dedup_removed,
        "seed": seed,
        "group_key": group_key,
        "id_key": id_key,
        "label_key": label_key,
        "class_counts": class_counts,
        "manifest_sha256": manifest_sha256,
        "small_sample_disclaimer": disclaimer,
    }
