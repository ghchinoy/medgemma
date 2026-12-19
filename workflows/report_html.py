"""Zero-dependency offline HTML clinician audit report renderer (medgemma-p4f.1).

Generates a standalone, single-file HTML review report with zero external JS, CSS, or CDN
calls (safe for offline clinic workstations and strict CSP). Displays:
- HAI-DEF non-diagnostic notice and deterministic triage routing badge
- Left panel: Synthetic source clinical chart with inline color-coded highlights for every
  deterministically grounded verbatim evidence span
- Right panel: Declarative policy criteria with word-for-word policy quotes, extracted
  values, temporal recency checks, deterministic conflict/span-gate flags, and an explicit
  HITL clinician verification checklist.
"""

from __future__ import annotations

import html
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from workflows.extract_verify import ChecklistSpec, VerificationResult

_DECISION_STYLES: dict[str, tuple[str, str, str]] = {
    "READY": ("#14532d", "#dcfce7", "#86efac"),
    "MISSING_REQUIRED_FACTS": ("#78350f", "#fef3c7", "#fcd34d"),
    "CRITERIA_NOT_MET": ("#7f1d1d", "#fee2e2", "#fca5a5"),
    "CLINICIAN_REVIEW": ("#4c1d95", "#ede9fe", "#c4b5fd"),
    "PARSE_ERROR": ("#7f1d1d", "#fecaca", "#f87171"),
}

_OUTCOME_CLASS: dict[str, str] = {
    "PASSED": "hl-pass",
    "FAILED": "hl-fail",
    "CONFLICT": "hl-conflict",
    "MISSING": "hl-miss",
}


def _find_span_interval(chart_text: str, span: str) -> tuple[int, int] | None:
    """Locate a grounded span's character interval in `chart_text` (exact or ws-insensitive)."""
    needle = (span or "").strip()
    if not needle:
        return None
    idx = chart_text.find(needle)
    if idx != -1:
        return idx, idx + len(needle)

    # Case- and whitespace-flexible regex search
    tokens = [re.escape(tok) for tok in re.split(r"\s+", needle) if tok]
    if not tokens:
        return None
    pattern = r"\s+".join(tokens)
    m = re.search(pattern, chart_text, flags=re.IGNORECASE)
    if m:
        return m.start(), m.end()
    return None


def _render_highlighted_chart(chart_text: str, result: VerificationResult) -> str:
    """Return HTML-escaped chart text with non-overlapping <mark> highlights for grounded spans."""
    raw_hits: list[tuple[int, int, str, str]] = []
    for audit in result.criterion_audits:
        if not audit.span_check.grounded:
            continue
        css_cls = _OUTCOME_CLASS.get(audit.outcome, "hl-pass")
        spans_to_mark = audit.span_check.spans_checked or (
            [audit.span_check.span] if audit.span_check.span else []
        )
        for sp in spans_to_mark:
            interval = _find_span_interval(chart_text, sp)
            if interval is not None:
                start, end = interval
                tooltip = f"{audit.criterion_id} ({audit.outcome})"
                raw_hits.append((start, end, css_cls, tooltip))

    # Sort by start ascending, longer spans first; greedily drop overlapping spans
    raw_hits.sort(key=lambda item: (item[0], -(item[1] - item[0])))
    accepted: list[tuple[int, int, str, str]] = []
    cursor = 0
    for start, end, css_cls, tooltip in raw_hits:
        if start < cursor:
            continue
        accepted.append((start, end, css_cls, tooltip))
        cursor = end

    parts: list[str] = []
    pos = 0
    for start, end, css_cls, tooltip in accepted:
        if start > pos:
            parts.append(html.escape(chart_text[pos:start]))
        parts.append(
            f'<mark class="{css_cls}" title="{html.escape(tooltip)}">'
            f"{html.escape(chart_text[start:end])}"
            f'<span class="tag">{html.escape(tooltip)}</span></mark>'
        )
        pos = end
    if pos < len(chart_text):
        parts.append(html.escape(chart_text[pos:]))
    return "".join(parts)


def render_html_report(
    result: VerificationResult,
    chart_text: str,
    checklist: ChecklistSpec | None = None,
) -> str:
    """Render a standalone, offline-safe HTML clinician review report."""
    fg, bg, border = _DECISION_STYLES.get(result.decision, ("#1f2937", "#f3f4f6", "#d1d5db"))
    highlighted_chart = _render_highlighted_chart(chart_text, result)
    policy_source = checklist.policy_source if checklist else result.pack_id
    notice = (
        checklist.non_diagnostic_notice if checklist else result.hitl_gate.non_diagnostic_notice
    )

    criterion_cards: list[str] = []
    for audit in result.criterion_audits:
        badge_cls = _OUTCOME_CLASS.get(audit.outcome, "hl-miss")
        flags: list[str] = []
        if audit.promoted_to_conflict:
            flags.append("Deterministic conflict promotion")
        if audit.stale_rejected:
            flags.append("Deterministic stale-lab rejection")
        if audit.downgraded_by_span_gate:
            flags.append("Downgraded by verbatim-span gate")
        if audit.span_check.grounded:
            flags.append(f"Span grounded ({audit.span_check.match_type})")
        elif audit.raw_status != "not_documented":
            flags.append(f"Span ungrounded ({audit.span_check.match_type})")

        age_html = ""
        if audit.max_age_days is not None or audit.observed_days_ago is not None:
            obs_str = (
                f"{audit.observed_days_ago:g}d" if audit.observed_days_ago is not None else "n/a"
            )
            max_str = f"<= {audit.max_age_days}d" if audit.max_age_days is not None else "none"
            age_html = (
                f'<div class="meta"><strong>Recency:</strong> observed {html.escape(obs_str)} '
                f"(window: {html.escape(max_str)})</div>"
            )

        spans_html = ""
        if audit.grounded_supporting_spans or audit.grounded_contradicting_spans:
            items: list[str] = []
            for s in audit.grounded_supporting_spans:
                items.append(
                    f'<li><span class="pill pill-sup">Supporting</span> "{html.escape(s)}"</li>'
                )
            for s in audit.grounded_contradicting_spans:
                items.append(
                    f'<li><span class="pill pill-con">Contradicting</span> "{html.escape(s)}"</li>'
                )
            spans_html = f'<ul class="spans">{"".join(items)}</ul>'
        elif audit.span_check.spans_checked:
            items = [f'<li>"{html.escape(s)}"</li>' for s in audit.span_check.spans_checked]
            spans_html = f'<ul class="spans">{"".join(items)}</ul>'

        flags_html = " · ".join(html.escape(f) for f in flags) if flags else "No span claimed"
        val_display = "null" if audit.extracted_value is None else repr(audit.extracted_value)

        criterion_cards.append(
            f"""
        <article class="card">
          <div class="card-head">
            <div>
              <h3>{html.escape(audit.label)}</h3>
              <code class="cid">{html.escape(audit.criterion_id)}</code>
            </div>
            <span class="badge {badge_cls}">{html.escape(audit.outcome)}</span>
          </div>
          <blockquote class="policy">{html.escape(audit.policy_quote)}</blockquote>
          <div class="meta">
            <strong>Status:</strong> <code>{html.escape(audit.effective_status)}</code>
            (raw: <code>{html.escape(audit.raw_status)}</code>) ·
            <strong>Value:</strong> <code>{html.escape(val_display)}</code>
          </div>
          {age_html}
          <div class="meta"><strong>Deterministic Audit:</strong> {flags_html}</div>
          <div class="reason">{html.escape(audit.reason)}</div>
          {spans_html}
        </article>"""
        )

    hitl_items = "".join(
        f'<li><label><input type="checkbox"> {html.escape(line)}</label></li>'
        for line in result.hitl_gate.verification_checklist
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>MedGemma 2 Clinical Verification Audit — {html.escape(result.pack_id)}</title>
  <style>
    :root {{
      --bg: #f8f7f4;
      --surface: #ffffff;
      --ink: #1c1f23;
      --muted: #5a6470;
      --border: #dfe3e8;
      --accent: #0f4c5c;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--ink);
      line-height: 1.5;
    }}
    header {{
      background: var(--accent);
      color: #ffffff;
      padding: 18px 28px;
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
    }}
    header h1 {{ margin: 0; font-size: 1.2rem; }}
    header .sub {{ font-size: 0.86rem; opacity: 0.88; margin-top: 2px; }}
    .decision-pill {{
      font-weight: 700;
      font-size: 0.95rem;
      padding: 8px 16px;
      border-radius: 999px;
      color: {fg};
      background: {bg};
      border: 1.5px solid {border};
    }}
    .notice {{
      background: #fff7ed;
      border-bottom: 1px solid #fed7aa;
      color: #9a3412;
      padding: 10px 28px;
      font-size: 0.85rem;
    }}
    main {{
      display: grid;
      grid-template-columns: minmax(320px, 1fr) minmax(360px, 1.15fr);
      gap: 22px;
      padding: 22px 28px;
      max-width: 1440px;
      margin: 0 auto;
    }}
    @media (max-width: 900px) {{
      main {{ grid-template-columns: 1fr; }}
    }}
    .panel {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 18px 20px;
    }}
    .panel h2 {{
      margin: 0 0 12px 0;
      font-size: 1.02rem;
      color: var(--accent);
      border-bottom: 1px solid var(--border);
      padding-bottom: 8px;
    }}
    .chart-text {{
      white-space: pre-wrap;
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      font-size: 0.85rem;
      line-height: 1.65;
      background: #fcfcfb;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 14px;
    }}
    mark {{
      padding: 1px 4px;
      border-radius: 4px;
      color: inherit;
    }}
    mark .tag {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      font-size: 0.68rem;
      font-weight: 600;
      margin-left: 4px;
      padding: 0 4px;
      border-radius: 3px;
      background: rgba(0, 0, 0, 0.08);
      vertical-align: middle;
    }}
    .hl-pass {{ background: #dcfce7; color: #14532d; }}
    .hl-fail {{ background: #fee2e2; color: #7f1d1d; }}
    .hl-conflict {{ background: #ede9fe; color: #4c1d95; }}
    .hl-miss {{ background: #fef3c7; color: #78350f; }}
    .legend {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-bottom: 12px;
      font-size: 0.78rem;
    }}
    .legend span {{ padding: 2px 8px; border-radius: 999px; font-weight: 600; }}
    .card {{
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 13px 15px;
      margin-bottom: 12px;
      background: #ffffff;
    }}
    .card-head {{
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      gap: 10px;
    }}
    .card-head h3 {{ margin: 0; font-size: 0.95rem; }}
    .cid {{ font-size: 0.76rem; color: var(--muted); }}
    .badge {{
      font-size: 0.74rem;
      font-weight: 700;
      padding: 3px 9px;
      border-radius: 999px;
      white-space: nowrap;
    }}
    .policy {{
      margin: 8px 0;
      padding: 7px 10px;
      border-left: 3px solid var(--accent);
      background: #f0f7f9;
      font-size: 0.83rem;
      color: #1b3a4b;
    }}
    .meta {{ font-size: 0.81rem; color: var(--muted); margin-top: 4px; }}
    .reason {{ font-size: 0.84rem; margin-top: 6px; font-weight: 500; }}
    .spans {{
      margin: 8px 0 0 0;
      padding-left: 18px;
      font-size: 0.81rem;
      color: #334155;
    }}
    .pill {{
      font-size: 0.7rem;
      font-weight: 700;
      padding: 1px 6px;
      border-radius: 4px;
      margin-right: 4px;
    }}
    .pill-sup {{ background: #dcfce7; color: #14532d; }}
    .pill-con {{ background: #ede9fe; color: #4c1d95; }}
    .hitl {{
      margin-top: 16px;
      padding: 14px;
      border: 1px solid #cbd5e1;
      border-radius: 8px;
      background: #f8fafc;
    }}
    .hitl h3 {{ margin: 0 0 8px 0; font-size: 0.92rem; color: var(--accent); }}
    .hitl ul {{ list-style: none; padding: 0; margin: 0; font-size: 0.83rem; }}
    .hitl li {{ margin-bottom: 6px; }}
    .hitl input {{ margin-right: 6px; }}
  </style>
</head>
<body>
  <header>
    <div>
      <h1>{html.escape(result.title)}</h1>
      <div class="sub">
        Pack: {html.escape(result.pack_id)} · Policy: {html.escape(policy_source)} ·
        Domain: {html.escape(result.domain)}
      </div>
    </div>
    <div class="decision-pill">{html.escape(result.decision)}</div>
  </header>
  <div class="notice">
    <strong>HAI-DEF Non-Diagnostic Research Prototype:</strong> {html.escape(notice)}
  </div>
  <main>
    <section class="panel">
      <h2>Source Clinical Chart (Verbatim Grounded Spans Highlighted)</h2>
      <div class="legend">
        <span class="hl-pass">PASSED</span>
        <span class="hl-miss">MISSING</span>
        <span class="hl-fail">FAILED</span>
        <span class="hl-conflict">CONFLICT (CLINICIAN REVIEW)</span>
      </div>
      <div class="chart-text">{highlighted_chart}</div>
    </section>
    <section class="panel">
      <h2>Deterministic Policy Audit &amp; HITL Sign-Off</h2>
      {"".join(criterion_cards)}
      <div class="hitl">
        <h3>
          Clinician-in-the-Loop (HITL) Verification Gate
          ({html.escape(result.hitl_gate.soc_2018_group)})
        </h3>
        <ul>{hitl_items}</ul>
      </div>
    </section>
  </main>
</body>
</html>
"""
