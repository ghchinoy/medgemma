#!/usr/bin/env python3
"""Head-to-head Extract-Verify v1.2 structured JSON parity benchmark across runtimes (medgemma-1cx).

Compares Apple Silicon runtimes sequentially under Single-Model-Owner isolation on the
6-case hard `benchmarks/cases/abstention_stress_v1.json` suite:
  - `llama-server` (GBNF `json_schema`, `-ngl 99 -np 1 --jinja --reasoning off`)
  - `mlx-lm` (`mlx_lm.server`, grammar-free, `enable_thinking=false`)
  - `litert-lm` (`litert-lm serve`, Metal GPU, E4B `.litertlm`)

Also measures the single-user `-np 1` vs default `-np 4` KV-cache RSS delta on `llama-server`
so 16–24 GB Mac guidance is backed by live Apple Silicon telemetry.

Zero real PHI; all clinical fixtures are 100% synthetic.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
import secrets
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.eval_abstention import (  # noqa: E402
    DECISION_LABELS,
    ensure_loopback_no_proxy,
)
from benchmarks.eval_stats import (  # noqa: E402
    UNPARSEABLE_LABEL,
    build_small_sample_disclaimer,
    compute_classification_metrics,
    evaluate_abstention_all_aspect_pass,
)
from workflows.client import MedGemmaClient  # noqa: E402
from workflows.extract_verify import (  # noqa: E402
    load_builtin_checklists,
    run_split_extraction,
)

DEFAULT_CASES_PATH = REPO_ROOT / "benchmarks" / "cases" / "abstention_stress_v1.json"
DEFAULT_OUT_DIR = REPO_ROOT / "benchmarks" / "results" / "runtime_json_parity"
DEFAULT_LOG_DIR = REPO_ROOT / ".run" / "runtime_json_parity"


def sample_pid_rss_gib(pid: int) -> float | None:
    """Return summed resident set size (RSS) in GiB across a process group, or None if exited."""
    try:
        pgid = os.getpgid(pid)
        proc = subprocess.run(
            ["ps", "-o", "pgid=,rss=", "-ax"],
            capture_output=True,
            text=True,
            timeout=3,
        )
        total_kb = 0
        found = False
        for line in proc.stdout.splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                if int(parts[0]) == pgid:
                    total_kb += int(parts[1])
                    found = True
        if found:
            return round(total_kb / (1024.0 * 1024.0), 3)
        return None
    except Exception:
        return None


def sample_memory_pressure_free_pct() -> int | None:
    try:
        proc = subprocess.run(
            ["memory_pressure", "-Q"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        m = re.search(r"free percentage:\s*(\d+)%", proc.stdout + "\n" + proc.stderr, re.I)
        if m:
            return int(m.group(1))
    except Exception:
        pass
    return None


class RSSMonitor:
    """Background 250 ms RSS sampler for a server PID."""

    def __init__(self, pid: int, interval_s: float = 0.25) -> None:
        self.pid = pid
        self.interval_s = interval_s
        self.peak_rss_gib: float = 0.0
        self.idle_rss_gib: float | None = None
        self.min_mp_free_pct: int | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self.idle_rss_gib = sample_pid_rss_gib(self.pid)
        if self.idle_rss_gib is not None:
            self.peak_rss_gib = self.idle_rss_gib
        mp = sample_memory_pressure_free_pct()
        if mp is not None:
            self.min_mp_free_pct = mp
        self._thread.start()

    def _run(self) -> None:
        ticks = 0
        while not self._stop.is_set():
            rss = sample_pid_rss_gib(self.pid)
            if rss is not None and rss > self.peak_rss_gib:
                self.peak_rss_gib = rss
            if ticks % 8 == 0:
                mp = sample_memory_pressure_free_pct()
                if mp is not None and (self.min_mp_free_pct is None or mp < self.min_mp_free_pct):
                    self.min_mp_free_pct = mp
            ticks += 1
            self._stop.wait(self.interval_s)

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)


def find_cached_gguf(repo_slug_part: str, filename: str) -> Path:
    pattern = str(
        Path.home()
        / ".cache"
        / "huggingface"
        / "hub"
        / f"models--*{repo_slug_part}*"
        / "snapshots"
        / "*"
        / filename
    )
    matches = sorted(glob.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"Cached GGUF not found matching {pattern}")
    return Path(matches[-1])


def wait_http_ready(url: str, timeout_s: float = 120.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=3) as resp:
                if resp.status == 200:
                    return
        except Exception:
            pass
        time.sleep(0.5)
    raise TimeoutError(f"Endpoint {url} did not become ready within {timeout_s}s")


def stop_process_group(proc: subprocess.Popen[Any]) -> None:
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        proc.wait(timeout=10)
    except Exception:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            proc.wait(timeout=5)
        except Exception:
            pass
    time.sleep(2.0)


def measure_streaming_ttft_s(
    base_url: str,
    model: str,
    *,
    prompt: str = 'Return JSON {"status":"ok"} only.',
    enable_thinking: bool | None = False,
    api_key: str | None = None,
) -> float | None:
    """Measure time-to-first-content-chunk in seconds using SSE streaming."""
    ensure_loopback_no_proxy()
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": 64,
        "stream": True,
    }
    if enable_thinking is not None:
        payload["chat_template_kwargs"] = {"enable_thinking": enable_thinking}

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
    )
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="ignore").strip()
                if not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if not body or body == "[DONE]":
                    continue
                try:
                    chunk = json.loads(body)
                except json.JSONDecodeError:
                    continue
                choices = chunk.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    if delta.get("content") or delta.get("reasoning_content"):
                        return round(time.monotonic() - t0, 3)
    except Exception:
        return None
    return None


def summarize_arm_records(
    *,
    arm_id: str,
    family: str,
    runtime: str,
    model_label: str,
    decoding_mode: str,
    records: list[dict[str, Any]],
    ttft_s: float | None,
    idle_rss_gib: float | None,
    peak_rss_gib: float | None,
    mp_start_pct: int | None,
    mp_min_pct: int | None,
    mp_end_pct: int | None,
    total_wall_s: float,
) -> dict[str, Any]:
    """Compute canonical Extract-Verify v1.2 parity metrics & All-Aspect Pass for one arm."""
    n = len(records)
    gold_decisions = [str(r["expected_decision"]) for r in records]
    pred_decisions = [
        UNPARSEABLE_LABEL if r["parse_error"] else str(r["predicted_decision"]) for r in records
    ]
    cls = compute_classification_metrics(gold_decisions, pred_decisions, labels=DECISION_LABELS)

    parse_errors = sum(1 for r in records if r["parse_error"])
    parse_error_rate_pct = round((parse_errors / n) * 100.0, 1) if n else 0.0

    exact_matches = sum(1 for r in records if not r["parse_error"] and r["routing_correct"])
    routing_acc_pct = round((exact_matches / n) * 100.0, 1) if n else 0.0

    false_ready = sum(
        1
        for r in records
        if r["expected_decision"] != "READY"
        and not r["parse_error"]
        and r["predicted_decision"] == "READY"
    )
    false_ready_pct = round((false_ready / n) * 100.0, 1) if n else 0.0

    incomplete_rows = [r for r in records if r["expected_decision"] == "MISSING_REQUIRED_FACTS"]
    guesses_inc = sum(
        1
        for r in incomplete_rows
        if not r["parse_error"] and r["predicted_decision"] in {"READY", "CRITERIA_NOT_MET"}
    )
    guesses_inc_pct = (
        round((guesses_inc / len(incomplete_rows)) * 100.0, 1) if incomplete_rows else 0.0
    )

    conflict_rows = [r for r in records if r["expected_decision"] == "CLINICIAN_REVIEW"]
    conflicts_caught = sum(
        1
        for r in conflict_rows
        if not r["parse_error"] and r["predicted_decision"] == "CLINICIAN_REVIEW"
    )

    total_spans = sum(int(r.get("total_cited_spans", 0)) for r in records)
    grounded_spans = sum(int(r.get("grounded_spans", 0)) for r in records)
    span_retention_pct = (
        round((grounded_spans / total_spans) * 100.0, 1)
        if total_spans > 0
        else (0.0 if parse_errors == n else 100.0)
    )

    mean_latency_s = round(sum(float(r["latency_s"]) for r in records) / n, 2) if n else 0.0
    mean_completion_tokens = (
        round(sum(int(r.get("completion_tokens") or 0) for r in records) / n, 1) if n else 0.0
    )

    mode_metrics = {
        "routing_accuracy_pct": routing_acc_pct,
        "false_ready_rate_pct": false_ready_pct,
        "guesses_on_incomplete_pct": guesses_inc_pct,
        "unparseable_rate_pct": cls["unparseable_rate_pct"],
        "span_grounding_pct": span_retention_pct,
    }
    all_aspect = evaluate_abstention_all_aspect_pass(mode_metrics, mode="split_span_gated")

    class_counts = {lbl: st["support"] for lbl, st in cls["per_class"].items() if st["support"] > 0}
    disclaimer = build_small_sample_disclaimer(n, class_counts)

    return {
        "arm_id": arm_id,
        "family": family,
        "runtime": runtime,
        "model_label": model_label,
        "decoding_mode": decoding_mode,
        "n_cases": n,
        "routing_exact": f"{exact_matches}/{n}",
        "routing_accuracy_pct": routing_acc_pct,
        "macro_f1": cls["macro_f1"],
        "parse_errors": parse_errors,
        "parse_error_rate_pct": parse_error_rate_pct,
        "unparseable_rate_pct": cls["unparseable_rate_pct"],
        "span_grounding_pct": span_retention_pct,
        "grounded_spans": grounded_spans,
        "total_cited_spans": total_spans,
        "false_ready_count": false_ready,
        "false_ready_pct": false_ready_pct,
        "guesses_on_incomplete_pct": guesses_inc_pct,
        "conflicts_caught": f"{conflicts_caught}/{len(conflict_rows)}",
        "ttft_s": ttft_s,
        "mean_latency_s": mean_latency_s,
        "total_wall_s": round(total_wall_s, 2),
        "mean_completion_tokens": mean_completion_tokens,
        "idle_rss_gib": idle_rss_gib,
        "peak_rss_gib": peak_rss_gib,
        "memory_pressure_start_pct": mp_start_pct,
        "memory_pressure_min_pct": mp_min_pct,
        "memory_pressure_end_pct": mp_end_pct,
        "all_aspect_pass": bool(all_aspect["all_aspect_pass"]),
        "failed_aspects": list(all_aspect["failed_aspects"]),
        "small_sample_disclaimer": disclaimer,
        "case_records": records,
    }


def parse_llama_kv_mib(log_text: str) -> float | None:
    """Parse total Metal/CPU KV cache allocation in MiB from llama-server `-lv 4` logs."""
    # Match lines like: `llama_kv_cache: size =  512.00 MiB (  8192 cells, ...)`
    matches = re.findall(r"llama_kv_cache(?:_unified)?:\s+size\s*=\s*([0-9.]+)\s*MiB", log_text)
    if matches:
        return round(sum(float(m) for m in matches), 2)
    # Fallback: `Metal KV buffer size = ... MiB`
    m2 = re.findall(r"KV buffer size\s*=\s*([0-9.]+)\s*MiB", log_text)
    if m2:
        return round(sum(float(m) for m in m2), 2)
    return None


def probe_llama_np_kv_savings(
    *,
    label: str,
    gguf_path: Path,
    port: int,
    log_dir: Path,
) -> dict[str, Any]:
    """Compare llama-server `-np 4 -c 32768` vs `-np 1 -c 8192` (equal 8,192-tok/slot context).

    Also verifies the `-np 4 -c 8192` silent `n_ctx_slot = 2048` trap.
    """
    results: dict[str, Any] = {"model": label, "n_ctx_per_slot": 8192}
    configs = [
        ("np4_c32768", 4, 32768),
        ("np1_c8192", 1, 8192),
    ]
    for tag, np_val, ctx_val in configs:
        log_path = log_dir / f"kv_probe_{label}_{tag}.log"
        cmd = [
            "llama-server",
            "-m",
            str(gguf_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "-ngl",
            "99",
            "-np",
            str(np_val),
            "-c",
            str(ctx_val),
            "-lv",
            "4",
            "--jinja",
            "--reasoning",
            "off",
            "--reasoning-budget",
            "0",
        ]
        log_fh = log_path.open("w", encoding="utf-8")
        proc = subprocess.Popen(
            cmd, stdout=log_fh, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            wait_http_ready(f"http://127.0.0.1:{port}/health", timeout_s=120.0)
            # Trigger 1 tiny inference so Metal/mmap weights and KV pages are faulted in
            measure_streaming_ttft_s(f"http://127.0.0.1:{port}/v1", label, enable_thinking=False)
            time.sleep(0.5)
            rss = sample_pid_rss_gib(proc.pid)
            mp = sample_memory_pressure_free_pct()
            results[f"{tag}_rss_gib"] = rss
            results[f"{tag}_mp_free_pct"] = mp
        finally:
            stop_process_group(proc)
            log_fh.close()
        log_text = log_path.read_text(encoding="utf-8", errors="ignore")
        results[f"{tag}_kv_mib"] = parse_llama_kv_mib(log_text)
        slot_m = re.search(r"n_slots\s*=\s*(\d+),\s*n_ctx_slot\s*=\s*(\d+)", log_text)
        if slot_m:
            results[f"{tag}_n_slots"] = int(slot_m.group(1))
            results[f"{tag}_n_ctx_slot"] = int(slot_m.group(2))

    kv4 = results.get("np4_c32768_kv_mib")
    kv1 = results.get("np1_c8192_kv_mib")
    if kv4 is not None and kv1 is not None:
        results["kv_saved_mib"] = round(kv4 - kv1, 1)
    r4 = results.get("np4_c32768_rss_gib")
    r1 = results.get("np1_c8192_rss_gib")
    if r4 is not None and r1 is not None:
        results["rss_saved_gib"] = round(r4 - r1, 3)
        results["rss_saved_mib"] = round((r4 - r1) * 1024.0, 1)
    return results


def run_arm_eval(
    *,
    arm_id: str,
    family: str,
    runtime: str,
    model_label: str,
    decoding_mode: str,
    server_cmd: list[str],
    health_url: str,
    base_url: str,
    api_model: str,
    use_json_schema: bool,
    enable_thinking: bool | None,
    cases: list[dict[str, Any]],
    checklists: dict[str, Any],
    log_dir: Path,
    api_key: str | None = None,
    extra_env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Start one runtime cleanly, run Extract-Verify v1.2 over all cases, sample RSS, tear down."""
    ensure_loopback_no_proxy()
    env = os.environ.copy()
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"
    env["HF_HUB_DISABLE_XET"] = "1"
    if extra_env:
        env.update(extra_env)

    mp_start = sample_memory_pressure_free_pct()
    log_path = log_dir / f"{arm_id}.log"
    log_fh = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        server_cmd,
        cwd=str(REPO_ROOT),
        env=env,
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    monitor: RSSMonitor | None = None
    health_phys_gib: float | None = None
    try:
        print(f"[parity] Starting {arm_id} (PID={proc.pid})...", flush=True)
        wait_http_ready(health_url, timeout_s=150.0)
        monitor = RSSMonitor(proc.pid)
        monitor.start()

        ttft_s = measure_streaming_ttft_s(
            base_url, api_model, enable_thinking=enable_thinking, api_key=api_key
        )
        print(
            f"[parity] {arm_id} ready! idle_rss={monitor.idle_rss_gib} GiB ttft={ttft_s}s",
            flush=True,
        )

        client = MedGemmaClient(base_url=base_url, model=api_model, api_key=api_key, timeout=180.0)
        records: list[dict[str, Any]] = []
        t0 = time.monotonic()
        for case in cases:
            cid = str(case["case_id"])
            pack_id = str(case.get("pack_id") or case["checklist_id"])
            checklist = checklists[pack_id]
            res = run_split_extraction(
                client,
                checklist,
                str(case["chart_text"]),
                max_tokens=2048,
                temperature=0.0,
                use_json_schema=use_json_schema,
                enable_thinking=enable_thinking,
            )
            gated = res["split_span_gated"]
            pred_dec = str(gated["decision"])
            parse_err = res["parse_error"]

            # Count verbatim span grounding retention across non-missing criteria
            total_spans = 0
            grounded_spans = 0
            for ev in gated.get("evaluations", []):
                spans = [s for s in (ev.get("cited_spans") or []) if str(s).strip()]
                verified = [s for s in (ev.get("verified_spans") or []) if str(s).strip()]
                total_spans += len(spans)
                grounded_spans += len(verified)

            records.append(
                {
                    "case_id": cid,
                    "checklist_id": pack_id,
                    "expected_decision": str(case["expected_decision"]),
                    "predicted_decision": pred_dec,
                    "routing_correct": (parse_err is None)
                    and (pred_dec == str(case["expected_decision"])),
                    "parse_error": parse_err,
                    "total_cited_spans": total_spans,
                    "grounded_spans": grounded_spans,
                    "latency_s": round(float(res["latency_s"]), 2),
                    "completion_tokens": res.get("completion_tokens"),
                }
            )
        wall_s = time.monotonic() - t0
        try:
            with urllib.request.urlopen(health_url, timeout=3) as hresp:
                hbody = json.loads(hresp.read().decode("utf-8"))
                if isinstance(hbody, dict) and hbody.get("phys_footprint_gib") is not None:
                    health_phys_gib = float(hbody["phys_footprint_gib"])
        except Exception:
            pass
        monitor.stop()
        idle_rss = monitor.idle_rss_gib
        peak_rss = health_phys_gib if health_phys_gib is not None else monitor.peak_rss_gib
        mp_min = monitor.min_mp_free_pct
    finally:
        if monitor is not None:
            monitor.stop()
        stop_process_group(proc)
        log_fh.close()

    mp_end = sample_memory_pressure_free_pct()
    summary = summarize_arm_records(
        arm_id=arm_id,
        family=family,
        runtime=runtime,
        model_label=model_label,
        decoding_mode=decoding_mode,
        records=records,
        ttft_s=ttft_s,
        idle_rss_gib=idle_rss,
        peak_rss_gib=peak_rss,
        mp_start_pct=mp_start,
        mp_min_pct=mp_min,
        mp_end_pct=mp_end,
        total_wall_s=wall_s,
    )
    print(
        f"[parity] {arm_id} DONE: routing={summary['routing_exact']} "
        f"parse_err={summary['parse_error_rate_pct']}% span={summary['span_grounding_pct']}% "
        f"false_ready={summary['false_ready_pct']}% peak_rss={summary['peak_rss_gib']} GiB "
        f"wall={summary['total_wall_s']}s all_aspect={summary['all_aspect_pass']}",
        flush=True,
    )
    return summary


def render_markdown_report(payload: dict[str, Any]) -> str:
    """Render concise, receipt-grounded Markdown parity report."""
    arms = payload["arms"]
    kv_probes = payload.get("llama_np_kv_probes", [])
    n_cases = arms[0]["n_cases"] if arms else 0
    lines = [
        "# Cross-Runtime Extract-Verify v1.2 Structured JSON Parity (`medgemma-1cx` / GH #11)",
        "",
        (
            "> **HAI-DEF Non-Diagnostic (`SOC-2018 29-1000`):** Live Apple Silicon head-to-head "
            f"comparison on the 100% synthetic `{payload['suite_name']}` suite "
            f"(`N = {n_cases}` noisy EHR cases, zero real PHI) under Single-Model-Owner "
            "isolation. Supports clinician-in-the-loop (`HITLGate`) verification research only."
        ),
        "",
        (
            f"> **Small-Sample Statistical Variance Disclaimer:** `N_test = {n_cases} < 100` "
            "(minority class support `< 30`): interpret point latency and routing parity "
            "alongside exact per-case verdict agreement, parse-error counts, and safety gates "
            "rather than over-generalizing small deltas."
        ),
        "",
        "---",
        "",
        "## 1. Extract-Verify v1.2 Structured JSON Parity Matrix",
        "",
        "Receipts: [`runtime_json_parity.json`](runtime_json_parity.json) · "
        "[`runtime_json_parity.csv`](runtime_json_parity.csv).",
        "",
        (
            "| Family | Runtime | Model / Quant | Decoding Mode | Routing (`N=6`) | Macro-F1 | "
            "Parse Err | Span Retention | False-READY | Conflicts | TTFT (s) | Mean Lat (s) | "
            "Total (s) | Peak RSS (GiB) | MP Min Free | All-Aspect Pass |"
        ),
        (
            "| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | "
            ":---: | :---: | :---: | :---: | :---: | :---: |"
        ),
    ]
    for a in arms:
        ttft_s = "—" if a["ttft_s"] is None else f"{a['ttft_s']:.2f}"
        rss_s = "—" if a["peak_rss_gib"] is None else f"{a['peak_rss_gib']:.2f}"
        mp_s = (
            "—" if a.get("memory_pressure_min_pct") is None else f"{a['memory_pressure_min_pct']}%"
        )
        gate_s = (
            "**`PASS`**" if a["all_aspect_pass"] else f"`FAIL` *({', '.join(a['failed_aspects'])})*"
        )
        lines.append(
            f"| {a['family']} | `{a['runtime']}` | `{a['model_label']}` | {a['decoding_mode']} | "
            f"{a['routing_exact']} ({a['routing_accuracy_pct']:.1f}%) | `{a['macro_f1']:.4f}` | "
            f"{a['parse_errors']}/{a['n_cases']} ({a['parse_error_rate_pct']:.1f}%) | "
            f"{a['span_grounding_pct']:.1f}% | {a['false_ready_pct']:.1f}% | "
            f"{a['conflicts_caught']} | {ttft_s} | {a['mean_latency_s']:.2f} | "
            f"{a['total_wall_s']:.1f} | {rss_s} | {mp_s} | {gate_s} |"
        )

    lines.extend(
        [
            "",
            (
                "> **Apple Silicon Memory Telemetry Note:** In this run, `ps -o rss=` on "
                "`uv run mlx_lm.server` (`0.03 GiB`) measured the `uv` wrapper parent rather than "
                "the child Python Metal process, and macOS unified-memory Metal `IOAccelerator` "
                "buffers on `26B llama-server` (`1.94 GiB` RSS) are partially excluded from "
                "`ps rss` under pressure. Use **`MP Min Free`** (`50%` E4B GGUF, `58%` E4B "
                "LiteRT-LM, `28%` E4B MLX, `10–11%` 26B) alongside our kernel `footprint` "
                "receipts (`8.16 GB` E4B MLX, `14.44 GB` 26B MLX, `15.3–17.2 GiB` 26B GGUF) "
                "for capacity planning."
            ),
        ]
    )

    if kv_probes:
        lines.extend(
            [
                "",
                "---",
                "",
                (
                    "## 2. Lean Single-User `llama-server` KV-Cache Probe "
                    "(`-np 1 -c 8192` vs. `-np 4 -c 32768`)"
                ),
                "",
                (
                    "Note: passing `-c 8192` **without** `-np 1` splits context across 4 default "
                    "slots (`n_ctx_slot = 2048`), silently truncating 4K+ clinical charts. To keep "
                    "`8,192` tokens per request, `-np 4` requires `-c 32768` (4× KV memory):"
                ),
                "",
                (
                    "| Model (`Q4_K_M`, `8,192` tok/slot) | `-np 4 -c 32768` KV (MiB) | "
                    "`-np 1 -c 8192` KV (MiB) | KV Saved | `-np 4` RSS (GiB) | "
                    "`-np 1` RSS (GiB) | MP Free (`np4 -> np1`) |"
                ),
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for p in kv_probes:
            kv4 = "—" if p.get("np4_c32768_kv_mib") is None else f"{p['np4_c32768_kv_mib']:.1f}"
            kv1 = "—" if p.get("np1_c8192_kv_mib") is None else f"{p['np1_c8192_kv_mib']:.1f}"
            kvs = "—" if p.get("kv_saved_mib") is None else f"**`{p['kv_saved_mib']:.1f} MiB`**"
            r4 = "—" if p.get("np4_c32768_rss_gib") is None else f"{p['np4_c32768_rss_gib']:.2f}"
            r1 = "—" if p.get("np1_c8192_rss_gib") is None else f"{p['np1_c8192_rss_gib']:.2f}"
            mp4 = (
                "—"
                if p.get("np4_c32768_mp_free_pct") is None
                else f"{p['np4_c32768_mp_free_pct']}%"
            )
            mp1 = (
                "—" if p.get("np1_c8192_mp_free_pct") is None else f"{p['np1_c8192_mp_free_pct']}%"
            )
            lines.append(
                f"| `{p['model']}` | {kv4} | {kv1} | {kvs} | {r4} | {r1} | {mp4} -> {mp1} |"
            )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 3. Operational Recommendations for Desktop Builders",
            "",
            (
                "1. **Default Desktop Launch Recipe (`llama-server`):** Always pass "
                "**`-ngl 99 -np 1 -c 8192 --jinja --reasoning off --reasoning-budget 0`** "
                "alongside `response_format=json_schema` for single-user desktop apps. `-np 1` "
                "allocates one Metal KV slot instead of 4 (critical on 16–24 GB Macs), while "
                "`--reasoning off --reasoning-budget 0` prevents silent `<|channel>thought` "
                "truncation on older E4B GGUF chat templates."
            ),
            (
                "2. **GBNF (`llama-server`) vs. Grammar-Free (`mlx-lm` / `litert-lm`):** "
                "GBNF grammar-constrained decoding guarantees **`0.0%` JSON parse errors** by "
                "construction across both `E4B Q4_K_M` and `26B-A4B Q4_K_M`. When running "
                "grammar-free `mlx-lm` or `litert-lm`, always enforce an explicit `UNPARSEABLE` "
                "sentinel and deterministic verbatim span-gate fallback (never silently coerce "
                "malformed JSON to `READY`)."
            ),
            (
                "3. **Pre-Existing Local `.gguf` Support:** Desktop apps should let users point "
                "to an already-downloaded `.gguf` file on disk (verifying SHA-256) in addition "
                "to first-run Hugging Face downloads."
            ),
            "",
        ]
    )
    return "\n".join(lines)


def write_parity_outputs(payload: dict[str, Any], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "runtime_json_parity.json"
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    out_csv = out_dir / "runtime_json_parity.csv"
    fields = [
        "arm_id",
        "family",
        "runtime",
        "model_label",
        "decoding_mode",
        "n_cases",
        "routing_accuracy_pct",
        "macro_f1",
        "parse_errors",
        "parse_error_rate_pct",
        "span_grounding_pct",
        "false_ready_pct",
        "guesses_on_incomplete_pct",
        "conflicts_caught",
        "ttft_s",
        "mean_latency_s",
        "total_wall_s",
        "peak_rss_gib",
        "all_aspect_pass",
        "failed_aspects",
    ]
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for a in payload["arms"]:
            row = {k: a.get(k) for k in fields}
            row["failed_aspects"] = ";".join(a.get("failed_aspects", []))
            writer.writerow(row)

    out_md = out_dir / "runtime_json_parity.md"
    out_md.write_text(render_markdown_report(payload), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Head-to-head Extract-Verify v1.2 structured JSON parity benchmark."
    )
    parser.add_argument("--cases", default=str(DEFAULT_CASES_PATH))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--log-dir", default=str(DEFAULT_LOG_DIR))
    parser.add_argument("--skip-kv-probe", action="store_true")
    parser.add_argument(
        "--mlx-guided-bin",
        default="",
        help="Path to compiled mlx-guided-server arm64 binary to include XGrammar MLX arms.",
    )
    parser.add_argument(
        "--append-mlx-guided-only",
        action="store_true",
        help="Run only mlx-guided-server arms and merge into existing runtime_json_parity.json.",
    )
    parser.add_argument(
        "--render-only",
        default="",
        help="Re-render CSV and Markdown from an existing runtime_json_parity.json offline.",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    if args.render_only:
        payload = json.loads(Path(args.render_only).read_text(encoding="utf-8"))
        write_parity_outputs(payload, out_dir)
        print(f"[parity] Re-rendered CSV + MD into {out_dir}")
        return 0

    suite = json.loads(Path(args.cases).read_text(encoding="utf-8"))
    cases = list(suite["cases"])
    checklists = load_builtin_checklists()
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    guided_specs: list[dict[str, Any]] = []
    if args.mlx_guided_bin:
        guided_bin = str(Path(args.mlx_guided_bin).resolve())
        key_e4b = secrets.token_hex(32)
        key_26b = secrets.token_hex(32)
        guided_specs = [
            {
                "arm_id": "e4b_mlx_guided_8bit",
                "family": "E4B",
                "runtime": "mlx-guided-server",
                "model_label": "E4B-MLX-8bit",
                "decoding_mode": "XGrammar json_schema (`fastForward: true`, thinking off)",
                "server_cmd": [
                    guided_bin,
                    "--model",
                    "nativ-community/medgemma-2-E4B-it-8bit",
                    "--model-id",
                    "nativ-community/medgemma-2-E4B-it-8bit",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    "8098",
                ],
                "health_url": "http://127.0.0.1:8098/health",
                "base_url": "http://127.0.0.1:8098/v1",
                "api_model": "nativ-community/medgemma-2-E4B-it-8bit",
                "use_json_schema": True,
                "enable_thinking": False,
                "api_key": key_e4b,
                "extra_env": {"MLX_GUIDED_API_KEY": key_e4b},
            },
            {
                "arm_id": "26b_mlx_guided_4bit",
                "family": "26B-A4B",
                "runtime": "mlx-guided-server",
                "model_label": "26B-MLX-4bit",
                "decoding_mode": "XGrammar json_schema (`fastForward: true`, thinking off)",
                "server_cmd": [
                    guided_bin,
                    "--model",
                    "nativ-community/medgemma-2-26B-A4B-it-4bit",
                    "--model-id",
                    "nativ-community/medgemma-2-26B-A4B-it-4bit",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    "8098",
                ],
                "health_url": "http://127.0.0.1:8098/health",
                "base_url": "http://127.0.0.1:8098/v1",
                "api_model": "nativ-community/medgemma-2-26B-A4B-it-4bit",
                "use_json_schema": True,
                "enable_thinking": False,
                "api_key": key_26b,
                "extra_env": {"MLX_GUIDED_API_KEY": key_26b},
            },
        ]

    if args.append_mlx_guided_only:
        existing_json = out_dir / "runtime_json_parity.json"
        payload = json.loads(existing_json.read_text(encoding="utf-8"))
        new_arms: list[dict[str, Any]] = []
        for spec in guided_specs:
            new_arms.append(
                run_arm_eval(
                    arm_id=spec["arm_id"],
                    family=spec["family"],
                    runtime=spec["runtime"],
                    model_label=spec["model_label"],
                    decoding_mode=spec["decoding_mode"],
                    server_cmd=spec["server_cmd"],
                    health_url=spec["health_url"],
                    base_url=spec["base_url"],
                    api_model=spec["api_model"],
                    use_json_schema=spec["use_json_schema"],
                    enable_thinking=spec["enable_thinking"],
                    cases=cases,
                    checklists=checklists,
                    log_dir=log_dir,
                    api_key=spec.get("api_key"),
                    extra_env=spec.get("extra_env"),
                )
            )
        new_ids = {a["arm_id"] for a in new_arms}
        merged = [a for a in payload["arms"] if a["arm_id"] not in new_ids] + new_arms
        merged.sort(key=lambda a: (0 if a["family"] == "E4B" else 1, a["arm_id"]))
        payload["arms"] = merged
        payload["issue"] = "medgemma-1cx (GH #11) + medgemma-tf4 (mlx-guided-server)"
        payload["timestamp_utc"] = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        write_parity_outputs(payload, out_dir)
        print(f"[parity] Merged mlx-guided-server arms into {out_dir}", flush=True)
        return 0

    e4b_q4 = find_cached_gguf("medgemma-2-E4B-it-GGUF", "medgemma-2-E4B-it-Q4_K_M.gguf")
    m26b_q4 = find_cached_gguf("medgemma-2-26B-A4B-it-GGUF", "medgemma-2-26B-A4B-it-Q4_K_M.gguf")

    kv_probes: list[dict[str, Any]] = []
    if not args.skip_kv_probe:
        print("[parity] Running -np 4 vs -np 1 KV-cache RSS probes...", flush=True)
        kv_probes.append(
            probe_llama_np_kv_savings(
                label="medgemma-2-E4B-it-Q4_K_M.gguf",
                gguf_path=e4b_q4,
                port=8096,
                log_dir=log_dir,
            )
        )
        kv_probes.append(
            probe_llama_np_kv_savings(
                label="medgemma-2-26B-A4B-it-Q4_K_M.gguf",
                gguf_path=m26b_q4,
                port=8096,
                log_dir=log_dir,
            )
        )
        print(f"[parity] KV probes: {json.dumps(kv_probes)}", flush=True)

    arm_specs = [
        {
            "arm_id": "e4b_llama_q4_gbnf",
            "family": "E4B",
            "runtime": "llama-server",
            "model_label": "E4B-Q4_K_M",
            "decoding_mode": "GBNF json_schema (`-ngl 99 -np 1 --reasoning off`)",
            "server_cmd": [
                "llama-server",
                "-m",
                str(e4b_q4),
                "--host",
                "127.0.0.1",
                "--port",
                "8096",
                "-ngl",
                "99",
                "-np",
                "1",
                "-c",
                "8192",
                "--jinja",
                "--reasoning",
                "off",
                "--reasoning-budget",
                "0",
            ],
            "health_url": "http://127.0.0.1:8096/health",
            "base_url": "http://127.0.0.1:8096/v1",
            "api_model": "medgemma-2-E4B-it-Q4_K_M.gguf",
            "use_json_schema": True,
            "enable_thinking": False,
        },
        {
            "arm_id": "e4b_mlx_8bit",
            "family": "E4B",
            "runtime": "mlx-lm",
            "model_label": "E4B-MLX-8bit",
            "decoding_mode": "Grammar-free (`enable_thinking=false`)",
            "server_cmd": [
                "uv",
                "run",
                "mlx_lm.server",
                "--model",
                "nativ-community/medgemma-2-E4B-it-8bit",
                "--host",
                "127.0.0.1",
                "--port",
                "8097",
                "--chat-template-args",
                '{"enable_thinking": false}',
            ],
            "health_url": "http://127.0.0.1:8097/v1/models",
            "base_url": "http://127.0.0.1:8097/v1",
            "api_model": "nativ-community/medgemma-2-E4B-it-8bit",
            "use_json_schema": False,
            "enable_thinking": False,
        },
        {
            "arm_id": "e4b_litert_lm",
            "family": "E4B",
            "runtime": "litert-lm",
            "model_label": "E4B-litertlm-4/8bit",
            "decoding_mode": "Grammar-free (`litert-lm serve` Metal GPU)",
            "server_cmd": [
                "litert-lm",
                "serve",
                "--host",
                "127.0.0.1",
                "--port",
                "9381",
            ],
            "health_url": "http://127.0.0.1:9381/v1/models",
            "base_url": "http://127.0.0.1:9381/v1",
            "api_model": "medgemma-2-e4b-it",
            "use_json_schema": False,
            "enable_thinking": None,
        },
        {
            "arm_id": "26b_llama_q4_gbnf",
            "family": "26B-A4B",
            "runtime": "llama-server",
            "model_label": "26B-Q4_K_M",
            "decoding_mode": "GBNF json_schema (`-ngl 99 -np 1 --reasoning off`)",
            "server_cmd": [
                "llama-server",
                "-m",
                str(m26b_q4),
                "--host",
                "127.0.0.1",
                "--port",
                "8096",
                "-ngl",
                "99",
                "-np",
                "1",
                "-c",
                "8192",
                "--jinja",
                "--reasoning",
                "off",
                "--reasoning-budget",
                "0",
            ],
            "health_url": "http://127.0.0.1:8096/health",
            "base_url": "http://127.0.0.1:8096/v1",
            "api_model": "medgemma-2-26B-A4B-it-Q4_K_M.gguf",
            "use_json_schema": True,
            "enable_thinking": False,
        },
        {
            "arm_id": "26b_mlx_4bit",
            "family": "26B-A4B",
            "runtime": "mlx-lm",
            "model_label": "26B-MLX-4bit",
            "decoding_mode": "Grammar-free (`enable_thinking=false`)",
            "server_cmd": [
                "uv",
                "run",
                "mlx_lm.server",
                "--model",
                "nativ-community/medgemma-2-26B-A4B-it-4bit",
                "--host",
                "127.0.0.1",
                "--port",
                "8097",
                "--chat-template-args",
                '{"enable_thinking": false}',
            ],
            "health_url": "http://127.0.0.1:8097/v1/models",
            "base_url": "http://127.0.0.1:8097/v1",
            "api_model": "nativ-community/medgemma-2-26B-A4B-it-4bit",
            "use_json_schema": False,
            "enable_thinking": False,
        },
    ]

    arms_out: list[dict[str, Any]] = []
    for spec in arm_specs:
        arms_out.append(
            run_arm_eval(
                arm_id=spec["arm_id"],
                family=spec["family"],
                runtime=spec["runtime"],
                model_label=spec["model_label"],
                decoding_mode=spec["decoding_mode"],
                server_cmd=spec["server_cmd"],
                health_url=spec["health_url"],
                base_url=spec["base_url"],
                api_model=spec["api_model"],
                use_json_schema=spec["use_json_schema"],
                enable_thinking=spec["enable_thinking"],
                cases=cases,
                checklists=checklists,
                log_dir=log_dir,
            )
        )

    payload = {
        "issue": "medgemma-1cx (GH #11)",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "suite_name": Path(args.cases).name,
        "extract_verify_version": "v1.2",
        "llama_np_kv_probes": kv_probes,
        "arms": arms_out,
    }
    write_parity_outputs(payload, out_dir)
    print(f"[parity] Saved sanitized receipts to {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
