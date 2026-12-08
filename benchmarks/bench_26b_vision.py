#!/usr/bin/env python3
"""MedGemma 2 26B-A4B MoE + mmproj vs E4B multimodal vision benchmark harness (medgemma-a51.3).

Evaluates MedGemma 2 26B-A4B (`ggml-org/medgemma-2-26B-A4B-it-GGUF`, Q4_K_M + mmproj Q8_0)
via `llama-server` on 127.0.0.1:8095 across the 4 open-licensed medical imaging fixtures
from `benchmarks/cases/e4b_cases.json`:
  - `img_radiology_cxr` (radiology)
  - `img_dermatology_nevus` (dermatology)
  - `img_pathology_histology` (pathology)
  - `img_ophthalmology_fundus` (ophthalmology)

Loads the latest E4B baseline receipt (`benchmarks/results/bench_e4b_*.json`) and writes
side-by-side comparison artifacts comparing 26B Q4_K_M + mmproj vs E4B litert-lm vs E4B Q8_0:
  - `benchmarks/results/bench_26b_vision_<ts>.json`
  - `benchmarks/results/bench_26b_vision.csv`
  - `benchmarks/results/bench_26b_vision.md`

HAI-DEF Notice: All imaging fixtures are publicly licensed (CC0 / CC BY-SA 4.0) de-identified
educational samples. Zero real PHI. Non-diagnostic benchmark only; clinician-in-the-loop (HITL)
verification is required for all clinical outputs.
"""

from __future__ import annotations

import argparse
import base64
import csv
import json
import mimetypes
import os
import platform
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download
from rich.console import Console
from rich.table import Table

# Allow running directly as `uv run python benchmarks/bench_26b_vision.py`
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from workflows.client import CLINICAL_SYSTEM_GUARDRAIL  # noqa: E402

GGUF_26B_REPO = "ggml-org/medgemma-2-26B-A4B-it-GGUF"
GGUF_26B_MODEL_FILE = "medgemma-2-26B-A4B-it-Q4_K_M.gguf"
GGUF_26B_MMPROJ_FILE = "mmproj-medgemma-2-26B-A4B-it-Q8_0.gguf"

DEFAULT_PORT = 8095
DEFAULT_MAX_TOKENS = 1024
DEFAULT_TIMEOUT_S = 240.0

VARIANT_26B = "26B Q4_K_M + mmproj"
VARIANT_E4B_LITERT = "E4B litert-lm"
VARIANT_E4B_Q8 = "E4B Q8_0 + mmproj"

EXPECTED_IMAGING_CASE_IDS = (
    "img_radiology_cxr",
    "img_dermatology_nevus",
    "img_pathology_histology",
    "img_ophthalmology_fundus",
)

CSV_FIELDS = (
    "model_variant",
    "runtime",
    "format",
    "case_id",
    "modality",
    "status",
    "latency_s",
    "prefill_tok_s",
    "decode_tok_s",
    "peak_mem_gb",
    "mp_before",
    "mp_after",
    "output_chars",
    "reasoning_chars",
)


def _run_cmd(cmd: list[str], timeout: int = 120) -> tuple[int, str, str]:
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    return proc.returncode, proc.stdout.strip(), proc.stderr.strip()


def read_memory_pressure() -> int | None:
    rc, out, _ = _run_cmd(["memory_pressure", "-Q"], timeout=5)
    if rc == 0:
        match = re.search(r"free percentage:\s*(\d+)%", out, re.IGNORECASE)
        if match:
            return int(match.group(1))
    return None


def read_host_info() -> dict[str, Any]:
    _, cpu, _ = _run_cmd(["sysctl", "-n", "machdep.cpu.brand_string"], timeout=5)
    _, mem, _ = _run_cmd(["sysctl", "-n", "hw.memsize"], timeout=5)
    return {
        "cpu": cpu or platform.machine(),
        "os": platform.platform(),
        "unified_ram_gib": round(int(mem) / (1024**3), 1) if mem.isdigit() else None,
    }


def poll_rss_gb(pid: int) -> float | None:
    rc, out, _ = _run_cmd(["ps", "-o", "rss=", "-p", str(pid)], timeout=5)
    if rc == 0 and out.strip().isdigit():
        return round(int(out.strip()) / (1024 * 1024), 2)
    return None


def _ensure_loopback_no_proxy() -> dict[str, str]:
    """Return an env copy with loopback addresses added to NO_PROXY/no_proxy."""
    env = os.environ.copy()
    existing = env.get("NO_PROXY") or env.get("no_proxy") or ""
    parts = [p.strip() for p in existing.split(",") if p.strip()]
    for host in ("127.0.0.1", "localhost"):
        if host not in parts:
            parts.append(host)
    joined = ",".join(parts)
    env["NO_PROXY"] = joined
    env["no_proxy"] = joined
    return env


def _loopback_opener() -> urllib.request.OpenerDirector:
    """Build a urllib opener that bypasses system/shell HTTP proxies for loopback calls."""
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def ensure_imaging_cache(cases: dict[str, Any], cache_dir: Path) -> dict[str, Path]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for item in cases["imaging_cases"]:
        dest = cache_dir / item["filename"]
        if not dest.exists() or dest.stat().st_size < 1000:
            req = urllib.request.Request(item["url"], headers={"User-Agent": "MedGemmaBench/0.1"})
            dest.write_bytes(urllib.request.urlopen(req, timeout=30).read())
        paths[item["id"]] = dest
    return paths


def encode_data_url(image_path: Path) -> str:
    mime, _ = mimetypes.guess_type(str(image_path))
    mime = mime or "image/png"
    b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def build_multimodal_payload(
    model: str,
    prompt: str,
    image_data_url: str,
    *,
    system_prompt: str = CLINICAL_SYSTEM_GUARDRAIL,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    temperature: float = 0.0,
) -> dict[str, Any]:
    """Build an OpenAI-compatible chat payload honoring Gemma 4 multimodal ordering.

    Gemma 4 / MedGemma 2 requires `image_url` content blocks BEFORE `text` blocks
    in the user message, and `max_tokens >= 1024` so `<|channel>thought` reasoning
    completes before the final clinical observation.
    """
    return {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image_data_url}},
                    {"type": "text", "text": prompt},
                ],
            },
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }


def _openai_post_loopback(
    url: str, payload: dict[str, Any], timeout: float = DEFAULT_TIMEOUT_S
) -> tuple[dict[str, Any], float]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    opener = _loopback_opener()
    t0 = time.perf_counter()
    with opener.open(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return body, round(time.perf_counter() - t0, 3)


def locate_26b_artifacts(
    model_path: Path | None = None,
    mmproj_path: Path | None = None,
    repo_id: str = GGUF_26B_REPO,
) -> tuple[Path, Path]:
    """Locate or download 26B Q4_K_M GGUF and Q8_0 mmproj with HF_HUB_DISABLE_XET=1."""
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    resolved_model = (
        model_path
        if model_path is not None
        else Path(hf_hub_download(repo_id, GGUF_26B_MODEL_FILE))
    )
    resolved_mmproj = (
        mmproj_path
        if mmproj_path is not None
        else Path(hf_hub_download(repo_id, GGUF_26B_MMPROJ_FILE))
    )
    return resolved_model, resolved_mmproj


def find_latest_e4b_baseline(results_dir: Path) -> Path | None:
    """Return the most recent `bench_e4b_*.json` receipt in `results_dir`, if any."""
    candidates = sorted(results_dir.glob("bench_e4b_*.json"))
    return candidates[-1] if candidates else None


def load_e4b_imaging_baseline(baseline_path: Path) -> dict[str, Any]:
    """Load E4B imaging baseline rows (`litert-lm` and `llama-server Q8_0`) from JSON receipt."""
    raw = json.loads(baseline_path.read_text(encoding="utf-8"))
    litert_by_case: dict[str, dict[str, Any]] = {}
    llama_q8_by_case: dict[str, dict[str, Any]] = {}

    for row in raw.get("rows", []):
        case_id = row.get("case_id", "")
        if not case_id.startswith("img_"):
            continue
        runtime = row.get("runtime")
        if runtime == "litert-lm":
            litert_by_case[case_id] = dict(row)
        elif runtime == "llama-server":
            llama_q8_by_case[case_id] = dict(row)

    return {
        "source_file": baseline_path.name,
        "timestamp_utc": raw.get("timestamp_utc"),
        "host": raw.get("host", {}),
        "litert_lm": litert_by_case,
        "llama_q8": llama_q8_by_case,
    }


def bench_26b_llama_vision(
    cases: dict[str, Any],
    img_paths: dict[str, Path],
    model_path: Path,
    mmproj_path: Path,
    *,
    port: int = DEFAULT_PORT,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    startup_timeout_s: float = 180.0,
) -> list[dict[str, Any]]:
    """Start llama-server with 26B Q4_K_M + mmproj on 127.0.0.1:<port> and run 4 imaging cases."""
    rows: list[dict[str, Any]] = []
    cmd = [
        "llama-server",
        "-m",
        str(model_path),
        "--mmproj",
        str(mmproj_path),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-ngl",
        "99",
        "-c",
        "8192",
        "--jinja",
    ]
    srv = subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        env=_ensure_loopback_no_proxy(),
    )
    opener = _loopback_opener()
    peak_rss_gb: float | None = None
    try:
        base_url = f"http://127.0.0.1:{port}"
        deadline = time.perf_counter() + startup_timeout_s
        ready = False
        while time.perf_counter() < deadline:
            if srv.poll() is not None:
                break
            try:
                with opener.open(f"{base_url}/health", timeout=2.0) as resp:
                    if resp.status == 200:
                        ready = True
                        break
            except (urllib.error.URLError, OSError):
                time.sleep(1.0)

        if not ready:
            err_text = (srv.stderr.read() if srv.stderr else "").strip()
            return [
                {
                    "model_variant": VARIANT_26B,
                    "runtime": "llama-server",
                    "format": "GGUF Q4_K_M + mmproj Q8_0",
                    "case_id": "server_startup",
                    "modality": "all",
                    "status": "FAIL",
                    "latency_s": None,
                    "prefill_tok_s": None,
                    "decode_tok_s": None,
                    "peak_mem_gb": None,
                    "mp_before": read_memory_pressure(),
                    "mp_after": read_memory_pressure(),
                    "output_chars": 0,
                    "output_preview": err_text[:450] or "llama-server failed to become healthy.",
                    "reasoning_chars": 0,
                    "reasoning_preview": "",
                }
            ]

        initial_rss = poll_rss_gb(srv.pid)
        if initial_rss is not None:
            peak_rss_gb = initial_rss

        for ic in cases["imaging_cases"]:
            mp_before = read_memory_pressure()
            data_url = encode_data_url(img_paths[ic["id"]])
            payload = build_multimodal_payload(
                model=model_path.name,
                prompt=ic["prompt"],
                image_data_url=data_url,
                max_tokens=max_tokens,
                temperature=0.0,
            )
            try:
                body, latency_s = _openai_post_loopback(
                    f"{base_url}/v1/chat/completions",
                    payload,
                    timeout=timeout_s,
                )
            except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
                mp_after = read_memory_pressure()
                rows.append(
                    {
                        "model_variant": VARIANT_26B,
                        "runtime": "llama-server",
                        "format": "GGUF Q4_K_M + mmproj Q8_0",
                        "case_id": ic["id"],
                        "modality": ic["modality"],
                        "status": "FAIL",
                        "latency_s": None,
                        "prefill_tok_s": None,
                        "decode_tok_s": None,
                        "peak_mem_gb": peak_rss_gb,
                        "mp_before": mp_before,
                        "mp_after": mp_after,
                        "output_chars": 0,
                        "output_preview": f"Request error: {exc}"[:450],
                        "reasoning_chars": 0,
                        "reasoning_preview": "",
                    }
                )
                continue

            rss_gb = poll_rss_gb(srv.pid)
            if rss_gb is not None:
                peak_rss_gb = max(peak_rss_gb or 0.0, rss_gb)
            mp_after = read_memory_pressure()

            timings = body.get("timings") or {}
            msg = body["choices"][0]["message"]
            content = (msg.get("content") or "").strip()
            reasoning = (msg.get("reasoning_content") or "").strip()

            rows.append(
                {
                    "model_variant": VARIANT_26B,
                    "runtime": "llama-server",
                    "format": "GGUF Q4_K_M + mmproj Q8_0",
                    "case_id": ic["id"],
                    "modality": ic["modality"],
                    "status": "PASS" if content else "WARN",
                    "latency_s": latency_s,
                    "prefill_tok_s": round(float(timings["prompt_per_second"]), 2)
                    if "prompt_per_second" in timings
                    else None,
                    "decode_tok_s": round(float(timings["predicted_per_second"]), 2)
                    if "predicted_per_second" in timings
                    else None,
                    "peak_mem_gb": rss_gb if rss_gb is not None else peak_rss_gb,
                    "mp_before": mp_before,
                    "mp_after": mp_after,
                    "output_chars": len(content),
                    "output_preview": content[:600],
                    "reasoning_chars": len(reasoning),
                    "reasoning_preview": reasoning[:400],
                }
            )
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=10)
        except subprocess.TimeoutExpired:
            srv.kill()

    return rows


def build_comparison_rows(
    rows_26b: list[dict[str, Any]],
    e4b_baseline: dict[str, Any] | None,
    cases: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Assemble ordered comparison rows across 26B Q4_K_M + mmproj, E4B litert-lm, and E4B Q8_0."""
    by_26b = {r["case_id"]: r for r in rows_26b}
    litert_map = (e4b_baseline or {}).get("litert_lm", {})
    llama_q8_map = (e4b_baseline or {}).get("llama_q8", {})

    if cases and cases.get("imaging_cases"):
        case_ids = [ic["id"] for ic in cases["imaging_cases"]]
    else:
        seen: list[str] = []
        for cid in list(by_26b) + list(litert_map) + list(llama_q8_map):
            if cid not in seen:
                seen.append(cid)
        case_ids = seen

    combined: list[dict[str, Any]] = []
    for cid in case_ids:
        if cid in by_26b:
            row = dict(by_26b[cid])
            row.setdefault("model_variant", VARIANT_26B)
            row.setdefault("reasoning_chars", len(row.get("reasoning_preview") or ""))
            combined.append(row)
        if cid in litert_map:
            row = dict(litert_map[cid])
            row["model_variant"] = VARIANT_E4B_LITERT
            row.setdefault("reasoning_chars", 0)
            row.setdefault("reasoning_preview", "")
            combined.append(row)
        if cid in llama_q8_map:
            row = dict(llama_q8_map[cid])
            row["model_variant"] = VARIANT_E4B_Q8
            row.setdefault("reasoning_chars", 0)
            row.setdefault("reasoning_preview", "")
            combined.append(row)

    # Preserve non-imaging diagnostic rows (e.g., server_startup FAIL) if present
    for r in rows_26b:
        if r["case_id"] not in case_ids:
            row = dict(r)
            row.setdefault("model_variant", VARIANT_26B)
            row.setdefault("reasoning_chars", len(row.get("reasoning_preview") or ""))
            combined.append(row)

    return combined


def _fmt_metric(val: Any) -> str:
    return "—" if val is None else str(val)


def _fmt_mp(before: int | None, after: int | None) -> str:
    if before is None and after is None:
        return "—"
    return f"{_fmt_metric(before)}% → {_fmt_metric(after)}%"


def _clean_excerpt(text: str | None) -> str:
    if not text:
        return "_No output recorded._"
    cleaned = text.strip()
    return cleaned if cleaned else "_No output recorded._"


def render_comparison_markdown(
    report: dict[str, Any],
    cases: dict[str, Any] | None = None,
) -> str:
    """Render side-by-side Markdown report comparing 26B Q4_K_M + mmproj vs E4B baselines."""
    host = report.get("host") or {}
    baseline = report.get("e4b_baseline") or {}
    rows_26b = report.get("rows_26b", [])
    comparison_rows = report.get("comparison_rows") or build_comparison_rows(
        rows_26b, baseline, cases
    )

    by_26b = {r["case_id"]: r for r in rows_26b}
    litert_map = baseline.get("litert_lm", {})
    llama_q8_map = baseline.get("llama_q8", {})

    case_meta: dict[str, dict[str, Any]] = {}
    if cases and cases.get("imaging_cases"):
        case_meta = {ic["id"]: ic for ic in cases["imaging_cases"]}
        case_ids = [ic["id"] for ic in cases["imaging_cases"]]
    else:
        case_ids = []
        for cid in list(by_26b) + list(litert_map) + list(llama_q8_map):
            if cid.startswith("img_") and cid not in case_ids:
                case_ids.append(cid)

    title = (
        "# MedGemma 2 26B-A4B MoE + `mmproj` vs. E4B — Medical Imaging Comparison "
        "(`medgemma-a51.3`)"
    )
    host_line = (
        f"- **Host:** `{host.get('cpu', 'unknown')}` · "
        f"`{host.get('unified_ram_gib', 'n/a')} GiB` unified RAM · `{host.get('os', 'unknown')}`"
    )
    artifacts = report.get("artifacts") or {}
    artifact_line = (
        f"- **26B Vision Stack:** `{artifacts.get('model_file', GGUF_26B_MODEL_FILE)}` + "
        f"`{artifacts.get('mmproj_file', GGUF_26B_MMPROJ_FILE)}` via `llama-server` "
        f"(`--jinja --mmproj`, `max_tokens={artifacts.get('max_tokens', DEFAULT_MAX_TOKENS)}`)"
    )
    baseline_src = baseline.get("source_file") or "none"
    baseline_ts = baseline.get("timestamp_utc") or "n/a"
    baseline_line = f"- **E4B Baseline Receipt:** `{baseline_src}` (UTC `{baseline_ts}`)"
    safety_line = (
        "- **Clinical Safety & Provenance (HAI-DEF):** Publicly licensed (CC0 / CC BY-SA 4.0) "
        "de-identified educational imaging fixtures only. Zero real PHI. Non-diagnostic "
        "benchmark — clinician-in-the-loop (HITL) verification is required for all outputs."
    )

    lines = [
        title,
        "",
        f"- **Timestamp (UTC):** `{report.get('timestamp_utc', 'n/a')}`",
        host_line,
        artifact_line,
        baseline_line,
        safety_line,
        "",
        "## Side-by-Side Performance & Memory Comparison",
        "",
        (
            "| Case | Modality | Variant | Runtime | Status | Latency (s) | "
            "Prefill (`tok/s`) | Decode (`tok/s`) | Peak RAM (GB) | Mem Free (`before → after`) |"
        ),
        "| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for r in comparison_rows:
        lines.append(
            f"| `{r['case_id']}` | {r['modality']} | **{r['model_variant']}** | "
            f"`{r['runtime']}` | **{r['status']}** | {_fmt_metric(r.get('latency_s'))} | "
            f"{_fmt_metric(r.get('prefill_tok_s'))} | {_fmt_metric(r.get('decode_tok_s'))} | "
            f"{_fmt_metric(r.get('peak_mem_gb'))} | "
            f"{_fmt_mp(r.get('mp_before'), r.get('mp_after'))} |"
        )

    lines.extend(["", "## Side-by-Side Clinical Finding Excerpts", ""])

    for cid in case_ids:
        meta = case_meta.get(cid, {})
        modality = (
            meta.get("modality")
            or (by_26b.get(cid) or {}).get("modality")
            or (llama_q8_map.get(cid) or {}).get("modality")
            or "imaging"
        )
        license_str = meta.get("license", "open-licensed")
        prompt_str = meta.get("prompt", "")

        lines.append(f"### `{cid}` ({modality} · {license_str})")
        lines.append("")
        if prompt_str:
            lines.append(f"> **Prompt:** {prompt_str}")
            lines.append("")

        r26 = by_26b.get(cid)
        r_lite = litert_map.get(cid)
        r_q8 = llama_q8_map.get(cid)

        lines.append(f"#### {VARIANT_26B} (`llama-server`)")
        lines.append("")
        lines.append(_clean_excerpt(r26.get("output_preview") if r26 else None))
        if r26 and r26.get("reasoning_preview"):
            lines.append("")
            lines.append(f"> **Reasoning preview:** {r26['reasoning_preview'].strip()}")
        lines.append("")

        lines.append(f"#### {VARIANT_E4B_LITERT} (`4/8-bit .litertlm`)")
        lines.append("")
        lines.append(_clean_excerpt(r_lite.get("output_preview") if r_lite else None))
        lines.append("")

        lines.append(f"#### {VARIANT_E4B_Q8} (`llama-server`)")
        lines.append("")
        lines.append(_clean_excerpt(r_q8.get("output_preview") if r_q8 else None))
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def write_outputs(
    report: dict[str, Any],
    out_dir: Path,
    ts: datetime,
    cases: dict[str, Any] | None = None,
) -> tuple[Path, Path, Path]:
    """Write timestamped JSON receipt, comparison CSV, and comparison Markdown report."""
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"bench_26b_vision_{ts.strftime('%Y%m%dT%H%M%SZ')}.json"
    csv_path = out_dir / "bench_26b_vision.csv"
    md_path = out_dir / "bench_26b_vision.md"

    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    comparison_rows = report.get("comparison_rows") or build_comparison_rows(
        report.get("rows_26b", []),
        report.get("e4b_baseline"),
        cases,
    )
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(CSV_FIELDS))
        writer.writeheader()
        for r in comparison_rows:
            writer.writerow({k: r.get(k) for k in CSV_FIELDS})

    md_content = render_comparison_markdown(report, cases=cases)
    md_path.write_text(md_content, encoding="utf-8")
    return json_path, csv_path, md_path


def main() -> int:
    parser = argparse.ArgumentParser(
        description="MedGemma 2 26B-A4B + mmproj vs E4B 4-modality medical imaging benchmark."
    )
    parser.add_argument(
        "--cases",
        type=Path,
        default=Path("benchmarks/cases/e4b_cases.json"),
        help="Path to benchmark cases JSON (default: benchmarks/cases/e4b_cases.json).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("benchmarks/results"),
        help="Directory for JSON/CSV/Markdown comparison receipts.",
    )
    parser.add_argument(
        "--e4b-baseline",
        type=Path,
        default=None,
        help="Optional explicit path to bench_e4b_*.json baseline (default: latest in output-dir).",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=None,
        help="Optional local path to medgemma-2-26B-A4B-it-Q4_K_M.gguf.",
    )
    parser.add_argument(
        "--mmproj-path",
        type=Path,
        default=None,
        help="Optional local path to mmproj-medgemma-2-26B-A4B-it-Q8_0.gguf.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help=f"Loopback port for llama-server (default: {DEFAULT_PORT}).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help=f"Max generation tokens per imaging case (default: {DEFAULT_MAX_TOKENS}).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT_S,
        help=f"Per-request HTTP timeout in seconds (default: {DEFAULT_TIMEOUT_S}).",
    )
    args = parser.parse_args()

    console = Console()
    cases = json.loads(args.cases.read_text(encoding="utf-8"))
    img_paths = ensure_imaging_cache(cases, Path("benchmarks/cases/.cache"))

    baseline_path = args.e4b_baseline or find_latest_e4b_baseline(args.output_dir)
    e4b_baseline = load_e4b_imaging_baseline(baseline_path) if baseline_path else None
    if baseline_path:
        console.print(f"[cyan]Loaded E4B baseline receipt:[/cyan] {baseline_path}")
    else:
        console.print("[yellow]No bench_e4b_*.json baseline found; rendering 26B only.[/yellow]")

    console.print(
        "[cyan]Locating 26B Q4_K_M GGUF + mmproj Q8_0 (HF_HUB_DISABLE_XET=1)...[/cyan]"
    )
    model_path, mmproj_path = locate_26b_artifacts(
        model_path=args.model_path,
        mmproj_path=args.mmproj_path,
    )

    console.print(
        f"[cyan]Running 4 medical imaging cases on llama-server (127.0.0.1:{args.port})...[/cyan]"
    )
    rows_26b = bench_26b_llama_vision(
        cases,
        img_paths,
        model_path,
        mmproj_path,
        port=args.port,
        max_tokens=args.max_tokens,
        timeout_s=args.timeout,
    )

    ts = datetime.now(timezone.utc)
    comparison_rows = build_comparison_rows(rows_26b, e4b_baseline, cases)
    report: dict[str, Any] = {
        "timestamp_utc": ts.isoformat(),
        "host": read_host_info(),
        "artifacts": {
            "repo": GGUF_26B_REPO,
            "model_file": model_path.name,
            "mmproj_file": mmproj_path.name,
            "port": args.port,
            "max_tokens": args.max_tokens,
        },
        "e4b_baseline": e4b_baseline,
        "rows_26b": rows_26b,
        "comparison_rows": comparison_rows,
    }
    json_path, csv_path, md_path = write_outputs(report, args.output_dir, ts, cases=cases)

    table = Table(title="MedGemma 2 26B-A4B + mmproj vs E4B — Medical Imaging Comparison")
    for col in ("Case", "Variant", "Status", "Latency (s)", "Prefill", "Decode", "RAM (GB)"):
        table.add_column(col)
    for r in comparison_rows:
        table.add_row(
            r["case_id"],
            r["model_variant"],
            r["status"],
            _fmt_metric(r.get("latency_s")),
            _fmt_metric(r.get("prefill_tok_s")),
            _fmt_metric(r.get("decode_tok_s")),
            _fmt_metric(r.get("peak_mem_gb")),
        )
    console.print(table)
    console.print(f"[bold green]Saved:[/bold green] {json_path}, {csv_path}, {md_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
