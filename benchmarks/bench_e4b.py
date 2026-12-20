#!/usr/bin/env python3
"""MedGemma 2 E4B local Apple Silicon benchmark harness (medgemma-9u4.2).

Compares MedGemma 2 E4B across text-only clinical prompts and 4 medical imaging
modalities (radiology, dermatology, pathology, ophthalmology) across:
1. LiteRT-LM (medgemma-2-e4b-it.litertlm, 4/8-bit mixed)
2. llama-server (GGUF Q8_0 + mmproj Q8_0, OpenAI-compatible multimodal)
3. mlx-lm (nativ-community/medgemma-2-E4B-it-8bit, text-only Apple Silicon MLX)
4. LocalMgr (http://127.0.0.1:4891/v1 reverse proxy, if running with an E4B model)

Saves reproducible JSON, CSV, and Markdown receipts under benchmarks/results/.
"""

from __future__ import annotations

import argparse
import base64
import csv
import json
import mimetypes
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

from huggingface_hub import hf_hub_download, snapshot_download
from rich.console import Console
from rich.table import Table

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks._host_metrics import (  # noqa: E402
    effective_peak_mem_gb,
    format_runtime_versions,
    poll_process_memory_gb,
    probe_runtime_versions,
)
from workflows.client import CLINICAL_SYSTEM_GUARDRAIL  # noqa: E402

GGUF_REPO = "ggml-org/medgemma-2-E4B-it-GGUF"
GGUF_MODEL_FILE = "medgemma-2-E4B-it-Q8_0.gguf"
GGUF_MMPROJ_FILE = "mmproj-medgemma-2-E4B-it-Q8_0.gguf"
MLX_E4B_REPO = "nativ-community/medgemma-2-E4B-it-8bit"
LITERT_MODEL_ID = "medgemma-2-e4b-it"
LOCALMGR_BASE = "http://127.0.0.1:4891/v1"
DEFAULT_VISION_MAX_TOKENS = 3072
_LOOPBACK_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _run_cmd(cmd: list[str], timeout: int = 120) -> tuple[int, str, str]:
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    return proc.returncode, proc.stdout.strip(), proc.stderr.strip()


def read_memory_pressure() -> int | None:
    rc, out, _ = _run_cmd(["memory_pressure", "-Q"], timeout=5)
    if rc == 0:
        m = re.search(r"free percentage:\s*(\d+)%", out, re.IGNORECASE)
        if m:
            return int(m.group(1))
    return None


def read_host_info() -> dict[str, Any]:
    _, cpu, _ = _run_cmd(["sysctl", "-n", "machdep.cpu.brand_string"], timeout=5)
    _, mem, _ = _run_cmd(["sysctl", "-n", "hw.memsize"], timeout=5)
    return {
        "cpu": cpu or platform.machine(),
        "os": platform.platform(),
        "unified_ram_gib": round(int(mem) / (1024**3), 1) if mem.isdigit() else None,
    }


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


def build_litert_vision_payload(
    *,
    model_id: str,
    data_url: str,
    prompt: str,
    max_tokens: int = DEFAULT_VISION_MAX_TOKENS,
) -> dict[str, Any]:
    """Build an OpenAI-compatible multimodal payload (Gemma 4 order: image_url before text).

    Uses max_tokens >= 3072 by default because multimodal + <|channel>thought reasoning
    consumed ~2,032 output tokens on a 4.1 MB PA CXR in Caduceus live field tests.
    """
    return {
        "model": model_id,
        "messages": [
            {"role": "system", "content": CLINICAL_SYSTEM_GUARDRAIL},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_url}},
                    {"type": "text", "text": prompt},
                ],
            },
        ],
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }


def classify_completion_status(content: str, finish_reason: str | None) -> str:
    """Return PASS for non-empty complete output, WARN if empty or truncated at max_tokens."""
    if not content.strip():
        return "WARN"
    if finish_reason == "length":
        return "WARN"
    return "PASS"


def _openai_post(url: str, payload: dict[str, Any], timeout: float = 180.0) -> tuple[dict, float]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with _LOOPBACK_OPENER.open(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return body, round(time.perf_counter() - t0, 3)


def bench_litert(
    cases: dict[str, Any],
    img_paths: dict[str, Path],
    port: int = 9389,
    max_tokens: int = 2048,
    vision_max_tokens: int = DEFAULT_VISION_MAX_TOKENS,
    vision_mode: str = "both",
) -> list[dict[str, Any]]:
    """Benchmark LiteRT-LM across `litert-lm serve` (text + OpenAI image_url) and CLI vision."""
    rows: list[dict[str, Any]] = []

    # 1. Warm `litert-lm serve` for text cases and OpenAI `image_url` multimodal cases
    srv = subprocess.Popen(
        ["litert-lm", "serve", "--host", "127.0.0.1", "--port", str(port)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        base_url = f"http://127.0.0.1:{port}/v1"
        ready = False
        for _ in range(30):
            if srv.poll() is not None:
                break
            try:
                with _LOOPBACK_OPENER.open(f"{base_url}/models", timeout=2.0) as r:
                    if r.status == 200:
                        ready = True
                        break
            except (urllib.error.URLError, OSError):
                time.sleep(0.5)

        if ready:
            for tc in cases["text_cases"]:
                mp_before = read_memory_pressure()
                body, latency_s = _openai_post(
                    f"{base_url}/chat/completions",
                    {
                        "model": LITERT_MODEL_ID,
                        "messages": [
                            {"role": "system", "content": CLINICAL_SYSTEM_GUARDRAIL},
                            {"role": "user", "content": tc["prompt"]},
                        ],
                        "temperature": 0.0,
                        "max_tokens": max_tokens,
                    },
                )
                mem = poll_process_memory_gb(srv.pid)
                mp_after = read_memory_pressure()
                choice = body["choices"][0]
                content = (choice["message"].get("content") or "").strip()
                finish_reason = choice.get("finish_reason")
                usage = body.get("usage") or {}
                comp_toks = usage.get("completion_tokens")
                decode_tps = (
                    round(comp_toks / latency_s, 2) if (comp_toks and latency_s > 0) else None
                )
                rows.append(
                    {
                        "runtime": "litert-lm",
                        "format": "4/8-bit .litertlm (serve)",
                        "case_id": tc["id"],
                        "modality": "text",
                        "status": classify_completion_status(content, finish_reason),
                        "finish_reason": finish_reason,
                        "completion_tokens": comp_toks,
                        "latency_s": latency_s,
                        "prefill_tok_s": None,
                        "decode_tok_s": decode_tps,
                        "peak_mem_gb": effective_peak_mem_gb(
                            mem["rss_gb"], mem["peak_footprint_gb"]
                        ),
                        "peak_rss_gb": mem["rss_gb"],
                        "peak_footprint_gb": mem["peak_footprint_gb"],
                        "mp_before": mp_before,
                        "mp_after": mp_after,
                        "output_chars": len(content),
                        "output_preview": content[:450],
                    }
                )

            if vision_mode in {"both", "serve"}:
                for ic in cases["imaging_cases"]:
                    mp_before = read_memory_pressure()
                    data_url = encode_data_url(img_paths[ic["id"]])
                    payload = build_litert_vision_payload(
                        model_id=LITERT_MODEL_ID,
                        data_url=data_url,
                        prompt=ic["prompt"],
                        max_tokens=vision_max_tokens,
                    )
                    try:
                        body, latency_s = _openai_post(
                            f"{base_url}/chat/completions",
                            payload,
                            timeout=180.0,
                        )
                        mem = poll_process_memory_gb(srv.pid)
                        mp_after = read_memory_pressure()
                        choice = body["choices"][0]
                        content = (choice["message"].get("content") or "").strip()
                        finish_reason = choice.get("finish_reason")
                        usage = body.get("usage") or {}
                        comp_toks = usage.get("completion_tokens")
                        decode_tps = (
                            round(comp_toks / latency_s, 2)
                            if (comp_toks and latency_s > 0)
                            else None
                        )
                        rows.append(
                            {
                                "runtime": "litert-lm-serve",
                                "format": "4/8-bit .litertlm (OpenAI image_url)",
                                "case_id": ic["id"],
                                "modality": ic["modality"],
                                "status": classify_completion_status(content, finish_reason),
                                "finish_reason": finish_reason,
                                "completion_tokens": comp_toks,
                                "latency_s": latency_s,
                                "prefill_tok_s": None,
                                "decode_tok_s": decode_tps,
                                "peak_mem_gb": effective_peak_mem_gb(
                                    mem["rss_gb"], mem["peak_footprint_gb"]
                                ),
                                "peak_rss_gb": mem["rss_gb"],
                                "peak_footprint_gb": mem["peak_footprint_gb"],
                                "mp_before": mp_before,
                                "mp_after": mp_after,
                                "output_chars": len(content),
                                "output_preview": content[:450],
                            }
                        )
                    except (urllib.error.URLError, TimeoutError, OSError, KeyError) as exc:
                        mp_after = read_memory_pressure()
                        rows.append(
                            {
                                "runtime": "litert-lm-serve",
                                "format": "4/8-bit .litertlm (OpenAI image_url)",
                                "case_id": ic["id"],
                                "modality": ic["modality"],
                                "status": "FAIL",
                                "finish_reason": None,
                                "completion_tokens": None,
                                "latency_s": None,
                                "prefill_tok_s": None,
                                "decode_tok_s": None,
                                "peak_mem_gb": None,
                                "mp_before": mp_before,
                                "mp_after": mp_after,
                                "output_chars": 0,
                                "output_preview": str(exc)[:300],
                            }
                        )
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=10)
        except subprocess.TimeoutExpired:
            srv.kill()

    # 2. Imaging cases via cold CLI `litert-lm run --backend=gpu --vision-backend=gpu --attachment`
    if vision_mode in {"both", "cli"}:
        for ic in cases["imaging_cases"]:
            mp_before = read_memory_pressure()
            t0 = time.perf_counter()
            rc, out, err = _run_cmd(
                [
                    "litert-lm",
                    "run",
                    LITERT_MODEL_ID,
                    "--backend=gpu",
                    "--vision-backend=gpu",
                    "--attachment",
                    str(img_paths[ic["id"]]),
                    "--temperature=0.0",
                    "--prompt",
                    ic["prompt"],
                ],
                timeout=120,
            )
            latency_s = round(time.perf_counter() - t0, 3)
            mp_after = read_memory_pressure()
            content = out.strip()
            rows.append(
                {
                    "runtime": "litert-lm-cli",
                    "format": "4/8-bit .litertlm (CLI --attachment)",
                    "case_id": ic["id"],
                    "modality": ic["modality"],
                    "status": "PASS" if (rc == 0 and content) else "FAIL",
                    "latency_s": latency_s,
                    "prefill_tok_s": None,
                    "decode_tok_s": None,
                    "peak_mem_gb": None,
                    "mp_before": mp_before,
                    "mp_after": mp_after,
                    "output_chars": len(content),
                    "output_preview": content[:450] if content else err[:300],
                }
            )

    return rows


def bench_llama_server(
    cases: dict[str, Any],
    img_paths: dict[str, Path],
    model_path: Path,
    mmproj_path: Path,
    port: int = 8092,
    max_tokens: int = 2048,
) -> list[dict[str, Any]]:
    """Benchmark llama-server (GGUF Q8_0 + mmproj Q8_0) across text & imaging."""
    rows: list[dict[str, Any]] = []
    srv = subprocess.Popen(
        [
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
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        base_url = f"http://127.0.0.1:{port}"
        ready = False
        for _ in range(90):
            if srv.poll() is not None:
                break
            try:
                with urllib.request.urlopen(f"{base_url}/health", timeout=2.0) as r:
                    if r.status == 200:
                        ready = True
                        break
            except (urllib.error.URLError, OSError):
                time.sleep(1.0)

        if not ready:
            return [
                {
                    "runtime": "llama-server",
                    "format": "GGUF Q8_0 + mmproj",
                    "case_id": "server_startup",
                    "modality": "all",
                    "status": "FAIL",
                    "latency_s": None,
                    "prefill_tok_s": None,
                    "decode_tok_s": None,
                    "peak_mem_gb": None,
                    "mp_before": None,
                    "mp_after": None,
                    "output_chars": 0,
                    "output_preview": (srv.stderr.read() if srv.stderr else "")[:300],
                }
            ]

        # Text cases
        for tc in cases["text_cases"]:
            mp_before = read_memory_pressure()
            body, latency_s = _openai_post(
                f"{base_url}/v1/chat/completions",
                {
                    "model": GGUF_MODEL_FILE,
                    "messages": [
                        {"role": "system", "content": CLINICAL_SYSTEM_GUARDRAIL},
                        {"role": "user", "content": tc["prompt"]},
                    ],
                    "temperature": 0.0,
                    "max_tokens": max_tokens,
                },
            )
            mem = poll_process_memory_gb(srv.pid)
            mp_after = read_memory_pressure()
            timings = body.get("timings", {})
            msg = body["choices"][0]["message"]
            content = (msg.get("content") or "").strip()
            rows.append(
                {
                    "runtime": "llama-server",
                    "format": "GGUF Q8_0 + mmproj",
                    "case_id": tc["id"],
                    "modality": "text",
                    "status": "PASS" if content else "WARN",
                    "latency_s": latency_s,
                    "prefill_tok_s": round(float(timings["prompt_per_second"]), 2)
                    if "prompt_per_second" in timings
                    else None,
                    "decode_tok_s": round(float(timings["predicted_per_second"]), 2)
                    if "predicted_per_second" in timings
                    else None,
                    "peak_mem_gb": effective_peak_mem_gb(mem["rss_gb"], mem["peak_footprint_gb"]),
                    "peak_rss_gb": mem["rss_gb"],
                    "peak_footprint_gb": mem["peak_footprint_gb"],
                    "mp_before": mp_before,
                    "mp_after": mp_after,
                    "output_chars": len(content),
                    "output_preview": content[:450],
                }
            )

        # Imaging cases (Gemma 4 modality order: image BEFORE text)
        for ic in cases["imaging_cases"]:
            mp_before = read_memory_pressure()
            data_url = encode_data_url(img_paths[ic["id"]])
            body, latency_s = _openai_post(
                f"{base_url}/v1/chat/completions",
                {
                    "model": GGUF_MODEL_FILE,
                    "messages": [
                        {"role": "system", "content": CLINICAL_SYSTEM_GUARDRAIL},
                        {
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": data_url}},
                                {"type": "text", "text": ic["prompt"]},
                            ],
                        },
                    ],
                    "temperature": 0.0,
                    "max_tokens": max_tokens,
                },
            )
            mem = poll_process_memory_gb(srv.pid)
            mp_after = read_memory_pressure()
            timings = body.get("timings", {})
            msg = body["choices"][0]["message"]
            content = (msg.get("content") or "").strip()
            rows.append(
                {
                    "runtime": "llama-server",
                    "format": "GGUF Q8_0 + mmproj",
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
                    "peak_mem_gb": effective_peak_mem_gb(mem["rss_gb"], mem["peak_footprint_gb"]),
                    "peak_rss_gb": mem["rss_gb"],
                    "peak_footprint_gb": mem["peak_footprint_gb"],
                    "mp_before": mp_before,
                    "mp_after": mp_after,
                    "output_chars": len(content),
                    "output_preview": content[:450],
                }
            )
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=10)
        except subprocess.TimeoutExpired:
            srv.kill()

    return rows


def bench_mlx_lm(cases: dict[str, Any], max_tokens: int = 2048) -> list[dict[str, Any]]:
    """Benchmark mlx-lm (8-bit MLX) on text cases; record text-only scope for imaging."""
    rows: list[dict[str, Any]] = []
    for tc in cases["text_cases"]:
        mp_before = read_memory_pressure()
        t0 = time.perf_counter()
        rc, out, err = _run_cmd(
            [
                "mlx_lm.generate",
                "--model",
                MLX_E4B_REPO,
                "--system-prompt",
                CLINICAL_SYSTEM_GUARDRAIL,
                "--prompt",
                tc["prompt"],
                "--max-tokens",
                str(max_tokens),
                "--temp",
                "0.0",
            ],
            timeout=180,
        )
        latency_s = round(time.perf_counter() - t0, 3)
        mp_after = read_memory_pressure()
        combined = f"{out}\n{err}"

        p_m = re.search(r"Prompt:\s*(\d+)\s*tokens,\s*([\d.]+)\s*tokens-per-sec", combined)
        g_m = re.search(r"Generation:\s*(\d+)\s*tokens,\s*([\d.]+)\s*tokens-per-sec", combined)
        m_m = re.search(r"Peak memory:\s*([\d.]+)\s*GB", combined)

        rows.append(
            {
                "runtime": "mlx-lm",
                "format": "MLX 8-bit",
                "case_id": tc["id"],
                "modality": "text",
                "status": "PASS" if (rc == 0 and g_m) else "FAIL",
                "latency_s": latency_s,
                "prefill_tok_s": round(float(p_m.group(2)), 2) if p_m else None,
                "decode_tok_s": round(float(g_m.group(2)), 2) if g_m else None,
                "peak_mem_gb": round(float(m_m.group(1)), 2) if m_m else None,
                "mp_before": mp_before,
                "mp_after": mp_after,
                "output_chars": len(out),
                "output_preview": out[:450] if out else err[:300],
            }
        )

    rows.append(
        {
            "runtime": "mlx-lm",
            "format": "MLX 8-bit",
            "case_id": "imaging_all",
            "modality": "imaging",
            "status": "SKIP",
            "latency_s": None,
            "prefill_tok_s": None,
            "decode_tok_s": None,
            "peak_mem_gb": None,
            "mp_before": None,
            "mp_after": None,
            "output_chars": 0,
            "output_preview": "mlx-lm is text-only; multimodal MLX requires mlx-vlm.",
        }
    )
    return rows


def bench_localmgr(cases: dict[str, Any], max_tokens: int = 2048) -> list[dict[str, Any]]:
    """Probe LocalMgr gateway (:4891); benchmark if an E4B model is active, else record status."""
    try:
        with urllib.request.urlopen(f"{LOCALMGR_BASE}/models", timeout=2.0) as resp:
            models_data = json.loads(resp.read().decode("utf-8"))
        model_ids = [m["id"] for m in models_data.get("data", [])]
    except (urllib.error.URLError, TimeoutError, OSError):
        return [
            {
                "runtime": "LocalMgr",
                "format": "Proxy (:4891)",
                "case_id": "gateway_probe",
                "modality": "all",
                "status": "SKIP",
                "latency_s": None,
                "prefill_tok_s": None,
                "decode_tok_s": None,
                "peak_mem_gb": None,
                "mp_before": None,
                "mp_after": None,
                "output_chars": 0,
                "output_preview": (
                    "LocalMgr gateway not running on :4891; proxies llama-server / "
                    "mlx_lm.server / litert-lm with zero-copy memory protection."
                ),
            }
        ]

    e4b_id = next((m for m in model_ids if "medgemma" in m.lower() and "e4b" in m.lower()), None)
    if not e4b_id:
        return [
            {
                "runtime": "LocalMgr",
                "format": "Proxy (:4891)",
                "case_id": "gateway_probe",
                "modality": "all",
                "status": "SKIP",
                "latency_s": None,
                "prefill_tok_s": None,
                "decode_tok_s": None,
                "peak_mem_gb": None,
                "mp_before": None,
                "mp_after": None,
                "output_chars": 0,
                "output_preview": f"Gateway active; no MedGemma E4B loaded (models: {model_ids}).",
            }
        ]

    tc = cases["text_cases"][0]
    mp_before = read_memory_pressure()
    body, latency_s = _openai_post(
        f"{LOCALMGR_BASE}/chat/completions",
        {
            "model": e4b_id,
            "messages": [
                {"role": "system", "content": CLINICAL_SYSTEM_GUARDRAIL},
                {"role": "user", "content": tc["prompt"]},
            ],
            "temperature": 0.0,
            "max_tokens": max_tokens,
        },
    )
    mp_after = read_memory_pressure()
    content = (body["choices"][0]["message"].get("content") or "").strip()
    return [
        {
            "runtime": "LocalMgr",
            "format": f"Proxy ({e4b_id})",
            "case_id": tc["id"],
            "modality": "text",
            "status": "PASS" if content else "WARN",
            "latency_s": latency_s,
            "prefill_tok_s": None,
            "decode_tok_s": None,
            "peak_mem_gb": None,
            "mp_before": mp_before,
            "mp_after": mp_after,
            "output_chars": len(content),
            "output_preview": content[:450],
        }
    ]


def write_outputs(report: dict[str, Any], out_dir: Path, ts: datetime) -> tuple[Path, Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"bench_e4b_{ts.strftime('%Y%m%dT%H%M%SZ')}.json"
    csv_path = out_dir / "bench_e4b.csv"
    md_path = out_dir / "bench_e4b.md"

    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    csv_fields = [
        "runtime",
        "format",
        "case_id",
        "modality",
        "status",
        "latency_s",
        "prefill_tok_s",
        "decode_tok_s",
        "peak_mem_gb",
        "peak_footprint_gb",
        "mp_before",
        "mp_after",
        "output_chars",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=csv_fields)
        writer.writeheader()
        for r in report["rows"]:
            writer.writerow({k: r.get(k) for k in csv_fields})

    host = report["host"]
    runtime_versions = report.get("runtime_versions") or {}
    title = (
        "# MedGemma 2 E4B — Local Apple Silicon Text & Medical Imaging Benchmark (`medgemma-9u4.2`)"
    )
    host_line = (
        f"- **Host:** `{host['cpu']}` · `{host['unified_ram_gib']} GiB` "
        f"unified RAM · `{host['os']}`"
    )
    versions_line = f"- **Runtimes:** {format_runtime_versions(runtime_versions)}"
    safety_line = (
        "- **Safety & Provenance:** Synthetic clinical text prompts + publicly licensed "
        "(CC0 / CC BY-SA 4.0) de-identified imaging fixtures. Zero real PHI. "
        "Non-diagnostic benchmark only."
    )
    hdr = (
        "| Runtime | Format | Case | Modality | Status | Latency (s) | "
        "Prefill (`tok/s`) | Decode (`tok/s`) | Peak RAM (GB) |"
    )
    md_lines = [
        title,
        "",
        f"- **Timestamp (UTC):** `{report['timestamp_utc']}`",
        host_line,
        versions_line,
        safety_line,
        "",
        "## Benchmark Results",
        "",
        hdr,
        "| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in report["rows"]:
        md_lines.append(
            f"| **{r['runtime']}** | `{r['format']}` | `{r['case_id']}` | {r['modality']} | "
            f"**{r['status']}** | {r['latency_s'] if r['latency_s'] is not None else '—'} | "
            f"{r['prefill_tok_s'] if r['prefill_tok_s'] is not None else '—'} | "
            f"{r['decode_tok_s'] if r['decode_tok_s'] is not None else '—'} | "
            f"{r['peak_mem_gb'] if r['peak_mem_gb'] is not None else '—'} |"
        )
    md_lines.append("")
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return json_path, csv_path, md_path


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MedGemma 2 E4B local multimodal benchmark.")
    parser.add_argument(
        "--cases",
        type=Path,
        default=Path("benchmarks/cases/e4b_cases.json"),
        help="Path to benchmark cases JSON.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("benchmarks/results"),
        help="Directory for JSON/CSV/Markdown results.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=2048,
        help="Max generation tokens for text cases (default: 2048).",
    )
    parser.add_argument(
        "--vision-max-tokens",
        type=int,
        default=DEFAULT_VISION_MAX_TOKENS,
        help=(
            "Max generation tokens for multimodal OpenAI image_url requests "
            f"(default: {DEFAULT_VISION_MAX_TOKENS}; prevents <|channel>thought truncation)."
        ),
    )
    parser.add_argument(
        "--litert-vision-mode",
        choices=["both", "serve", "cli"],
        default="both",
        help="LiteRT-LM imaging benchmark path: both (default), serve (OpenAI image_url), or cli.",
    )
    parser.add_argument("--skip-litert", action="store_true", help="Skip LiteRT-LM benchmark.")
    parser.add_argument("--skip-llama", action="store_true", help="Skip llama-server benchmark.")
    parser.add_argument("--skip-mlx", action="store_true", help="Skip mlx-lm benchmark.")
    parser.add_argument("--skip-localmgr", action="store_true", help="Skip LocalMgr gateway probe.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    console = Console()
    cases = json.loads(args.cases.read_text(encoding="utf-8"))
    img_paths: dict[str, Path] = {}
    if not args.skip_litert or not args.skip_llama:
        img_paths = ensure_imaging_cache(cases, Path("benchmarks/cases/.cache"))

    rows: list[dict[str, Any]] = []
    if not args.skip_litert:
        console.print(
            "[cyan]1/4 Benchmarking LiteRT-LM (text + OpenAI image_url & CLI imaging)...[/cyan]"
        )
        rows.extend(
            bench_litert(
                cases,
                img_paths,
                max_tokens=args.max_tokens,
                vision_max_tokens=args.vision_max_tokens,
                vision_mode=args.litert_vision_mode,
            )
        )

    if not args.skip_llama:
        console.print(
            "[cyan]2/4 Benchmarking llama-server Q8_0 + mmproj (text + 4 imaging)...[/cyan]"
        )
        gguf_model = Path(hf_hub_download(GGUF_REPO, GGUF_MODEL_FILE))
        gguf_mmproj = Path(hf_hub_download(GGUF_REPO, GGUF_MMPROJ_FILE))
        rows.extend(
            bench_llama_server(
                cases, img_paths, gguf_model, gguf_mmproj, max_tokens=args.max_tokens
            )
        )

    if not args.skip_mlx:
        console.print("[cyan]3/4 Benchmarking mlx-lm 8-bit (text)...[/cyan]")
        snapshot_download(MLX_E4B_REPO)
        rows.extend(bench_mlx_lm(cases, max_tokens=args.max_tokens))

    if not args.skip_localmgr:
        console.print("[cyan]4/4 Probing LocalMgr gateway (:4891)...[/cyan]")
        rows.extend(bench_localmgr(cases, max_tokens=args.max_tokens))

    ts = datetime.now(timezone.utc)
    report = {
        "timestamp_utc": ts.isoformat(),
        "host": read_host_info(),
        "runtime_versions": probe_runtime_versions(),
        "rows": rows,
    }
    json_path, csv_path, md_path = write_outputs(report, args.output_dir, ts)

    table = Table(title="MedGemma 2 E4B Local Benchmark Summary")
    for col in ("Runtime", "Case", "Modality", "Status", "Latency (s)", "Prefill", "Decode", "RAM"):
        table.add_column(col)
    for r in rows:
        table.add_row(
            r["runtime"],
            r["case_id"],
            r["modality"],
            r["status"],
            str(r["latency_s"] or "—"),
            str(r["prefill_tok_s"] or "—"),
            str(r["decode_tok_s"] or "—"),
            str(r["peak_mem_gb"] or "—"),
        )
    console.print(table)
    console.print(f"[bold green]Saved:[/bold green] {json_path}, {csv_path}, {md_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
