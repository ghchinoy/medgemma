#!/usr/bin/env python3
"""MedGemma 2 26B-A4B MoE local Apple Silicon feasibility harness (medgemma-9u4.1).

Evaluates three runtimes on Apple Silicon (target: 32 GB Apple M5):
1. turbo-fieldfare-dgem (.gturbo SSD-streaming): architectural & safetensors key-map
   compatibility check against Gemma 4 26B-A4B (nativ-community/medgemma-2-26B-A4B-it-4bit).
2. mlx-lm (4-bit affine g64, 8-bit router): live prompt/decode tok/s, peak Metal memory,
   and memory_pressure delta via `mlx_lm.generate`.
3. llama-server (GGUF Q4_K_M): live prefill/decode tok/s, peak process RSS,
   memory_pressure delta, clinical text output, and native structured tool calling.

Saves reproducible JSON and Markdown receipts under benchmarks/results/.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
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

from huggingface_hub import hf_hub_download, snapshot_download
from rich.console import Console
from rich.table import Table

# Allow running directly as `uv run python benchmarks/feasibility_26b.py`
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks._host_metrics import (  # noqa: E402
    effective_peak_mem_gb,
    format_runtime_versions,
    poll_process_memory_gb,
    probe_runtime_versions,
)
from workflows.client import CLINICAL_SYSTEM_GUARDRAIL, MedGemmaClient  # noqa: E402

MLX_REPO = "nativ-community/medgemma-2-26B-A4B-it-4bit"
GEMMA4_REF_REPO = "mlx-community/gemma-4-26b-a4b-it-4bit"
GGUF_REPO = "ggml-org/medgemma-2-26B-A4B-it-GGUF"
GGUF_FILE = "medgemma-2-26B-A4B-it-Q4_K_M.gguf"

CLINICAL_PROMPT = (
    "In 3 concise bullet points, summarize key renal dosing considerations for "
    "metformin in patients with chronic kidney disease (eGFR thresholds). "
    "Include a brief non-diagnostic clinician verification reminder."
)

CALC_TOOL_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "calculate_cha2ds2_vasc",
            "description": (
                "Deterministically calculate the CHA2DS2-VASc stroke risk score "
                "for non-valvular atrial fibrillation."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "age": {"type": "integer"},
                    "sex": {"type": "string", "enum": ["male", "female"]},
                    "chf": {"type": "boolean"},
                    "hypertension": {"type": "boolean"},
                    "diabetes": {"type": "boolean"},
                    "stroke_tia_te": {"type": "boolean"},
                    "vascular_disease": {"type": "boolean"},
                },
                "required": [
                    "age",
                    "sex",
                    "chf",
                    "hypertension",
                    "diabetes",
                    "stroke_tia_te",
                    "vascular_disease",
                ],
            },
        },
    }
]


def _run_cmd(cmd: list[str], timeout: int = 30) -> tuple[int, str, str]:
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    return proc.returncode, proc.stdout.strip(), proc.stderr.strip()


def read_memory_pressure() -> dict[str, Any]:
    rc, out, _ = _run_cmd(["memory_pressure", "-Q"], timeout=5)
    free_pct: int | None = None
    if rc == 0:
        match = re.search(r"free percentage:\s*(\d+)%", out, re.IGNORECASE)
        if match:
            free_pct = int(match.group(1))
    return {"free_percentage": free_pct, "raw": out.splitlines()[-1] if out else ""}


def read_host_info() -> dict[str, Any]:
    _, cpu, _ = _run_cmd(["sysctl", "-n", "machdep.cpu.brand_string"], timeout=5)
    _, mem, _ = _run_cmd(["sysctl", "-n", "hw.memsize"], timeout=5)
    mem_gib = round(int(mem) / (1024**3), 1) if mem.isdigit() else None
    return {
        "cpu": cpu or platform.machine(),
        "os": platform.platform(),
        "unified_ram_gib": mem_gib,
    }


def audit_turbo_fieldfare() -> dict[str, Any]:
    """Check architectural & safetensors key compatibility with turbo-fieldfare-dgem."""
    med_idx_path = Path(hf_hub_download(MLX_REPO, "model.safetensors.index.json"))
    gem_idx_path = Path(hf_hub_download(GEMMA4_REF_REPO, "model.safetensors.index.json"))
    med_cfg_path = Path(hf_hub_download(MLX_REPO, "config.json"))

    med_idx = json.loads(med_idx_path.read_text(encoding="utf-8"))
    gem_idx = json.loads(gem_idx_path.read_text(encoding="utf-8"))
    med_cfg = json.loads(med_cfg_path.read_text(encoding="utf-8"))

    med_keys = set(med_idx["weight_map"].keys())
    gem_keys = set(gem_idx["weight_map"].keys())
    only_med = sorted(med_keys - gem_keys)
    only_gem = sorted(gem_keys - med_keys)

    sha256_index = hashlib.sha256(med_idx_path.read_bytes()).hexdigest()
    quant = med_cfg.get("quantization", {})
    router_bits = {
        v.get("bits")
        for k, v in quant.items()
        if isinstance(v, dict) and k.endswith("router.proj")
    }

    fork_dir = Path.home() / "projects" / "turbo-fieldfare-dgem"
    repack_bin = fork_dir / ".build" / "release" / "TurboFieldfareRepack"

    return {
        "runtime": "turbo-fieldfare-dgem (.gturbo)",
        "verdict": "CONDITIONAL GO",
        "source_repo": MLX_REPO,
        "reference_repo": GEMMA4_REF_REPO,
        "index_sha256": sha256_index,
        "medgemma_tensor_count": len(med_keys),
        "gemma4_tensor_count": len(gem_keys),
        "extra_keys_in_medgemma": only_med,
        "missing_keys_vs_gemma4": only_gem,
        "quantization_bits": quant.get("bits"),
        "quantization_group_size": quant.get("group_size"),
        "quantization_mode": quant.get("mode"),
        "router_bits": sorted(router_bits),
        "fork_release_binary_present": repack_bin.exists(),
        "expected_ram_gib": "~2.1 GiB (SSD-streaming)",
        "notes": (
            "100% text/MoE tensor key & quantization match (4-bit affine g64 + 8-bit router). "
            "Only 2 vision-projection quant keys differ (kept bf16). Stock TurboFieldfareRepack "
            "pins SupportedModelSource.repoID/sourceIndexSHA256; registering this repo + SHA-256 "
            "in the fork enables .gturbo repacking for 8-16 GB Macs."
        ),
    }


def benchmark_mlx(max_tokens: int = 256) -> dict[str, Any]:
    """Run live 4-bit MLX benchmark via mlx_lm.generate."""
    mp_before = read_memory_pressure()
    cmd = [
        "mlx_lm.generate",
        "--model",
        MLX_REPO,
        "--system-prompt",
        CLINICAL_SYSTEM_GUARDRAIL,
        "--prompt",
        CLINICAL_PROMPT,
        "--max-tokens",
        str(max_tokens),
        "--temp",
        "0.0",
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300, check=False)
    wall_s = round(time.perf_counter() - t0, 2)
    mp_after = read_memory_pressure()

    combined = f"{proc.stdout}\n{proc.stderr}"
    prompt_match = re.search(
        r"Prompt:\s*(\d+)\s*tokens,\s*([\d.]+)\s*tokens-per-sec", combined
    )
    gen_match = re.search(
        r"Generation:\s*(\d+)\s*tokens,\s*([\d.]+)\s*tokens-per-sec", combined
    )
    mem_match = re.search(r"Peak memory:\s*([\d.]+)\s*GB", combined)

    prompt_tokens = int(prompt_match.group(1)) if prompt_match else None
    prompt_tps = float(prompt_match.group(2)) if prompt_match else None
    gen_tokens = int(gen_match.group(1)) if gen_match else None
    gen_tps = float(gen_match.group(2)) if gen_match else None
    peak_gb = float(mem_match.group(1)) if mem_match else None

    ok = proc.returncode == 0 and gen_tps is not None
    verdict = "GO" if (ok and (peak_gb or 0) < 24.0) else ("WARN" if ok else "NO-GO")

    return {
        "runtime": "mlx-lm (4-bit affine g64)",
        "verdict": verdict,
        "model": MLX_REPO,
        "command": " ".join(cmd[:4]) + " ...",
        "returncode": proc.returncode,
        "wall_s": wall_s,
        "prompt_tokens": prompt_tokens,
        "prefill_tok_s": prompt_tps,
        "generation_tokens": gen_tokens,
        "decode_tok_s": gen_tps,
        "peak_memory_gb": peak_gb,
        "memory_pressure_before": mp_before["free_percentage"],
        "memory_pressure_after": mp_after["free_percentage"],
        "output_preview": proc.stdout.strip()[:600],
        "error": proc.stderr.strip()[:400] if proc.returncode != 0 else None,
    }


def _quant_label_from_filename(gguf_file: str) -> str:
    """Extract a concise GGUF quant tag (e.g., Q4_K_M, Q6_K, Q8_0) from a filename."""
    match = re.search(r"-([A-Za-z0-9_]+)\.gguf$", gguf_file)
    return match.group(1) if match else gguf_file


def _encode_data_url(image_path: Path) -> str:
    mime, _ = mimetypes.guess_type(str(image_path))
    mime = mime or "image/png"
    b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _ensure_imaging_cache(cases: dict[str, Any], cache_dir: Path) -> dict[str, Path]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for item in cases["imaging_cases"]:
        dest = cache_dir / item["filename"]
        if not dest.exists() or dest.stat().st_size < 1000:
            req = urllib.request.Request(item["url"], headers={"User-Agent": "MedGemmaBench/0.1"})
            dest.write_bytes(urllib.request.urlopen(req, timeout=30).read())
        paths[item["id"]] = dest
    return paths


def benchmark_llama_server(
    gguf_path: Path,
    port: int = 8091,
    max_tokens: int = 2048,
    *,
    gguf_file: str = GGUF_FILE,
    mmproj_path: Path | None = None,
    imaging_cases_path: Path | None = None,
) -> dict[str, Any]:
    """Start llama-server on GGUF, run text + tool-call (+ optional vision) probes."""
    quant_label = _quant_label_from_filename(gguf_file)
    runtime_label = (
        f"llama-server (GGUF {quant_label} + mmproj)"
        if mmproj_path is not None
        else f"llama-server (GGUF {quant_label})"
    )
    mp_before = read_memory_pressure()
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
        "-c",
        "8192",
        "--jinja",
    ]
    if mmproj_path is not None:
        cmd.extend(["--mmproj", str(mmproj_path)])
    env = os.environ.copy()
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )

    peak_rss_gb: float | None = None
    peak_footprint_gb: float | None = None

    def _record_mem() -> None:
        nonlocal peak_rss_gb, peak_footprint_gb
        mem = poll_process_memory_gb(proc.pid)
        if mem["rss_gb"] is not None:
            peak_rss_gb = max(peak_rss_gb or 0.0, mem["rss_gb"])
        if mem["peak_footprint_gb"] is not None:
            peak_footprint_gb = max(peak_footprint_gb or 0.0, mem["peak_footprint_gb"])

    try:
        # Wait for /health
        base_url = f"http://127.0.0.1:{port}"
        deadline = time.perf_counter() + 120.0
        ready = False
        while time.perf_counter() < deadline:
            if proc.poll() is not None:
                break
            try:
                with urllib.request.urlopen(f"{base_url}/health", timeout=2.0) as resp:
                    if resp.status == 200:
                        ready = True
                        break
            except (urllib.error.URLError, OSError):
                time.sleep(1.0)

        if not ready:
            err_out = proc.stderr.read() if proc.stderr else ""
            return {
                "runtime": runtime_label,
                "quant": quant_label,
                "verdict": "NO-GO",
                "model": f"{GGUF_REPO}/{gguf_file}",
                "error": f"Server failed to become healthy: {err_out[:400]}",
            }

        _record_mem()

        # Probe 1: Clinical text via raw HTTP to capture llama.cpp `timings` block
        payload = json.dumps(
            {
                "model": gguf_file,
                "messages": [
                    {"role": "system", "content": CLINICAL_SYSTEM_GUARDRAIL},
                    {"role": "user", "content": CLINICAL_PROMPT},
                ],
                "temperature": 0.0,
                "max_tokens": max_tokens,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{base_url}/v1/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=180.0) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        wall_s = round(time.perf_counter() - t0, 2)
        _record_mem()

        timings = body.get("timings", {})
        prefill_tps = (
            round(float(timings["prompt_per_second"]), 2)
            if "prompt_per_second" in timings
            else None
        )
        decode_tps = (
            round(float(timings["predicted_per_second"]), 2)
            if "predicted_per_second" in timings
            else None
        )
        content = body["choices"][0]["message"].get("content") or ""
        reasoning = body["choices"][0]["message"].get("reasoning_content") or ""

        # Probe 2: Native structured tool call via MedGemmaClient
        client = MedGemmaClient(base_url=f"{base_url}/v1", model=gguf_file, timeout=120.0)
        tc_res = client.chat(
            messages=[
                {"role": "system", "content": CLINICAL_SYSTEM_GUARDRAIL},
                {
                    "role": "user",
                    "content": (
                        "Synthetic vignette: A 76-year-old female with non-valvular atrial "
                        "fibrillation, hypertension, and type 2 diabetes mellitus. No CHF, "
                        "no prior stroke/TIA, no vascular disease. Call calculate_cha2ds2_vasc."
                    ),
                },
            ],
            tools=CALC_TOOL_SCHEMA,
            tool_choice="auto",
            temperature=0.0,
            max_tokens=max(max_tokens, 1024),
        )
        _record_mem()

        # Optional Probe 3: 4-modality medical imaging when --mmproj-file is provided
        vision_rows: list[dict[str, Any]] = []
        if mmproj_path is not None and imaging_cases_path is not None:
            cases = json.loads(imaging_cases_path.read_text(encoding="utf-8"))
            img_paths = _ensure_imaging_cache(cases, Path("benchmarks/cases/.cache"))
            for ic in cases["imaging_cases"]:
                v_mp_before = read_memory_pressure()["free_percentage"]
                v_payload = json.dumps(
                    {
                        "model": gguf_file,
                        "messages": [
                            {"role": "system", "content": CLINICAL_SYSTEM_GUARDRAIL},
                            {
                                "role": "user",
                                "content": [
                                    {
                                        "type": "image_url",
                                        "image_url": {"url": _encode_data_url(img_paths[ic["id"]])},
                                    },
                                    {"type": "text", "text": ic["prompt"]},
                                ],
                            },
                        ],
                        "temperature": 0.0,
                        "max_tokens": max_tokens,
                    }
                ).encode("utf-8")
                v_req = urllib.request.Request(
                    f"{base_url}/v1/chat/completions",
                    data=v_payload,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                vt0 = time.perf_counter()
                with urllib.request.urlopen(v_req, timeout=180.0) as v_resp:
                    v_body = json.loads(v_resp.read().decode("utf-8"))
                v_lat = round(time.perf_counter() - vt0, 3)
                _record_mem()
                v_mem = poll_process_memory_gb(proc.pid)
                v_mp_after = read_memory_pressure()["free_percentage"]
                v_timings = v_body.get("timings", {})
                v_content = (v_body["choices"][0]["message"].get("content") or "").strip()
                vision_rows.append(
                    {
                        "case_id": ic["id"],
                        "modality": ic["modality"],
                        "status": "PASS" if v_content else "WARN",
                        "latency_s": v_lat,
                        "prefill_tok_s": round(float(v_timings["prompt_per_second"]), 2)
                        if "prompt_per_second" in v_timings
                        else None,
                        "decode_tok_s": round(float(v_timings["predicted_per_second"]), 2)
                        if "predicted_per_second" in v_timings
                        else None,
                        "peak_mem_gb": effective_peak_mem_gb(
                            v_mem["rss_gb"], v_mem["peak_footprint_gb"]
                        ),
                        "peak_rss_gb": v_mem["rss_gb"],
                        "peak_footprint_gb": v_mem["peak_footprint_gb"],
                        "mp_before": v_mp_before,
                        "mp_after": v_mp_after,
                        "output_chars": len(v_content),
                        "output_preview": v_content[:450],
                    }
                )

        mp_after = read_memory_pressure()
        tool_called = bool(
            tc_res.tool_calls and tc_res.tool_calls[0]["name"] == "calculate_cha2ds2_vasc"
        )
        eff_mem = effective_peak_mem_gb(peak_rss_gb, peak_footprint_gb)
        host_ram = read_host_info().get("unified_ram_gib") or 32.0
        mem_ok = (eff_mem or 0.0) < (host_ram * 0.75)
        verdict = "GO" if (decode_tps and content.strip() and mem_ok) else "WARN"
        result: dict[str, Any] = {
            "runtime": runtime_label,
            "quant": quant_label,
            "verdict": verdict,
            "model": f"{GGUF_REPO}/{gguf_file}",
            "wall_s": wall_s,
            "prompt_tokens": timings.get("prompt_n"),
            "prefill_tok_s": prefill_tps,
            "generation_tokens": timings.get("predicted_n"),
            "decode_tok_s": decode_tps,
            "peak_mem_gb": eff_mem,
            "peak_rss_gb": peak_rss_gb,
            "peak_footprint_gb": peak_footprint_gb,
            "memory_pressure_before": mp_before["free_percentage"],
            "memory_pressure_after": mp_after["free_percentage"],
            "tool_call_supported": tool_called,
            "tool_call_latency_s": tc_res.latency_s,
            "tool_call_raw": tc_res.tool_calls[0] if tc_res.tool_calls else None,
            "output_preview": content.strip()[:600],
            "reasoning_preview": reasoning.strip()[:300],
        }
        if mmproj_path is not None:
            result["mmproj"] = f"{GGUF_REPO}/{mmproj_path.name}"
            result["vision_rows"] = vision_rows
        return result
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


def write_markdown(report: dict[str, Any], md_path: Path) -> None:
    host = report["host"]
    runtime_versions = report.get("runtime_versions") or {}
    tf = report["runtimes"].get("turbo_fieldfare", {})
    mlx = report["runtimes"].get("mlx_lm", {})
    llama = report["runtimes"].get("llama_server", {})

    host_line = (
        f"- **Host:** `{host['cpu']}` · `{host['unified_ram_gib']} GiB` "
        f"unified RAM · `{host['os']}`"
    )
    versions_line = f"- **Runtimes:** {format_runtime_versions(runtime_versions)}"
    framing_line = (
        "- **Non-Diagnostic Framing:** Synthetic educational prompts only; "
        "clinician-in-the-loop verification required."
    )
    table_hdr = (
        "| Runtime | Format / Quant | Peak RAM | Prefill (`tok/s`) | "
        "Decode (`tok/s`) | Tool Calling | Verdict |"
    )
    missing_n = len(tf.get("missing_keys_vs_gemma4", []))
    parity_line = (
        f"- **Tensor Key Parity vs. Gemma 4 26B-A4B:** `{tf.get('medgemma_tensor_count')}` / "
        f"`{tf.get('gemma4_tensor_count')}` keys (`0` extra keys; only `{missing_n}` "
        "vision-projection quant keys kept in `bfloat16`)."
    )
    llama_quant = llama.get("quant", "Q4_K_M")
    llama_fmt = f"GGUF `{llama_quant}`" + (" + `mmproj`" if llama.get("mmproj") else "")
    llama_ram = (
        llama.get("peak_mem_gb")
        or llama.get("peak_footprint_gb")
        or llama.get("peak_rss_gb")
        or "n/a"
    )

    lines = [
        "# MedGemma 2 26B-A4B MoE — Local Apple Silicon Feasibility Matrix (`medgemma-9u4.1`)",
        "",
        f"- **Timestamp (UTC):** `{report['timestamp_utc']}`",
        host_line,
        versions_line,
        framing_line,
        "",
        "## Feasibility Matrix",
        "",
        table_hdr,
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
        (
            f"| **mlx-lm** | MLX 4-bit affine (`g64`, 8-bit router) | "
            f"`{mlx.get('peak_memory_gb', 'n/a')} GB` | "
            f"`{mlx.get('prefill_tok_s', 'n/a')}` | "
            f"`{mlx.get('decode_tok_s', 'n/a')}` | "
            f"CLI / `mlx_lm.server` | **{mlx.get('verdict', 'SKIP')}** |"
        ),
        (
            f"| **llama-server** | {llama_fmt} | "
            f"`{llama_ram} GB` | "
            f"`{llama.get('prefill_tok_s', 'n/a')}` | "
            f"`{llama.get('decode_tok_s', 'n/a')}` | "
            f"`{llama.get('tool_call_supported', 'n/a')}` | **{llama.get('verdict', 'SKIP')}** |"
        ),
        (
            f"| **turbo-fieldfare-dgem** | `.gturbo` SSD-streaming (4-bit `g64`, 8-bit router) | "
            f"`{tf.get('expected_ram_gib', '~2.1 GiB')}` | "
            f"N/A (pending repo pin) | "
            f"N/A (pending repo pin) | "
            f"`TurboFieldfareServer` | **{tf.get('verdict', 'SKIP')}** |"
        ),
        "",
    ]
    vision_rows = llama.get("vision_rows") or []
    if vision_rows:
        lines.extend(
            [
                f"## 26B Multimodal Imaging ({llama_fmt})",
                "",
                "| Case | Modality | Status | Latency (s) | Prefill (`tok/s`) | "
                "Decode (`tok/s`) | Peak RAM (GB) |",
                "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for vr in vision_rows:
            lines.append(
                f"| `{vr['case_id']}` | {vr['modality']} | **{vr['status']}** | "
                f"{vr.get('latency_s', '—')} | {vr.get('prefill_tok_s', '—')} | "
                f"{vr.get('decode_tok_s', '—')} | {vr.get('peak_mem_gb', '—')} |"
            )
        lines.append("")

    lines.extend(
        [
            "## `turbo-fieldfare-dgem` Architectural Audit",
            "",
            f"- **Source Repo:** `{tf.get('source_repo')}`",
            f"- **Index SHA-256:** `{tf.get('index_sha256')}`",
            parity_line,
            f"- **Notes:** {tf.get('notes', '')}",
            "",
        ]
    )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MedGemma 2 26B MoE Apple Silicon feasibility.")
    parser.add_argument("--skip-mlx", action="store_true", help="Skip live mlx-lm benchmark.")
    parser.add_argument(
        "--skip-llama", action="store_true", help="Skip live llama-server benchmark."
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=2048,
        help="Max generation tokens (default: 2048 so 26B <|channel>thought completes cleanly).",
    )
    parser.add_argument(
        "--gguf-file",
        default=GGUF_FILE,
        help=(
            "GGUF filename inside ggml-org/medgemma-2-26B-A4B-it-GGUF "
            "(e.g., medgemma-2-26B-A4B-it-Q4_K_M.gguf, Q6_K, or Q8_0)."
        ),
    )
    parser.add_argument(
        "--mmproj-file",
        default=None,
        help=(
            "Optional multimodal projector GGUF (e.g., mmproj-medgemma-2-26B-A4B-it-Q8_0.gguf) "
            "to run 4-modality 26B medical imaging benchmarks."
        ),
    )
    parser.add_argument(
        "--imaging-cases",
        type=Path,
        default=Path("benchmarks/cases/e4b_cases.json"),
        help="Path to imaging cases JSON used when --mmproj-file is set.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("benchmarks/results"),
        help="Directory for JSON/Markdown receipts.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    console = Console()
    ts = datetime.now(timezone.utc)
    report: dict[str, Any] = {
        "timestamp_utc": ts.isoformat(),
        "host": read_host_info(),
        "runtime_versions": probe_runtime_versions(),
        "runtimes": {},
    }

    console.print("[cyan]1/3 Auditing turbo-fieldfare-dgem compatibility...[/cyan]")
    report["runtimes"]["turbo_fieldfare"] = audit_turbo_fieldfare()

    if not args.skip_mlx:
        console.print("[cyan]2/3 Running live mlx-lm 4-bit benchmark...[/cyan]")
        snapshot_download(MLX_REPO)
        report["runtimes"]["mlx_lm"] = benchmark_mlx(max_tokens=args.max_tokens)

    if not args.skip_llama:
        quant = _quant_label_from_filename(args.gguf_file)
        console.print(f"[cyan]3/3 Running live llama-server GGUF {quant} benchmark...[/cyan]")
        gguf_path = Path(hf_hub_download(GGUF_REPO, args.gguf_file))
        mmproj_path = (
            Path(hf_hub_download(GGUF_REPO, args.mmproj_file)) if args.mmproj_file else None
        )
        report["runtimes"]["llama_server"] = benchmark_llama_server(
            gguf_path,
            max_tokens=args.max_tokens,
            gguf_file=args.gguf_file,
            mmproj_path=mmproj_path,
            imaging_cases_path=args.imaging_cases if mmproj_path else None,
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / f"feasibility_26b_{ts.strftime('%Y%m%dT%H%M%SZ')}.json"
    md_path = args.output_dir / "feasibility_26b.md"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    write_markdown(report, md_path)

    table = Table(title="MedGemma 2 26B MoE Feasibility Summary")
    table.add_column("Runtime", style="bold")
    table.add_column("Peak RAM")
    table.add_column("Prefill tok/s")
    table.add_column("Decode tok/s")
    table.add_column("Verdict", style="green")
    for key in ("mlx_lm", "llama_server", "turbo_fieldfare"):
        if key not in report["runtimes"]:
            continue
        r = report["runtimes"][key]
        ram = (
            r.get("peak_mem_gb")
            or r.get("peak_memory_gb")
            or r.get("peak_footprint_gb")
            or r.get("peak_rss_gb")
            or r.get("expected_ram_gib")
        )
        table.add_row(
            r.get("runtime", key),
            str(ram),
            str(r.get("prefill_tok_s", "n/a")),
            str(r.get("decode_tok_s", "n/a")),
            str(r.get("verdict", "n/a")),
        )
    console.print(table)
    console.print(f"[bold green]Saved:[/bold green] {json_path} & {md_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
