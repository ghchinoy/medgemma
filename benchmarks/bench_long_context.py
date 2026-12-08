#!/usr/bin/env python3
"""MedGemma 2 long-context EHR prefill & TTFT scaling benchmark (medgemma-a51.2).

Deterministically generates synthetic, zero-PHI longitudinal EHR/FHIR clinical notes
at three target token tiers (~100, ~2,000, and ~4,000 tokens), all ending with the
exact same concise clinical handoff question so prefill scales while decode output
stays bounded.

Measures per (runtime, tier) sequentially on Apple Silicon (never running two
servers concurrently):
- Approximate and runtime-reported prompt tokens
- Streaming Time-to-First-Token (TTFT, seconds) via OpenAI SSE (loopback proxy bypass)
- Prefill throughput (tok/s) and decode throughput (tok/s)
- Peak RAM / RSS (GB) and macOS `memory_pressure -Q` before/after free percentage
- Execution status (PASS / WARN / FAIL / SKIP)

Saves reproducible JSON, CSV, and Markdown receipts under `benchmarks/results/`.
All synthetic records contain zero real PHI and preserve HAI-DEF non-diagnostic
clinician-in-the-loop framing.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from huggingface_hub import hf_hub_download
from rich.console import Console
from rich.table import Table

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from workflows.client import CLINICAL_SYSTEM_GUARDRAIL  # noqa: E402

SUPPORTED_RUNTIMES: tuple[str, ...] = (
    "mlx-lm",
    "llama-26b",
    "llama-e4b",
    "litert-e4b",
    "turbo-fieldfare",
)

TIER_TARGETS: dict[str, int] = {
    "short": 100,
    "medium": 2000,
    "long": 4000,
}

MLX_26B_REPO = "nativ-community/medgemma-2-26B-A4B-it-4bit"
GGUF_26B_REPO = "ggml-org/medgemma-2-26B-A4B-it-GGUF"
GGUF_26B_FILE = "medgemma-2-26B-A4B-it-Q4_K_M.gguf"
GGUF_E4B_REPO = "ggml-org/medgemma-2-E4B-it-GGUF"
GGUF_E4B_FILE = "medgemma-2-E4B-it-Q8_0.gguf"
LITERT_E4B_MODEL_ID = "medgemma-2-e4b-it"

HANDOFF_QUESTION = (
    "Clinical Handoff Question (Non-Diagnostic; Clinician Verification Required):\n"
    "Summarize in 4 concise bullets (<120 words): active risks, renal/lab trends, "
    "medications to verify with the attending clinician, and priority follow-ups."
)

CSV_FIELDS: tuple[str, ...] = (
    "runtime",
    "model",
    "tier",
    "target_tokens",
    "approx_prompt_tokens",
    "prompt_tokens",
    "completion_tokens",
    "ttft_s",
    "total_latency_s",
    "prefill_tok_s",
    "decode_tok_s",
    "peak_ram_gb",
    "memory_pressure_before",
    "memory_pressure_after",
    "status",
    "notes",
)


@dataclass(frozen=True)
class SyntheticEHRPrompt:
    """Deterministic, zero-PHI synthetic longitudinal EHR prompt for a token tier."""

    tier: str
    target_tokens: int
    approx_tokens: int
    char_count: int
    word_count: int
    sha256: str
    handoff_question: str
    prompt: str


def estimate_tokens(text: str) -> int:
    """Estimate BPE/SentencePiece token count offline (~4 chars/token)."""
    if not text:
        return 0
    return max(1, round(len(text) / 4.0))


def _build_encounter_block(index: int) -> str:
    """Build a deterministic, zero-PHI longitudinal FHIR/EHR encounter block."""
    # Deterministic chronological schedule from 2024-01 through 2026-10
    year = 2024 + (index // 12)
    month = (index % 12) + 1
    day = 5 + ((index * 7) % 20)
    date_str = f"{year:04d}-{month:02d}-{day:02d}"

    settings = (
        "Outpatient Internal Medicine Follow-Up",
        "Nephrology Consultative Clinic",
        "Cardiology Heart Failure Clinic",
        "Clinical Pharmacy Anticoagulation & Med Reconciliation",
        "Endocrinology Glycemic Management Visit",
        "Urgent Care Volume Assessment",
    )
    setting = settings[index % len(settings)]

    # Deterministic gradual clinical trajectory (CKD stage 3a -> 3b, HFpEF, T2DM)
    egfr = max(29, 54 - index)
    creatinine = round(1.22 + index * 0.04, 2)
    potassium = round(4.3 + ((index % 5) * 0.15), 2)
    hba1c = round(7.9 - min(index, 12) * 0.06 + (0.1 if index % 4 == 0 else 0.0), 1)
    sbp = 132 + ((index * 3) % 18)
    dbp = 76 + ((index * 2) % 10)
    hr = 68 + ((index * 5) % 16)
    weight_kg = round(84.0 + ((index % 6) * 0.6), 1)
    nt_probnp = 420 + (index * 45)
    uacr = 110 + (index * 14)

    med_notes = (
        "Continued empagliflozin 10 mg PO daily; reviewed sick-day hold rules.",
        "Held lisinopril increase pending repeat basic metabolic panel in 14 days.",
        "Verified apixaban 5 mg PO BID dosing against age, weight, and serum creatinine.",
        "Adjusted torsemide 20 mg PO daily for mild bilateral trace pedal edema.",
        "Reviewed metformin extended-release 1000 mg PO daily given declining eGFR trend.",
        "Reinforced low-sodium diet (<2 g/day) and daily home weight log review.",
    )
    med_note = med_notes[index % len(med_notes)]

    assessments = (
        "Stable exertional dyspnea (NYHA Class II); no orthopnea or paroxysmal nocturnal dyspnea.",
        "Mildly progressive chronic kidney disease with albuminuria; monitor hyperkalemia risk.",
        "Rate-controlled non-valvular atrial fibrillation; no bleeding or thromboembolic events.",
        "Type 2 diabetes mellitus near individualized glycemic target without hypoglycemia.",
        "Borderline systolic hypertension on home cuff log; orthostatic vitals negative.",
        "Transient mild volume overload responsive to oral loop diuretic titration.",
    )
    assessment = assessments[index % len(assessments)]

    return (
        f"## Encounter {index + 1:02d} — {date_str} ({setting})\n"
        f"FHIR-Resource: Encounter/SYN-ENC-{index + 1:04d} | "
        f"Author: Clinician-Synthetic-{(index % 4) + 1}\n"
        f"- Vitals: BP {sbp}/{dbp} mmHg, HR {hr} bpm, SpO2 97% RA, Weight {weight_kg} kg.\n"
        f"- Observations (LOINC-style): eGFR {egfr} mL/min/1.73m2, Creatinine {creatinine} mg/dL, "
        f"Potassium {potassium} mmol/L, HbA1c {hba1c}%, NT-proBNP {nt_probnp} pg/mL, "
        f"Urine ACR {uacr} mg/g.\n"
        f"- Clinical Assessment: {assessment}\n"
        f"- MedicationRequest / Plan: {med_note} Scheduled routine follow-up lab panel.\n"
    )


def generate_synthetic_ehr_prompt(tier: str) -> SyntheticEHRPrompt:
    """Deterministically generate a zero-PHI synthetic EHR prompt for a token tier.

    Supported tiers:
    - ``short``:  ~100 tokens
    - ``medium``: ~2,000 tokens
    - ``long``:   ~4,000 tokens

    Each tier starts with a distinct tier banner (preventing unintended KV-cache
    prefix reuse across tiers) and ends with the exact same ``HANDOFF_QUESTION``.
    """
    if tier not in TIER_TARGETS:
        raise ValueError(f"Unsupported tier {tier!r}; choose from {sorted(TIER_TARGETS)}")

    target = TIER_TARGETS[tier]
    if tier == "short":
        body = (
            f"[SYNTHETIC-EHR | TIER: {tier} | ZERO-PHI]\n"
            "Case SYNTHETIC-0042 (72yo, CKD 3b, HFpEF, AFib, T2DM): "
            "eGFR 34, Cr 1.98, K+ 4.9, HbA1c 7.4%; "
            "metformin XR 1000mg, apixaban 5mg BID, lisinopril 20mg, torsemide 20mg.\n"
        )
        prompt = f"{body}\n{HANDOFF_QUESTION}"
    else:
        header = (
            f"[SYNTHETIC-EHR-BENCHMARK | TIER: {tier} | TARGET: {target} TOKENS | ZERO-PHI]\n"
            "# Synthetic Longitudinal FHIR/EHR Summary (Zero Real PHI)\n"
            "- Patient Resource: Patient/SYN-PAT-0042 (De-identified Synthetic Case #0042)\n"
            "- Demographics: 72-year-old adult, retired, non-smoker, independent ADLs.\n"
            "- Active Conditions: Chronic kidney disease stage 3a-3b (N18.3), "
            "Heart failure with preserved ejection fraction (I50.32), "
            "Non-valvular atrial fibrillation (I48.91), Type 2 diabetes mellitus (E11.65), "
            "Essential hypertension (I10).\n"
            "- Allergies: No known drug allergies (synthetic baseline).\n"
            "- Baseline Active MedicationRequest List: metformin XR 1000 mg PO daily, "
            "empagliflozin 10 mg PO daily, apixaban 5 mg PO BID, lisinopril 20 mg PO daily, "
            "metoprolol succinate 50 mg PO daily, torsemide 20 mg PO daily, "
            "atorvastatin 40 mg PO nightly.\n"
        )
        question_tokens = estimate_tokens(HANDOFF_QUESTION)
        sections = [header]
        idx = 0
        while True:
            candidate = _build_encounter_block(idx)
            current_text = "\n".join(sections) + "\n\n" + HANDOFF_QUESTION
            next_text = "\n".join(sections + [candidate]) + "\n\n" + HANDOFF_QUESTION
            cur_toks = estimate_tokens(current_text)
            next_toks = estimate_tokens(next_text)
            if cur_toks >= target - question_tokens and abs(cur_toks - target) <= abs(
                next_toks - target
            ):
                break
            sections.append(candidate)
            idx += 1
            if next_toks >= target:
                break

        prompt = "\n".join(sections) + "\n\n" + HANDOFF_QUESTION

    approx_tokens = estimate_tokens(prompt)
    digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    return SyntheticEHRPrompt(
        tier=tier,
        target_tokens=target,
        approx_tokens=approx_tokens,
        char_count=len(prompt),
        word_count=len(prompt.split()),
        sha256=digest,
        handoff_question=HANDOFF_QUESTION,
        prompt=prompt,
    )


def _run_cmd(
    cmd: list[str],
    timeout: int = 120,
    env: dict[str, str] | None = None,
) -> tuple[int, str, str]:
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
        env=env,
    )
    return proc.returncode, proc.stdout.strip(), proc.stderr.strip()


def _base_env() -> dict[str, str]:
    """Return subprocess environment with HF Xet disabled and loopback proxy bypass."""
    env = os.environ.copy()
    env["HF_HUB_DISABLE_XET"] = "1"
    existing_no_proxy = env.get("NO_PROXY", "")
    needed = ["127.0.0.1", "localhost"]
    parts = [p.strip() for p in existing_no_proxy.split(",") if p.strip()]
    for item in needed:
        if item not in parts:
            parts.append(item)
    env["NO_PROXY"] = ",".join(parts)
    env["no_proxy"] = env["NO_PROXY"]
    return env


def _loopback_opener() -> urllib.request.OpenerDirector:
    """Return a urllib opener that bypasses HTTP/HTTPS proxies for loopback servers."""
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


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


def poll_rss_gb(pid: int) -> float | None:
    rc, out, _ = _run_cmd(["ps", "-o", "rss=", "-p", str(pid)], timeout=5)
    if rc == 0 and out.strip().isdigit():
        return round(int(out.strip()) / (1024 * 1024), 2)
    return None


def _terminate_process(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)


def _wait_for_http_ready(
    urls: list[str],
    proc: subprocess.Popen[str],
    timeout_s: float = 90.0,
) -> bool:
    opener = _loopback_opener()
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        if proc.poll() is not None:
            return False
        for url in urls:
            try:
                with opener.open(url, timeout=2.0) as resp:
                    if resp.status == 200:
                        return True
            except (urllib.error.URLError, OSError, TimeoutError):
                continue
        time.sleep(0.5)
    return False


def parse_sse_stream(
    lines: Iterable[str],
    *,
    t0: float,
    clock: Any = time.perf_counter,
) -> dict[str, Any]:
    """Parse OpenAI-compatible SSE lines and capture streaming TTFT, usage, and timings."""
    ttft_s: float | None = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    usage: dict[str, Any] = {}
    timings: dict[str, Any] = {}
    chunk_count = 0

    for raw_line in lines:
        line = raw_line.strip()
        if not line or not line.startswith("data:"):
            continue
        data_str = line[5:].strip()
        if data_str == "[DONE]":
            break
        try:
            event = json.loads(data_str)
        except json.JSONDecodeError:
            continue

        chunk_count += 1
        if isinstance(event.get("usage"), dict) and event["usage"]:
            usage = event["usage"]
        if isinstance(event.get("timings"), dict) and event["timings"]:
            timings = event["timings"]

        choices = event.get("choices") or []
        if choices:
            delta = choices[0].get("delta") or {}
            text_piece = delta.get("content") or ""
            reasoning_piece = delta.get("reasoning_content") or ""
            if (text_piece or reasoning_piece) and ttft_s is None:
                ttft_s = round(max(0.0, clock() - t0), 4)
            if text_piece:
                content_parts.append(text_piece)
            if reasoning_piece:
                reasoning_parts.append(reasoning_piece)

    total_latency_s = round(max(0.0, clock() - t0), 4)
    return {
        "ttft_s": ttft_s,
        "total_latency_s": total_latency_s,
        "content": "".join(content_parts).strip(),
        "reasoning_content": "".join(reasoning_parts).strip(),
        "usage": usage,
        "timings": timings,
        "chunk_count": chunk_count,
    }


def _stream_openai_chat(
    url: str,
    model: str,
    prompt_text: str,
    max_tokens: int,
    timeout: float = 240.0,
) -> dict[str, Any]:
    """Send a streaming chat completion request to a loopback OpenAI-compatible server."""
    opener = _loopback_opener()
    base_payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": CLINICAL_SYSTEM_GUARDRAIL},
            {"role": "user", "content": prompt_text},
        ],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }

    for attempt_payload in (
        base_payload,
        {k: v for k, v in base_payload.items() if k != "stream_options"},
    ):
        data = json.dumps(attempt_payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        try:
            with opener.open(req, timeout=timeout) as resp:
                decoded_lines = (raw.decode("utf-8", errors="replace") for raw in resp)
                return parse_sse_stream(decoded_lines, t0=t0)
        except urllib.error.HTTPError as exc:
            # Retry without stream_options if server rejects unknown field with 400/422
            if exc.code in (400, 422) and "stream_options" in attempt_payload:
                continue
            raise

    raise RuntimeError("Streaming request failed unexpectedly")


def _compute_throughputs(
    *,
    approx_prompt_tokens: int,
    prompt_tokens: int | None,
    completion_tokens: int | None,
    ttft_s: float | None,
    total_latency_s: float | None,
    timings: dict[str, Any] | None = None,
) -> tuple[float | None, float | None]:
    """Compute (prefill_tok_s, decode_tok_s) from server timings or TTFT/latency."""
    t = timings or {}
    prefill_tps: float | None = None
    decode_tps: float | None = None

    if "prompt_per_second" in t and t["prompt_per_second"] is not None:
        prefill_tps = round(float(t["prompt_per_second"]), 2)
    else:
        p_toks = prompt_tokens or approx_prompt_tokens
        if p_toks and ttft_s and ttft_s > 0:
            prefill_tps = round(p_toks / ttft_s, 2)

    if "predicted_per_second" in t and t["predicted_per_second"] is not None:
        decode_tps = round(float(t["predicted_per_second"]), 2)
    elif completion_tokens and total_latency_s is not None and ttft_s is not None:
        decode_s = total_latency_s - ttft_s
        if decode_s > 0:
            decode_tps = round(completion_tokens / decode_s, 2)

    return prefill_tps, decode_tps


def parse_mlx_output(combined_output: str) -> dict[str, Any]:
    """Parse token counts, prefill/decode tok/s, and peak memory from `mlx_lm.generate`."""
    p_m = re.search(r"Prompt:\s*(\d+)\s*tokens,\s*([\d.]+)\s*tokens-per-sec", combined_output)
    g_m = re.search(r"Generation:\s*(\d+)\s*tokens,\s*([\d.]+)\s*tokens-per-sec", combined_output)
    m_m = re.search(r"Peak memory:\s*([\d.]+)\s*GB", combined_output)

    prompt_tokens = int(p_m.group(1)) if p_m else None
    prefill_tps = round(float(p_m.group(2)), 2) if p_m else None
    completion_tokens = int(g_m.group(1)) if g_m else None
    decode_tps = round(float(g_m.group(2)), 2) if g_m else None
    peak_ram_gb = round(float(m_m.group(1)), 2) if m_m else None

    ttft_s: float | None = None
    if prompt_tokens and prefill_tps and prefill_tps > 0:
        ttft_s = round(prompt_tokens / prefill_tps, 4)

    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "prefill_tok_s": prefill_tps,
        "decode_tok_s": decode_tps,
        "peak_ram_gb": peak_ram_gb,
        "ttft_s": ttft_s,
    }


def _make_row(
    *,
    runtime: str,
    model: str,
    fixture: SyntheticEHRPrompt,
    status: str,
    prompt_tokens: int | None = None,
    completion_tokens: int | None = None,
    ttft_s: float | None = None,
    total_latency_s: float | None = None,
    prefill_tok_s: float | None = None,
    decode_tok_s: float | None = None,
    peak_ram_gb: float | None = None,
    memory_pressure_before: int | None = None,
    memory_pressure_after: int | None = None,
    notes: str = "",
) -> dict[str, Any]:
    return {
        "runtime": runtime,
        "model": model,
        "tier": fixture.tier,
        "target_tokens": fixture.target_tokens,
        "approx_prompt_tokens": fixture.approx_tokens,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "ttft_s": ttft_s,
        "total_latency_s": total_latency_s,
        "prefill_tok_s": prefill_tok_s,
        "decode_tok_s": decode_tok_s,
        "peak_ram_gb": peak_ram_gb,
        "memory_pressure_before": memory_pressure_before,
        "memory_pressure_after": memory_pressure_after,
        "status": status,
        "notes": notes[:300],
    }


def bench_mlx_lm(
    fixtures: list[SyntheticEHRPrompt],
    max_tokens: int,
) -> list[dict[str, Any]]:
    """Benchmark `mlx-lm` (26B 4-bit) sequentially across prompt tiers."""
    rows: list[dict[str, Any]] = []
    if not shutil.which("mlx_lm.generate"):
        return [
            _make_row(
                runtime="mlx-lm",
                model=MLX_26B_REPO,
                fixture=fx,
                status="SKIP",
                notes="mlx_lm.generate not found on PATH.",
            )
            for fx in fixtures
        ]

    env = _base_env()
    for fx in fixtures:
        mp_before = read_memory_pressure()
        t0 = time.perf_counter()
        rc, out, err = _run_cmd(
            [
                "mlx_lm.generate",
                "--model",
                MLX_26B_REPO,
                "--system-prompt",
                CLINICAL_SYSTEM_GUARDRAIL,
                "--prompt",
                fx.prompt,
                "--max-tokens",
                str(max_tokens),
                "--temp",
                "0.0",
            ],
            timeout=300,
            env=env,
        )
        total_s = round(time.perf_counter() - t0, 4)
        mp_after = read_memory_pressure()
        parsed = parse_mlx_output(f"{out}\n{err}")
        ok = rc == 0 and parsed["decode_tok_s"] is not None
        rows.append(
            _make_row(
                runtime="mlx-lm",
                model=MLX_26B_REPO,
                fixture=fx,
                status="PASS" if ok else "FAIL",
                prompt_tokens=parsed["prompt_tokens"],
                completion_tokens=parsed["completion_tokens"],
                ttft_s=parsed["ttft_s"],
                total_latency_s=total_s,
                prefill_tok_s=parsed["prefill_tok_s"],
                decode_tok_s=parsed["decode_tok_s"],
                peak_ram_gb=parsed["peak_ram_gb"],
                memory_pressure_before=mp_before,
                memory_pressure_after=mp_after,
                notes="" if ok else (err or out or f"exit={rc}")[:300],
            )
        )
    return rows


def bench_llama_server(
    runtime_name: str,
    hf_repo: str,
    gguf_file: str,
    fixtures: list[SyntheticEHRPrompt],
    max_tokens: int,
    port: int,
) -> list[dict[str, Any]]:
    """Benchmark `llama-server` sequentially across tiers, stopping server in finally."""
    if not shutil.which("llama-server"):
        return [
            _make_row(
                runtime=runtime_name,
                model=gguf_file,
                fixture=fx,
                status="SKIP",
                notes="llama-server not found on PATH.",
            )
            for fx in fixtures
        ]

    os.environ["HF_HUB_DISABLE_XET"] = "1"
    model_path: Path | None = None
    try:
        model_path = Path(hf_hub_download(hf_repo, gguf_file, local_files_only=True))
    except Exception:
        cache_root = (
            Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
            / "hub"
            / f"models--{hf_repo.replace('/', '--')}"
            / "snapshots"
        )
        candidates = sorted(
            cache_root.glob(f"*/{gguf_file}"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if candidates:
            model_path = candidates[0]
        else:
            model_path = Path(hf_hub_download(hf_repo, gguf_file))

    env = _base_env()
    srv = subprocess.Popen(
        [
            "llama-server",
            "-m",
            str(model_path),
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
        env=env,
    )

    rows: list[dict[str, Any]] = []
    try:
        base_url = f"http://127.0.0.1:{port}"
        if not _wait_for_http_ready([f"{base_url}/health"], srv, timeout_s=120.0):
            err_msg = (srv.stderr.read() if srv.stderr else "")[:280]
            return [
                _make_row(
                    runtime=runtime_name,
                    model=gguf_file,
                    fixture=fx,
                    status="FAIL",
                    notes=f"llama-server failed to start: {err_msg}",
                )
                for fx in fixtures
            ]

        for fx in fixtures:
            mp_before = read_memory_pressure()
            peak_rss = poll_rss_gb(srv.pid)
            try:
                stream_res = _stream_openai_chat(
                    f"{base_url}/v1/chat/completions",
                    model=gguf_file,
                    prompt_text=fx.prompt,
                    max_tokens=max_tokens,
                )
                rss_after = poll_rss_gb(srv.pid)
                if rss_after is not None:
                    peak_rss = max(peak_rss or 0.0, rss_after)
                mp_after = read_memory_pressure()

                timings = stream_res["timings"]
                usage = stream_res["usage"]
                prompt_toks = timings.get("prompt_n") or usage.get("prompt_tokens")
                comp_toks = timings.get("predicted_n") or usage.get("completion_tokens")
                prefill_tps, decode_tps = _compute_throughputs(
                    approx_prompt_tokens=fx.approx_tokens,
                    prompt_tokens=prompt_toks,
                    completion_tokens=comp_toks,
                    ttft_s=stream_res["ttft_s"],
                    total_latency_s=stream_res["total_latency_s"],
                    timings=timings,
                )
                has_output = bool(stream_res["content"] or stream_res["reasoning_content"])
                rows.append(
                    _make_row(
                        runtime=runtime_name,
                        model=gguf_file,
                        fixture=fx,
                        status="PASS" if has_output else "WARN",
                        prompt_tokens=prompt_toks,
                        completion_tokens=comp_toks,
                        ttft_s=stream_res["ttft_s"],
                        total_latency_s=stream_res["total_latency_s"],
                        prefill_tok_s=prefill_tps,
                        decode_tok_s=decode_tps,
                        peak_ram_gb=peak_rss,
                        memory_pressure_before=mp_before,
                        memory_pressure_after=mp_after,
                    )
                )
            except Exception as exc:  # noqa: BLE001
                rows.append(
                    _make_row(
                        runtime=runtime_name,
                        model=gguf_file,
                        fixture=fx,
                        status="FAIL",
                        peak_ram_gb=peak_rss,
                        memory_pressure_before=mp_before,
                        memory_pressure_after=read_memory_pressure(),
                        notes=str(exc),
                    )
                )
    finally:
        _terminate_process(srv)

    return rows


def bench_litert_e4b(
    fixtures: list[SyntheticEHRPrompt],
    max_tokens: int,
    port: int = 9391,
) -> list[dict[str, Any]]:
    """Benchmark `litert-lm serve` (E4B) sequentially across tiers, stopping in finally."""
    if not shutil.which("litert-lm"):
        return [
            _make_row(
                runtime="litert-e4b",
                model=LITERT_E4B_MODEL_ID,
                fixture=fx,
                status="SKIP",
                notes="litert-lm not found on PATH.",
            )
            for fx in fixtures
        ]

    env = _base_env()
    srv = subprocess.Popen(
        ["litert-lm", "serve", "--host", "127.0.0.1", "--port", str(port)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )

    rows: list[dict[str, Any]] = []
    try:
        base_url = f"http://127.0.0.1:{port}/v1"
        if not _wait_for_http_ready([f"{base_url}/models"], srv, timeout_s=60.0):
            err_msg = (srv.stderr.read() if srv.stderr else "")[:280]
            return [
                _make_row(
                    runtime="litert-e4b",
                    model=LITERT_E4B_MODEL_ID,
                    fixture=fx,
                    status="FAIL",
                    notes=f"litert-lm serve failed to start: {err_msg}",
                )
                for fx in fixtures
            ]

        for fx in fixtures:
            mp_before = read_memory_pressure()
            peak_rss = poll_rss_gb(srv.pid)
            try:
                stream_res = _stream_openai_chat(
                    f"{base_url}/chat/completions",
                    model=LITERT_E4B_MODEL_ID,
                    prompt_text=fx.prompt,
                    max_tokens=max_tokens,
                )
                rss_after = poll_rss_gb(srv.pid)
                if rss_after is not None:
                    peak_rss = max(peak_rss or 0.0, rss_after)
                mp_after = read_memory_pressure()

                usage = stream_res["usage"]
                prompt_toks = usage.get("prompt_tokens")
                comp_toks = usage.get("completion_tokens")
                prefill_tps, decode_tps = _compute_throughputs(
                    approx_prompt_tokens=fx.approx_tokens,
                    prompt_tokens=prompt_toks,
                    completion_tokens=comp_toks,
                    ttft_s=stream_res["ttft_s"],
                    total_latency_s=stream_res["total_latency_s"],
                    timings=stream_res["timings"],
                )
                has_output = bool(stream_res["content"] or stream_res["reasoning_content"])
                rows.append(
                    _make_row(
                        runtime="litert-e4b",
                        model=LITERT_E4B_MODEL_ID,
                        fixture=fx,
                        status="PASS" if has_output else "WARN",
                        prompt_tokens=prompt_toks,
                        completion_tokens=comp_toks,
                        ttft_s=stream_res["ttft_s"],
                        total_latency_s=stream_res["total_latency_s"],
                        prefill_tok_s=prefill_tps,
                        decode_tok_s=decode_tps,
                        peak_ram_gb=peak_rss,
                        memory_pressure_before=mp_before,
                        memory_pressure_after=mp_after,
                    )
                )
            except Exception as exc:  # noqa: BLE001
                rows.append(
                    _make_row(
                        runtime="litert-e4b",
                        model=LITERT_E4B_MODEL_ID,
                        fixture=fx,
                        status="FAIL",
                        peak_ram_gb=peak_rss,
                        memory_pressure_before=mp_before,
                        memory_pressure_after=read_memory_pressure(),
                        notes=str(exc),
                    )
                )
    finally:
        _terminate_process(srv)

    return rows


def _discover_turbo_binary(binary_name: str, explicit_bin: Path | None = None) -> Path | None:
    """Locate TurboFieldfareServer or TurboFieldfareCLI without hardcoded user paths."""
    if explicit_bin is not None:
        if explicit_bin.is_file():
            return explicit_bin
        candidate = explicit_bin / binary_name
        if candidate.is_file():
            return candidate

    env_bin = os.environ.get("TURBO_FIELDFARE_BIN")
    if env_bin:
        p = Path(env_bin).expanduser()
        if p.is_file() and p.name == binary_name:
            return p
        if (p / binary_name).is_file():
            return p / binary_name

    found = shutil.which(binary_name)
    if found:
        return Path(found)

    projects_dir = Path.home() / "projects"
    if projects_dir.is_dir():
        for repo_name in ("turbo-fieldfare", "turbo-fieldfare-dgem"):
            cand = projects_dir / repo_name / ".build" / "release" / binary_name
            if cand.is_file():
                return cand
    return None


def parse_turbo_cli_output(combined_output: str) -> dict[str, Any]:
    """Parse prefill/decode tok/s, TTFT, and peak footprint from TurboFieldfareCLI output."""
    prefill_m = re.search(
        r"(?:prefill|prompt)[^\n]*?([\d.]+)\s*(?:tok/s|tokens/s|tokens-per-sec)",
        combined_output,
        re.IGNORECASE,
    )
    decode_m = re.search(
        r"(?:decode|generation)[^\n]*?([\d.]+)\s*(?:tok/s|tokens/s|tokens-per-sec)",
        combined_output,
        re.IGNORECASE,
    )
    ttft_m = re.search(
        r"(?:ttft|prefill_s|prefill time)[^\n]*?([\d.]+)\s*(ms|s)\b",
        combined_output,
        re.IGNORECASE,
    )
    mem_m = re.search(
        r"(?:peak(?: memory| footprint)?|phys(?:ical)? footprint|max rss)"
        r"[^\n]*?([\d.]+)\s*(GiB|GB|MiB|MB)",
        combined_output,
        re.IGNORECASE,
    )
    ptok_m = re.search(r"prompt[_ ]tokens?[:=\s]+(\d+)", combined_output, re.IGNORECASE)
    ctok_m = re.search(
        r"(?:generated|completion|decode)[_ ]tokens?[:=\s]+(\d+)",
        combined_output,
        re.IGNORECASE,
    )

    ttft_s: float | None = None
    if ttft_m:
        val = float(ttft_m.group(1))
        ttft_s = round(val / 1000.0 if ttft_m.group(2).lower() == "ms" else val, 4)

    peak_ram_gb: float | None = None
    if mem_m:
        val = float(mem_m.group(1))
        unit = mem_m.group(2).lower()
        peak_ram_gb = round(val / 1024.0 if unit in ("mib", "mb") else val, 2)

    return {
        "prompt_tokens": int(ptok_m.group(1)) if ptok_m else None,
        "completion_tokens": int(ctok_m.group(1)) if ctok_m else None,
        "prefill_tok_s": round(float(prefill_m.group(1)), 2) if prefill_m else None,
        "decode_tok_s": round(float(decode_m.group(1)), 2) if decode_m else None,
        "ttft_s": ttft_s,
        "peak_ram_gb": peak_ram_gb,
    }


def bench_turbo_fieldfare(
    fixtures: list[SyntheticEHRPrompt],
    max_tokens: int,
    turbo_model: Path | None,
    turbo_bin: Path | None = None,
) -> list[dict[str, Any]]:
    """Benchmark `turbo-fieldfare` (.gturbo SSD-streaming) via TurboFieldfareCLI."""
    model_path = turbo_model
    if model_path is None and os.environ.get("TURBO_FIELDFARE_MODEL"):
        model_path = Path(os.environ["TURBO_FIELDFARE_MODEL"]).expanduser()

    model_label = model_path.name if model_path else ".gturbo (unspecified)"
    if model_path is None or not model_path.exists():
        return [
            _make_row(
                runtime="turbo-fieldfare",
                model=model_label,
                fixture=fx,
                status="SKIP",
                notes="Pass --turbo-model <path-to-.gturbo> or set TURBO_FIELDFARE_MODEL.",
            )
            for fx in fixtures
        ]

    cli_bin = _discover_turbo_binary("TurboFieldfareCLI", explicit_bin=turbo_bin)
    if cli_bin is None:
        return [
            _make_row(
                runtime="turbo-fieldfare",
                model=model_label,
                fixture=fx,
                status="SKIP",
                notes="TurboFieldfareCLI binary not found on PATH or ~/projects/turbo-fieldfare*.",
            )
            for fx in fixtures
        ]

    env = _base_env()
    rows: list[dict[str, Any]] = []
    for fx in fixtures:
        mp_before = read_memory_pressure()
        t0 = time.perf_counter()
        rc, out, err = _run_cmd(
            [
                str(cli_bin),
                "--model",
                str(model_path),
                "--chat-prompt",
                fx.prompt,
                "--max-new",
                str(max_tokens),
                "--temperature",
                "0.0",
                "--early-expert-read",
                "off",
                "--expert-cache-slots",
                "16",
            ],
            timeout=360,
            env=env,
        )
        total_s = round(time.perf_counter() - t0, 4)
        mp_after = read_memory_pressure()
        parsed = parse_turbo_cli_output(f"{out}\n{err}")
        ttft_s = parsed["ttft_s"]
        if ttft_s is None and parsed["prefill_tok_s"] and parsed["prefill_tok_s"] > 0:
            p_toks = parsed["prompt_tokens"] or fx.approx_tokens
            ttft_s = round(p_toks / parsed["prefill_tok_s"], 4)

        ok = rc == 0 and bool(out.strip())
        rows.append(
            _make_row(
                runtime="turbo-fieldfare",
                model=model_label,
                fixture=fx,
                status="PASS" if ok else "FAIL",
                prompt_tokens=parsed["prompt_tokens"],
                completion_tokens=parsed["completion_tokens"],
                ttft_s=ttft_s,
                total_latency_s=total_s,
                prefill_tok_s=parsed["prefill_tok_s"],
                decode_tok_s=parsed["decode_tok_s"],
                peak_ram_gb=parsed["peak_ram_gb"],
                memory_pressure_before=mp_before,
                memory_pressure_after=mp_after,
                notes="" if ok else (err or out or f"exit={rc}")[:300],
            )
        )
    return rows


def _fmt_opt(val: Any, suffix: str = "") -> str:
    if val is None or val == "":
        return "—"
    return f"{val}{suffix}"


def render_markdown(report: dict[str, Any]) -> str:
    """Render the long-context TTFT scaling comparison report as Markdown."""
    host = report.get("host", {})
    fixtures = report.get("fixtures", [])
    rows = report.get("rows", [])

    lines = [
        "# MedGemma 2 — Long-Context EHR Prefill & TTFT Scaling Benchmark (`medgemma-a51.2`)",
        "",
        f"- **Timestamp (UTC):** `{report.get('timestamp_utc', 'n/a')}`",
        (
            f"- **Host:** `{host.get('cpu', 'unknown')}` · "
            f"`{host.get('unified_ram_gib', 'n/a')} GiB` unified RAM · "
            f"`{host.get('os', 'unknown')}`"
        ),
        (
            "- **Safety & Provenance:** Deterministic synthetic longitudinal EHR/FHIR "
            "records with zero real PHI. Non-diagnostic benchmark only; clinician-in-the-loop "
            "verification required for any clinical workflow."
        ),
        "",
        "## Synthetic EHR Prompt Tiers",
        "",
        "| Tier | Target Tokens | Approx Tokens | Characters | Words | SHA-256 (prefix) |",
        "| :--- | :---: | :---: | :---: | :---: | :--- |",
    ]
    for fx in fixtures:
        lines.append(
            f"| `{fx['tier']}` | {fx['target_tokens']} | {fx['approx_tokens']} | "
            f"{fx['char_count']} | {fx['word_count']} | `{fx['sha256'][:12]}` |"
        )

    lines.extend(
        [
            "",
            "## Prefill & TTFT Scaling Results",
            "",
            (
                "| Runtime | Tier | Prompt Tokens (Rep / Est) | TTFT (s) | "
                "Prefill (`tok/s`) | Decode (`tok/s`) | Peak RAM (GB) | "
                "MP Free (`Before -> After`) | Status |"
            ),
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )

    for r in rows:
        rep_toks = r.get("prompt_tokens")
        est_toks = r.get("approx_prompt_tokens")
        tok_cell = f"{rep_toks if rep_toks is not None else '—'} / {est_toks}"
        mp_b = r.get("memory_pressure_before")
        mp_a = r.get("memory_pressure_after")
        mp_cell = (
            f"{mp_b}% -> {mp_a}%"
            if (mp_b is not None and mp_a is not None)
            else "—"
        )
        lines.append(
            f"| **{r['runtime']}** | `{r['tier']}` | {tok_cell} | "
            f"{_fmt_opt(r.get('ttft_s'))} | {_fmt_opt(r.get('prefill_tok_s'))} | "
            f"{_fmt_opt(r.get('decode_tok_s'))} | {_fmt_opt(r.get('peak_ram_gb'))} | "
            f"{mp_cell} | **{r['status']}** |"
        )

    # Optional TTFT scaling summary (long / short ratio per runtime)
    by_runtime: dict[str, dict[str, float]] = {}
    for r in rows:
        if r.get("status") == "PASS" and r.get("ttft_s") is not None:
            by_runtime.setdefault(r["runtime"], {})[r["tier"]] = float(r["ttft_s"])

    scaling_rows = [
        (rt, tiers["short"], tiers.get("medium"), tiers["long"])
        for rt, tiers in by_runtime.items()
        if "short" in tiers and "long" in tiers and tiers["short"] > 0
    ]
    if scaling_rows:
        lines.extend(
            [
                "",
                "## TTFT Scaling Ratios (`long` vs `short`)",
                "",
                (
                    "| Runtime | `short` TTFT (s) | `medium` TTFT (s) | "
                    "`long` TTFT (s) | `long / short` |"
                ),
                "| :--- | :---: | :---: | :---: | :---: |",
            ]
        )
        for rt, s_t, m_t, l_t in scaling_rows:
            ratio = round(l_t / s_t, 2)
            lines.append(
                f"| **{rt}** | {s_t} | {_fmt_opt(m_t)} | {l_t} | `{ratio}x` |"
            )

    lines.append("")
    return "\n".join(lines)


def write_outputs(
    report: dict[str, Any],
    out_dir: Path,
    ts: datetime,
) -> tuple[Path, Path, Path]:
    """Write timestamped JSON plus latest CSV and Markdown comparison reports."""
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"bench_long_context_{ts.strftime('%Y%m%dT%H%M%SZ')}.json"
    csv_path = out_dir / "bench_long_context.csv"
    md_path = out_dir / "bench_long_context.md"

    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(CSV_FIELDS))
        writer.writeheader()
        for r in report["rows"]:
            writer.writerow({k: r.get(k) for k in CSV_FIELDS})

    md_path.write_text(render_markdown(report), encoding="utf-8")
    return json_path, csv_path, md_path


def parse_csv_selection(raw: str, allowed: tuple[str, ...], flag_name: str) -> list[str]:
    items = [part.strip() for part in raw.split(",") if part.strip()]
    if not items:
        raise ValueError(f"{flag_name} must specify at least one item from {allowed}")
    invalid = [item for item in items if item not in allowed]
    if invalid:
        raise ValueError(f"Unsupported {flag_name}: {invalid}. Allowed: {list(allowed)}")
    # Preserve order while deduplicating
    return list(dict.fromkeys(items))


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "MedGemma 2 long-context EHR prefill / TTFT scaling benchmark "
            "(~100 vs ~2,000 vs ~4,000 synthetic zero-PHI tokens)."
        )
    )
    parser.add_argument(
        "--runtimes",
        type=str,
        default=",".join(SUPPORTED_RUNTIMES),
        help=(
            "Comma-separated subset of runtimes to benchmark: "
            f"{','.join(SUPPORTED_RUNTIMES)}."
        ),
    )
    parser.add_argument(
        "--tiers",
        type=str,
        default="short,medium,long",
        help="Comma-separated subset of prompt tiers: short,medium,long.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=512,
        help="Maximum generation tokens per tier (default: 512).",
    )
    parser.add_argument(
        "--turbo-model",
        type=Path,
        default=None,
        help="Optional path to .gturbo model directory for turbo-fieldfare.",
    )
    parser.add_argument(
        "--turbo-bin",
        type=Path,
        default=None,
        help="Optional path to TurboFieldfareCLI binary or build directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("benchmarks/results"),
        help="Directory for JSON/CSV/Markdown receipts (default: benchmarks/results).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Generate synthetic fixtures and print plan without loading models.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    runtimes = parse_csv_selection(args.runtimes, SUPPORTED_RUNTIMES, "--runtimes")
    tiers = parse_csv_selection(args.tiers, tuple(TIER_TARGETS.keys()), "--tiers")
    fixtures = [generate_synthetic_ehr_prompt(t) for t in tiers]

    console = Console()
    if args.dry_run:
        t = Table(title="Long-Context EHR Synthetic Fixtures (Dry Run — No Models Loaded)")
        for col in ("Tier", "Target", "Approx Tokens", "Chars", "Words", "SHA-256"):
            t.add_column(col)
        for fx in fixtures:
            t.add_row(
                fx.tier,
                str(fx.target_tokens),
                str(fx.approx_tokens),
                str(fx.char_count),
                str(fx.word_count),
                fx.sha256[:12],
            )
        console.print(t)
        console.print(f"Planned runtimes (sequential): {', '.join(runtimes)}")
        return 0

    rows: list[dict[str, Any]] = []
    total_rt = len(runtimes)
    for idx, rt in enumerate(runtimes, start=1):
        console.print(f"[cyan]{idx}/{total_rt} Benchmarking {rt} across {tiers}...[/cyan]")
        if rt == "mlx-lm":
            rows.extend(bench_mlx_lm(fixtures, max_tokens=args.max_tokens))
        elif rt == "llama-26b":
            rows.extend(
                bench_llama_server(
                    runtime_name="llama-26b",
                    hf_repo=GGUF_26B_REPO,
                    gguf_file=GGUF_26B_FILE,
                    fixtures=fixtures,
                    max_tokens=args.max_tokens,
                    port=8093,
                )
            )
        elif rt == "llama-e4b":
            rows.extend(
                bench_llama_server(
                    runtime_name="llama-e4b",
                    hf_repo=GGUF_E4B_REPO,
                    gguf_file=GGUF_E4B_FILE,
                    fixtures=fixtures,
                    max_tokens=args.max_tokens,
                    port=8094,
                )
            )
        elif rt == "litert-e4b":
            rows.extend(bench_litert_e4b(fixtures, max_tokens=args.max_tokens, port=9391))
        elif rt == "turbo-fieldfare":
            rows.extend(
                bench_turbo_fieldfare(
                    fixtures,
                    max_tokens=args.max_tokens,
                    turbo_model=args.turbo_model,
                    turbo_bin=args.turbo_bin,
                )
            )

    ts = datetime.now(timezone.utc)
    report = {
        "benchmark": "medgemma-a51.2-long-context-ttft",
        "timestamp_utc": ts.isoformat(),
        "host": read_host_info(),
        "max_tokens": args.max_tokens,
        "fixtures": [
            {k: v for k, v in asdict(fx).items() if k != "prompt"} for fx in fixtures
        ],
        "rows": rows,
    }
    json_path, csv_path, md_path = write_outputs(report, args.output_dir, ts)

    table = Table(title="MedGemma 2 Long-Context TTFT Scaling Summary")
    for col in ("Runtime", "Tier", "Prompt Toks", "TTFT (s)", "Prefill", "Decode", "RAM", "Status"):
        table.add_column(col)
    for r in rows:
        table.add_row(
            r["runtime"],
            r["tier"],
            str(r["prompt_tokens"] or r["approx_prompt_tokens"]),
            _fmt_opt(r["ttft_s"]),
            _fmt_opt(r["prefill_tok_s"]),
            _fmt_opt(r["decode_tok_s"]),
            _fmt_opt(r["peak_ram_gb"]),
            r["status"],
        )
    console.print(table)
    console.print(f"[bold green]Saved:[/bold green] {json_path}, {csv_path}, {md_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
