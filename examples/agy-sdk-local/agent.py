#!/usr/bin/env python3
"""Offline multimodal clinical AI agent powered by Google Antigravity SDK + MedGemma 2 E4B.

Uses LiteRTAgentConfig with a locally cached `.litertlm` checkpoint (zero cloud API keys,
zero external server management) and supports both clinical text Q&A and multimodal medical
imaging via `from_file()`.

Strictly scoped to SOC-2018 29-1000 research/development prototyping under HAI-DEF
non-diagnostic framing and clinician-in-the-loop (HITL) verification.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from google.antigravity import Agent, LiteRTAgentConfig, from_file

DEFAULT_MODEL_PATH = "~/.litert-lm/models/medgemma-2-e4b-it/model.litertlm"


def inspect_model_text_backends(model_path: str) -> list[str] | None:
    """Return declared Text Backends from `litert-lm describe`, or None if unavailable."""
    litert_bin = Path(sys.executable).with_name("litert-lm")
    cmd_path = str(litert_bin) if litert_bin.exists() else shutil.which("litert-lm")
    if not cmd_path:
        return None
    try:
        proc = subprocess.run(
            [cmd_path, "describe", model_path],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    match = re.search(r"Text Backends:\s*(.+)", proc.stdout)
    if not match:
        return None
    return [token.strip().upper() for token in match.group(1).split() if token.strip()]


def warn_if_npu_fallback(model_path: str, backend: str) -> None:
    """Emit a clear stderr warning when --backend npu will fail or silently fall back to CPU."""
    if backend != "npu":
        return
    if sys.platform == "darwin":
        mac_ver = platform.mac_ver()[0]
        major = int(mac_ver.split(".")[0]) if mac_ver and mac_ver.split(".")[0].isdigit() else 0
        if major and major < 27:
            print(
                f"[WARN] macOS {mac_ver} detected: Apple Core AI (ANE) requires macOS 27.0+ "
                "(ai-edge-litert-sdk-apple-coreai ships macosx_27_0_arm64 wheels only). "
                "Your Apple Silicon Mac has an NPU, but macOS < 27 lacks the Core AI OS "
                "framework — use `--backend gpu` on macOS 26 and earlier.",
                file=sys.stderr,
            )
    backends = inspect_model_text_backends(model_path)
    if backends is not None and "NPU" not in backends:
        declared = " ".join(backends)
        print(
            f"[WARN] Model `{Path(model_path).name}` declares Text Backends: `{declared}` "
            "(no NPU / Core AI graph packaged). Running `--backend npu` will silently fall back "
            "to slower CPU execution (~18 tok/s vs ~34 tok/s on M5 Metal GPU). "
            "Use `--backend gpu` for MedGemma 2 E4B until a `*_coreai_*.litertlm` export ships.",
            file=sys.stderr,
        )


CLINICAL_SYSTEM_INSTRUCTIONS = (
    "You are MedGemma 2 running locally on-device via LiteRT-LM inside the Google Antigravity "
    "SDK under clinician oversight (SOC-2018 29-1000). Your outputs are preliminary, "
    "non-diagnostic research artifacts and must be independently verified by a qualified "
    "clinician before any patient care action. Be concise and structured."
)


def build_config(
    *,
    model_path: str,
    backend: str = "gpu",
    vision_backend: str | None = None,
    enable_mtp: bool = False,
    system_instructions: str = CLINICAL_SYSTEM_INSTRUCTIONS,
    response_schema: dict[str, object] | None = None,
) -> LiteRTAgentConfig:
    """Build a LiteRTAgentConfig with expanded model_path and HAI-DEF clinical instructions."""
    expanded = os.path.expanduser(model_path)
    kwargs: dict[str, object] = {
        "model_path": expanded,
        "backend": backend,
        "enable_speculative_decoding": enable_mtp,
        "system_instructions": system_instructions,
    }
    if vision_backend:
        kwargs["vision_backend"] = vision_backend
    if response_schema is not None:
        kwargs["response_schema"] = response_schema
    return LiteRTAgentConfig(**kwargs)


DEFAULT_CHECKLIST_CHARTS: dict[str, str] = {
    "preop_iv_contrast_v1": (
        "PRE-IMAGING CLEARANCE NOTE (SYNTHETIC)\n"
        "Header Summary (copy-forward): No known drug allergies and no prior iodinated "
        "contrast reactions.\n"
        "Indication: CT abdomen/pelvis with IV contrast for surveillance of resected "
        "colon adenocarcinoma.\n"
        "Labs (6 days ago): Creatinine 0.9 mg/dL, eGFR 81 mL/min/1.73m2.\n"
        "Nurse Intake Allergy Reconciliation: Patient states she had a severe anaphylactoid "
        "reaction with bronchospasm and hypotension requiring epinephrine after IV iodinated "
        "contrast CT in 2023.\n"
        "Medication Review: Patient is not taking metformin."
    ),
    "referral_pulm_cxr_intake_v1": (
        "OUTPATIENT PULMONOLOGY REFERRAL NOTE (SYNTHETIC)\n"
        "Chief Complaint: Persistent dry cough and mild exertional dyspnea.\n"
        "HPI: 62-year-old adult referred for 7 weeks of persistent non-productive cough and mild "
        "shortness of breath walking up hills. Former smoker (20 pack-years, quit 12 years ago).\n"
        "ROS: Explicitly denies massive hemoptysis, denies acute hypoxic respiratory distress, "
        "and reports resting SpO2 97% on room air.\n"
        "Attached Packet: PA chest X-ray included for specialist pre-visit review."
    ),
}


async def run_checklist_verification(
    *,
    model_path: str,
    checklist_arg: str,
    chart_file: str | None = None,
    image_path: str | None = None,
    backend: str = "gpu",
    vision_backend: str | None = None,
    enable_mtp: bool = False,
    thinking_budget: int = 512,
    json_out: Path | None = None,
    html_report: Path | None = None,
) -> dict[str, object]:
    """Run zero-server offline Split Neuro-Symbolic checklist verification (+ optional image)."""
    os.environ["NO_PROXY"] = "127.0.0.1,localhost"
    os.environ["no_proxy"] = "127.0.0.1,localhost"

    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from workflows.extract_verify import (
        EXTRACTOR_SYSTEM_PROMPT,
        build_extraction_json_schema,
        build_extraction_prompt,
        evaluate_checklist,
        load_builtin_checklists,
        load_checklist,
        parse_extracted_facts,
    )
    from workflows.report_html import render_html_report

    expanded = os.path.expanduser(model_path)
    if not Path(expanded).exists():
        raise FileNotFoundError(
            f"LiteRT-LM checkpoint not found at {model_path}. "
            "Run `make pull-e4b` from the repo root first."
        )
    warn_if_npu_fallback(expanded, backend)

    candidate_path = Path(checklist_arg)
    if candidate_path.exists():
        spec = load_checklist(candidate_path)
    else:
        packs = load_builtin_checklists()
        if checklist_arg not in packs:
            raise ValueError(
                f"Unknown checklist '{checklist_arg}'. Available pack_ids: {sorted(packs.keys())}"
            )
        spec = packs[checklist_arg]

    if chart_file:
        chart_text = Path(os.path.expanduser(chart_file)).read_text(encoding="utf-8")
    else:
        chart_text = DEFAULT_CHECKLIST_CHARTS.get(
            spec.pack_id,
            DEFAULT_CHECKLIST_CHARTS["preop_iv_contrast_v1"],
        )

    extraction_prompt = build_extraction_prompt(spec, chart_text)
    t0 = time.perf_counter()

    # Step 1: Strictly grounded text extraction.
    # Per medgemma-1em, bounding LiteRT-LM 0.21 reasoning via `--thinking-budget 512`
    # keeps 6/6 Stress v1 accuracy (2/2 conflicts, 0% False-READY) while cutting latency
    # ~6.7x (35s vs 236s unbounded). Use the venv's litert-lm CLI when thinking_budget >= 0,
    # or LiteRTAgentConfig with response_schema when thinking_budget < 0.
    litert_bin = Path(sys.executable).with_name("litert-lm")
    litert_cmd = str(litert_bin) if litert_bin.exists() else shutil.which("litert-lm")
    model_id = Path(expanded).parent.name
    extract_runner = "LiteRTAgentConfig (response_schema)"

    if thinking_budget >= 0 and litert_cmd:
        extract_runner = f"litert-lm run (--thinking-budget {thinking_budget})"
        combined = f"{EXTRACTOR_SYSTEM_PROMPT}\n\n{extraction_prompt}"
        proc = subprocess.run(
            [
                litert_cmd,
                "run",
                model_id,
                "--backend",
                backend,
                "--temperature",
                "0.0",
                "--thinking-budget",
                str(thinking_budget),
                "--prompt",
                combined,
            ],
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        raw_extraction = (proc.stdout or "").strip() if proc.returncode == 0 else ""
    else:
        extract_cfg = build_config(
            model_path=model_path,
            backend=backend,
            vision_backend=vision_backend,
            enable_mtp=enable_mtp,
            system_instructions=EXTRACTOR_SYSTEM_PROMPT,
            response_schema=build_extraction_json_schema(spec),
        )
        extract_chunks: list[str] = []
        async with Agent(config=extract_cfg) as agent:
            resp = await agent.chat(extraction_prompt)
            async for token in resp:
                extract_chunks.append(str(token))
        raw_extraction = "".join(extract_chunks).strip()

    extract_latency_s = round(time.perf_counter() - t0, 3)
    facts, parse_error = parse_extracted_facts(raw_extraction, spec)
    audit = evaluate_checklist(
        spec,
        chart_text,
        facts,
        enforce_span_gate=True,
        reference_date=datetime.now(timezone.utc).date(),
    )
    if parse_error is not None:
        audit.decision = "PARSE_ERROR"

    # Step 2 (Optional): Multimodal imaging packet completeness check via from_file()
    imaging_summary: dict[str, object] | None = None
    if image_path:
        img = Path(os.path.expanduser(image_path))
        if not img.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")
        t_img = time.perf_counter()
        img_cfg = build_config(
            model_path=model_path,
            backend=backend,
            vision_backend=vision_backend,
            enable_mtp=enable_mtp,
            system_instructions=CLINICAL_SYSTEM_INSTRUCTIONS,
        )
        img_prompt = (
            "In 3 concise bullet points, confirm the visible medical imaging modality/anatomic "
            "view and note key visible findings for specialist referral intake completeness. "
            "Non-diagnostic pre-visit intake check only; radiologist/clinician review mandatory."
        )
        img_chunks: list[str] = []
        async with Agent(config=img_cfg) as agent:
            # Gemma 4 modality order: image BEFORE text
            resp = await agent.chat([from_file(str(img)), img_prompt])
            async for token in resp:
                img_chunks.append(str(token))
        img_latency_s = round(time.perf_counter() - t_img, 3)
        imaging_summary = {
            "image_name": img.name,
            "latency_s": img_latency_s,
            "intake_notes": "".join(img_chunks).strip()[:800],
            "note": (
                "Non-diagnostic multimodal packet check; does not alter deterministic "
                "text policy routing. Independent radiologist/clinician review mandatory."
            ),
        }
        audit.hitl_gate.verification_checklist.append(
            f"Attached image verified for packet completeness ({img.name}); "
            "specialist/radiologist review mandatory."
        )

    total_latency_s = round(time.perf_counter() - t0, 3)

    if html_report:
        html_report.parent.mkdir(parents=True, exist_ok=True)
        html_report.write_text(
            render_html_report(audit, chart_text, spec),
            encoding="utf-8",
        )

    receipt: dict[str, object] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "runtime": "google-antigravity + LiteRT-LM 0.21 (zero-server offline)",
        "extract_runner": extract_runner,
        "thinking_budget": thinking_budget,
        "model": model_id,
        "backend": backend,
        "vision_backend": vision_backend or backend,
        "modality": "multimodal_checklist" if image_path else "text_checklist",
        "extract_latency_s": extract_latency_s,
        "total_latency_s": total_latency_s,
        "parse_error": parse_error,
        "passed": parse_error is None,
        "span_gated_audit": audit.model_dump(),
        "imaging_packet_check": imaging_summary,
    }

    print(json.dumps(receipt, indent=2))
    if json_out:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


async def run_chat(
    *,
    model_path: str,
    prompt: str,
    image_path: str | None = None,
    backend: str = "gpu",
    vision_backend: str | None = None,
    enable_mtp: bool = False,
    json_out: Path | None = None,
) -> dict[str, object]:
    # Prevent shell HTTP_PROXY from intercepting LiteRTAgentConfig's managed loopback server.
    os.environ["NO_PROXY"] = "127.0.0.1,localhost"
    os.environ["no_proxy"] = "127.0.0.1,localhost"

    expanded = os.path.expanduser(model_path)
    if not Path(expanded).exists():
        raise FileNotFoundError(
            f"LiteRT-LM checkpoint not found at {model_path}. "
            "Run `make pull-e4b` from the repo root first."
        )

    warn_if_npu_fallback(expanded, backend)

    config = build_config(
        model_path=model_path,
        backend=backend,
        vision_backend=vision_backend,
        enable_mtp=enable_mtp,
    )

    chunks: list[str] = []
    t0 = time.perf_counter()
    async with Agent(config=config) as agent:
        if image_path:
            img = Path(os.path.expanduser(image_path))
            if not img.exists():
                raise FileNotFoundError(f"Image not found: {image_path}")
            # Gemma 4 modality order: image before text
            payload: object = [from_file(str(img)), prompt]
        else:
            payload = prompt

        response = await agent.chat(payload)
        async for token in response:
            text = str(token)
            chunks.append(text)
            print(text, end="", flush=True)
        print()

    latency_s = round(time.perf_counter() - t0, 3)
    answer = "".join(chunks).strip()

    receipt: dict[str, object] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "runtime": "google-antigravity + LiteRTAgentConfig (litert-lm-nightly)",
        "model": Path(expanded).parent.name,
        "backend": backend,
        "vision_backend": vision_backend or backend,
        "enable_speculative_decoding": enable_mtp,
        "modality": "multimodal" if image_path else "text",
        "image_name": Path(image_path).name if image_path else None,
        "latency_s": latency_s,
        "passed": bool(answer),
        "answer_preview": answer[:800],
        "hitl_gate": {
            "requires_clinician_signoff": True,
            "soc_2018_group": "29-1000 Healthcare Diagnosing or Treating Practitioners",
            "non_diagnostic_notice": (
                "HAI-DEF research prototype only. Independent clinician verification required."
            ),
        },
    }

    if json_out:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Offline multimodal MedGemma 2 E4B agent using Google Antigravity SDK."
    )
    parser.add_argument(
        "--model-path",
        default=os.environ.get("MEDGEMMA_LITERT_PATH", DEFAULT_MODEL_PATH),
        help="Path to local .litertlm checkpoint.",
    )
    parser.add_argument(
        "--backend",
        choices=("gpu", "npu", "cpu"),
        default="gpu",
        help="LiteRT accelerator backend (gpu on Apple Silicon, npu on TensorRT-RTX/ANE).",
    )
    parser.add_argument(
        "--vision-backend",
        choices=("gpu", "cpu"),
        default=None,
        help="Optional override for vision encoder backend.",
    )
    parser.add_argument(
        "--mtp",
        action="store_true",
        help="Enable Multi-Token Prediction (MTP) speculative decoding.",
    )
    parser.add_argument(
        "--image",
        default=None,
        help="Optional path to a de-identified/public medical image (PNG/JPG).",
    )
    parser.add_argument(
        "--prompt",
        default=(
            "In 3 concise bullet points, summarize key renal dosing considerations for "
            "metformin in chronic kidney disease (eGFR thresholds). Include a brief "
            "clinician verification reminder."
        ),
        help="Clinical prompt to send to the local agent.",
    )
    parser.add_argument(
        "--checklist",
        default=None,
        help=(
            "Run Split Neuro-Symbolic verification using a built-in pack_id "
            "(e.g., preop_iv_contrast_v1, referral_pulm_cxr_intake_v1) or path to a JSON pack."
        ),
    )
    parser.add_argument(
        "--chart-file",
        default=None,
        help="Optional synthetic plain-text clinical chart file for --checklist mode.",
    )
    parser.add_argument(
        "--thinking-budget",
        type=int,
        default=512,
        help=(
            "LiteRT-LM 0.21 thinking token budget for --checklist mode "
            "(default: 512 per medgemma-1em -> ~35s, 6/6 Stress v1; use -1 for "
            "unbounded LiteRTAgentConfig + response_schema)."
        ),
    )
    parser.add_argument(
        "--html-report",
        type=Path,
        default=None,
        help="Optional path to write a standalone offline HTML clinician audit report.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to save a sanitized JSON receipt.",
    )
    args = parser.parse_args()

    if args.checklist:
        receipt = asyncio.run(
            run_checklist_verification(
                model_path=args.model_path,
                checklist_arg=args.checklist,
                chart_file=args.chart_file,
                image_path=args.image,
                backend=args.backend,
                vision_backend=args.vision_backend,
                enable_mtp=args.mtp,
                thinking_budget=args.thinking_budget,
                json_out=args.output,
                html_report=args.html_report,
            )
        )
        return 0 if receipt["passed"] else 1

    receipt = asyncio.run(
        run_chat(
            model_path=args.model_path,
            prompt=args.prompt,
            image_path=args.image,
            backend=args.backend,
            vision_backend=args.vision_backend,
            enable_mtp=args.mtp,
            json_out=args.output,
        )
    )
    return 0 if receipt["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
