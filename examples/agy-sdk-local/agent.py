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
) -> LiteRTAgentConfig:
    """Build a LiteRTAgentConfig with expanded model_path and HAI-DEF clinical instructions."""
    expanded = os.path.expanduser(model_path)
    kwargs: dict[str, object] = {
        "model_path": expanded,
        "backend": backend,
        "enable_speculative_decoding": enable_mtp,
        "system_instructions": CLINICAL_SYSTEM_INSTRUCTIONS,
    }
    if vision_backend:
        kwargs["vision_backend"] = vision_backend
    return LiteRTAgentConfig(**kwargs)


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
        "--output",
        type=Path,
        default=None,
        help="Optional path to save a sanitized JSON receipt.",
    )
    args = parser.parse_args()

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
