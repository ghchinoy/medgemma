#!/usr/bin/env python3
"""Preflight readiness check & hardware-aware runtime recommender for MedGemma 2.

Verifies:
1. Host hardware, unified memory, macOS version, memory_pressure, and competing servers.
2. Local CLI runtimes (litert-lm >= 0.20.1, llama-server, mlx_lm, mlx_vlm, typst, hf, uv).
3. Sibling project directories (turbo-fieldfare-dgem, localmgr, knot-taxonomies, cellgemma)
   and LocalMgr gateway availability (http://127.0.0.1:4891/v1/models).
4. Hugging Face authentication and gated access to MedGemma 2 repositories.
5. (--recommend) Empirically calibrated runtime recommendation (from medgemma-9u4.1 & 9u4.2)
   for 8 / 16 / 24 / 32 / 64+ GB Apple Silicon hosts across text, multimodal, and tool calling.
"""

from __future__ import annotations

import argparse
import json
import platform
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from huggingface_hub import HfApi
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

Status = Literal["PASS", "WARN", "FAIL", "SKIP"]
ModelChoice = Literal["auto", "e4b", "26b"]
ModalityChoice = Literal["text", "multimodal"]

MIN_LITERT_VERSION = (0, 20, 1)

GATED_MODELS = [
    "google/medgemma-2-e4b-it",
    "google/medgemma-2-26b-a4b-it",
    "litert-community/medgemma-2-e4b-it-litert-lm",
]

CLI_RUNTIMES = [
    "litert-lm",
    "llama-server",
    "llama-cli",
    "mlx_lm",
    "mlx_vlm.generate",
    "typst",
    "hf",
    "uv",
]

SIBLING_REPOS = [
    ("turbo-fieldfare-dgem", "projects/turbo-fieldfare-dgem"),
    ("localmgr", "projects/localmgr"),
    ("knot-taxonomies", "projects/knot-taxonomies"),
    ("cellgemma", "projects/cellgemma"),
]


@dataclass
class CheckResult:
    category: str
    name: str
    status: Status
    detail: str


@dataclass
class HostProfile:
    unified_ram_gib: float
    macos_major: int | None
    memory_pressure_free_pct: int | None
    installed_runtimes: set[str] = field(default_factory=set)
    litert_version: tuple[int, ...] | None = None
    turbo_fieldfare_built: bool = False
    localmgr_present: bool = False
    localmgr_running: bool = False


@dataclass
class RuntimeRecommendation:
    resolved_model: Literal["e4b", "26b"]
    modality: ModalityChoice
    need_tools: bool
    memory_safety: Literal["GO", "WARN", "NO-GO"]
    primary_runtime: str
    primary_model_id: str
    primary_launch_cmd: str
    expected_ram_gb: str
    expected_perf: str
    fallback_runtime: str
    fallback_launch_cmd: str
    rationale: str
    advisories: list[str] = field(default_factory=list)


def _run_cmd(cmd: list[str], timeout: int = 5) -> tuple[int, str]:
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        out = (proc.stdout or proc.stderr or "").strip()
        return proc.returncode, out
    except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
        return 1, str(exc)


def _parse_version(text: str) -> tuple[int, ...] | None:
    match = re.search(r"(\d+)\.(\d+)\.(\d+)", text)
    if not match:
        return None
    return tuple(int(part) for part in match.groups())


def _parse_macos_major() -> int | None:
    ver = platform.mac_ver()[0]
    if ver:
        first = ver.split(".")[0]
        if first.isdigit():
            return int(first)
    return None


def probe_host_profile() -> tuple[HostProfile, list[CheckResult]]:
    results: list[CheckResult] = []
    arch = platform.machine()
    rc, brand = _run_cmd(["sysctl", "-n", "machdep.cpu.brand_string"])
    cpu_desc = brand if rc == 0 and brand else arch

    rc_mem, mem_raw = _run_cmd(["sysctl", "-n", "hw.memsize"])
    mem_gib = 0.0
    if rc_mem == 0 and mem_raw.isdigit():
        mem_gib = round(int(mem_raw) / (1024**3), 1)
        mem_status: Status = "PASS" if mem_gib >= 24 else ("WARN" if mem_gib >= 12 else "FAIL")
        mem_detail = f"{mem_gib:.0f} GiB unified RAM ({cpu_desc}, {platform.platform()})"
    else:
        mem_status = "WARN"
        mem_detail = f"Unable to read hw.memsize ({cpu_desc})"
    results.append(CheckResult("host", "Hardware & RAM", mem_status, mem_detail))

    macos_major = _parse_macos_major()
    if macos_major is not None:
        if macos_major >= 27:
            results.append(
                CheckResult(
                    "host",
                    "Apple Core AI (ANE)",
                    "PASS",
                    f"macOS {platform.mac_ver()[0]} Core AI OS framework available "
                    "(use --backend gpu for MedGemma 2 E4B until *_coreai_*.litertlm ships)",
                )
            )
        else:
            results.append(
                CheckResult(
                    "host",
                    "Apple Core AI (ANE)",
                    "WARN",
                    f"macOS {platform.mac_ver()[0]} (< 27) lacks Core AI OS framework "
                    "(hardware ANE present; Metal --backend gpu works today)",
                )
            )

    rc_mp, mp_out = _run_cmd(["memory_pressure", "-Q"])
    mp_free: int | None = None
    if rc_mp == 0 and mp_out:
        first_line = mp_out.splitlines()[-1].strip()
        m = re.search(r"free percentage:\s*(\d+)%", first_line, re.IGNORECASE)
        if m:
            mp_free = int(m.group(1))
        mp_status: Status = "PASS" if (mp_free is not None and mp_free >= 25) else "WARN"
        results.append(CheckResult("host", "memory_pressure", mp_status, first_line))
    else:
        results.append(CheckResult("host", "memory_pressure", "WARN", mp_out or "unavailable"))

    rc_ps, ps_out = _run_cmd(
        ["pgrep", "-fl", "TurboFieldfare|llama-server|mlx_lm|serve_local_mlx|litert-lm|diffgemma"]
    )
    if rc_ps == 0 and ps_out:
        procs = "; ".join(ps_out.splitlines()[:4])
        results.append(CheckResult("host", "Competing servers", "WARN", f"Active: {procs}"))
    else:
        results.append(
            CheckResult("host", "Competing servers", "PASS", "None running (clean benchmark host)")
        )

    installed: set[str] = set()
    litert_ver: tuple[int, ...] | None = None
    home_str = str(Path.home())
    for binary in CLI_RUNTIMES:
        found = shutil.which(binary)
        if found:
            installed.add(binary)
            display = found.replace(home_str, "~", 1) if found.startswith(home_str) else found
            if binary == "litert-lm":
                rc_v, out_v = _run_cmd(["litert-lm", "--version"])
                litert_ver = _parse_version(out_v) if rc_v == 0 else None
                if litert_ver and litert_ver < MIN_LITERT_VERSION:
                    v_str = ".".join(map(str, litert_ver))
                    results.append(
                        CheckResult(
                            "runtime",
                            binary,
                            "WARN",
                            f"{display} (v{v_str} < 0.20.1; run `uv tool upgrade litert-lm`)",
                        )
                    )
                    continue
                if litert_ver:
                    display = f"{display} (v{'.'.join(map(str, litert_ver))})"
            results.append(CheckResult("runtime", binary, "PASS", display))
        else:
            status: Status = "WARN" if binary in {"mlx_vlm.generate", "llama-cli"} else "FAIL"
            results.append(CheckResult("runtime", binary, status, "not found on PATH"))

    home = Path.home()
    tf_built = False
    localmgr_present = False
    for label, rel in SIBLING_REPOS:
        path = home / rel
        if path.exists():
            extra = ""
            if label == "turbo-fieldfare-dgem":
                built = path / ".build" / "release" / "TurboFieldfareServer"
                tf_built = built.exists()
                extra = " (release binary built)" if tf_built else " (source present; not built)"
            elif label == "localmgr":
                localmgr_present = True
            results.append(CheckResult("sibling", label, "PASS", f"~/{rel}{extra}"))
        else:
            results.append(CheckResult("sibling", label, "WARN", f"~/{rel} not found"))

    localmgr_running = False
    try:
        with urllib.request.urlopen("http://127.0.0.1:4891/v1/models", timeout=1.5) as resp:
            localmgr_running = resp.status == 200
            results.append(
                CheckResult(
                    "sibling",
                    "LocalMgr gateway (:4891)",
                    "PASS",
                    f"HTTP {resp.status} reachable",
                )
            )
    except (urllib.error.URLError, TimeoutError, OSError):
        results.append(
            CheckResult(
                "sibling",
                "LocalMgr gateway (:4891)",
                "WARN",
                "Not currently listening (start LocalMgr when needed)",
            )
        )

    profile = HostProfile(
        unified_ram_gib=mem_gib,
        macos_major=_parse_macos_major(),
        memory_pressure_free_pct=mp_free,
        installed_runtimes=installed,
        litert_version=litert_ver,
        turbo_fieldfare_built=tf_built,
        localmgr_present=localmgr_present,
        localmgr_running=localmgr_running,
    )
    return profile, results


def recommend_runtime(
    profile: HostProfile,
    *,
    model: ModelChoice = "auto",
    modality: ModalityChoice = "text",
    need_tools: bool = False,
) -> RuntimeRecommendation:
    """Return a hardware-aware runtime recommendation calibrated by 9u4.1 & 9u4.2."""
    ram = profile.unified_ram_gib
    has_metal4 = (profile.macos_major or 0) >= 26
    advisories: list[str] = [
        "Set max_tokens >= 1024 (2048 recommended for 26B MoE and multi-tool flows) so "
        "<|channel>thought reasoning completes cleanly.",
        "Prefix >5 GB Hugging Face downloads on macOS with HF_HUB_DISABLE_XET=1.",
    ]

    if profile.memory_pressure_free_pct is not None and profile.memory_pressure_free_pct < 25:
        advisories.append(
            f"Live memory_pressure free is low ({profile.memory_pressure_free_pct}%); "
            "close heavy apps or use litert-lm (~3.2 GB) / turbo-fieldfare (~2.1 GB)."
        )
    if profile.litert_version is not None and profile.litert_version < MIN_LITERT_VERSION:
        advisories.append(
            "Upgrade litert-lm to >= 0.20.1 (`uv tool upgrade litert-lm`) for Gemma 4 Metal GPU."
        )
    if profile.localmgr_present:
        advisories.append(
            "Tip: LocalMgr (~/projects/localmgr) can front llama-server / mlx_lm / litert-lm "
            "behind http://127.0.0.1:4891/v1 with unified memory protection."
        )

    # Resolve `auto` model selection based on unified RAM & empirical 9u4.1 / 9u4.2 benchmarks
    resolved: Literal["e4b", "26b"]
    if model == "auto":
        resolved = "26b" if ram >= 32 else "e4b"
    else:
        resolved = model

    # ---- 26B MoE Branch ----
    if resolved == "26b":
        if ram < 24:
            if has_metal4:
                advisories.append(
                    "Repack once with `TurboFieldfareRepack --model medgemma2 "
                    "--output ./scratch/medgemma2-26b-a4b.gturbo` (37 files, 14.29 GB on SSD)."
                )
                return RuntimeRecommendation(
                    resolved_model="26b",
                    modality=modality,
                    need_tools=need_tools,
                    memory_safety="GO",
                    primary_runtime="turbo-fieldfare (.gturbo SSD-streaming, --model medgemma2)",
                    primary_model_id="nativ-community/medgemma-2-26B-A4B-it-4bit",
                    primary_launch_cmd=(
                        "TurboFieldfareServer --model ./scratch/medgemma2-26b-a4b.gturbo"
                    ),
                    expected_ram_gb="2.15 GiB footprint (1.62 GiB RSS)",
                    expected_perf="20.0–21.9 tok/s decode on M5 (prefetch off, 16 cache slots)",
                    fallback_runtime="litert-lm (MedGemma 2 E4B, ~3.2 GB)",
                    fallback_launch_cmd="litert-lm serve --host 127.0.0.1 --port 9379",
                    rationale=(
                        f"On {ram:.0f} GiB macOS 26+ Macs, in-RAM 4-bit 26B (14.4-17.2 GB) "
                        "would swap. SSD-streaming via turbo-fieldfare runs full 26B MoE in "
                        "2.15 GiB at 20.0-21.9 tok/s—faster and lower RAM than dense E4B."
                    ),
                    advisories=advisories,
                )
            return RuntimeRecommendation(
                resolved_model="26b",
                modality=modality,
                need_tools=need_tools,
                memory_safety="NO-GO",
                primary_runtime="NO-GO for 26B (switch to E4B via litert-lm)",
                primary_model_id="litert-community/medgemma-2-e4b-it-litert-lm",
                primary_launch_cmd="litert-lm serve --host 127.0.0.1 --port 9379",
                expected_ram_gb="14.4-17.2 GB required (exceeds host RAM)",
                expected_perf="Swap thrashing risk; macOS < 26 lacks Metal 4 for turbo-fieldfare",
                fallback_runtime="litert-lm (MedGemma 2 E4B, ~3.2 GB)",
                fallback_launch_cmd="litert-lm serve --host 127.0.0.1 --port 9379",
                rationale=(
                    f"{ram:.0f} GiB unified RAM cannot hold 4-bit 26B in memory without swapping, "
                    "and macOS < 26 cannot run Metal 4 turbo-fieldfare. Use E4B via litert-lm."
                ),
                advisories=advisories,
            )

        # 24 GB Mac running 26B: fits tightly in mlx-lm 4-bit (14.44 GB)
        if ram < 32:
            advisories.append(
                "24 GiB RAM is tight for 26B in-RAM (~14.4 GB); close browser/IDE tabs or use "
                "turbo-fieldfare-dgem (~2.1 GiB) if running heavy concurrent apps."
            )
            return RuntimeRecommendation(
                resolved_model="26b",
                modality=modality,
                need_tools=need_tools,
                memory_safety="WARN",
                primary_runtime="mlx-lm (4-bit affine g64)"
                if (not need_tools and modality == "text")
                else "llama-server (GGUF Q4_K_M, --jinja)",
                primary_model_id=(
                    "nativ-community/medgemma-2-26B-A4B-it-4bit"
                    if (not need_tools and modality == "text")
                    else "ggml-org/medgemma-2-26B-A4B-it-GGUF (Q4_K_M)"
                ),
                primary_launch_cmd=(
                    "mlx_lm.server --model nativ-community/medgemma-2-26B-A4B-it-4bit"
                    if (not need_tools and modality == "text")
                    else "llama-server -hf ggml-org/medgemma-2-26B-A4B-it-GGUF:Q4_K_M "
                    "-ngl 99 -c 8192 --jinja"
                ),
                expected_ram_gb="14.4-17.2 GB",
                expected_perf="31.5-45.3 tok/s decode (measured on M5)",
                fallback_runtime="turbo-fieldfare-dgem (.gturbo) or E4B llama-server Q8_0",
                fallback_launch_cmd=(
                    "llama-server -hf ggml-org/medgemma-2-E4B-it-GGUF:Q8_0 -ngl 99 --jinja"
                ),
                rationale=(
                    "24 GiB can fit 4-bit 26B MoE in RAM with tight headroom; monitor "
                    "memory_pressure -Q closely."
                ),
                advisories=advisories,
            )

        # 32 GB+, 36-48 GB, and 64 GB+ Macs running 26B MoE
        if ram >= 64:
            advisories.append(
                "64+ GiB RAM detected: 8-bit 26B MoE (nativ-community/medgemma-2-26B-A4B-it-8bit "
                "or GGUF Q8_0, ~25 GB) also fits comfortably for zero 4-bit quantization loss."
            )
        elif ram >= 36:
            advisories.append(
                "36-48 GiB RAM detected: 26B GGUF Q6_K (~22.6 GB unified RAM) also fits cleanly "
                "for higher precision (46.9 tok/s decode, 7/7 tool-call accuracy on 48 GiB M4 Pro)."
            )

        if need_tools or modality == "multimodal":
            mmproj_note = " (add --mmproj mmproj-medgemma-2-26B-A4B-it-Q8_0.gguf for vision)"
            return RuntimeRecommendation(
                resolved_model="26b",
                modality=modality,
                need_tools=need_tools,
                memory_safety="GO",
                primary_runtime="llama-server (GGUF Q4_K_M, --jinja)",
                primary_model_id="ggml-org/medgemma-2-26B-A4B-it-GGUF (Q4_K_M)",
                primary_launch_cmd=(
                    "llama-server -m <path/medgemma-2-26B-A4B-it-Q4_K_M.gguf> "
                    "-ngl 99 -c 8192 --jinja" + (mmproj_note if modality == "multimodal" else "")
                ),
                expected_ram_gb="17.17 GB RSS",
                expected_perf=(
                    "287-702 prefill / 31 tok/s decode; 8/9 eval (100% refusal); "
                    "16.6-23.9s 4/4 vision w/ mmproj (M5)"
                ),
                fallback_runtime="mlx-lm (4-bit affine g64, text-only)",
                fallback_launch_cmd=(
                    "mlx_lm.generate --model nativ-community/medgemma-2-26B-A4B-it-4bit"
                ),
                rationale=(
                    "On 32+ GiB Macs needing OpenAI structured tool calling or multimodal input, "
                    "llama-server Q4_K_M (--jinja) delivers verified 7/7 tool-call accuracy, "
                    "separate reasoning_content, and optional mmproj vision."
                ),
                advisories=advisories,
            )

        return RuntimeRecommendation(
            resolved_model="26b",
            modality=modality,
            need_tools=need_tools,
            memory_safety="GO",
            primary_runtime="mlx-lm (4-bit affine g64, 8-bit router)",
            primary_model_id="nativ-community/medgemma-2-26B-A4B-it-4bit",
            primary_launch_cmd=(
                "mlx_lm.generate --model nativ-community/medgemma-2-26B-A4B-it-4bit "
                "--max-tokens 1024"
            ),
            expected_ram_gb="14.44 GB Metal",
            expected_perf=(
                "45.3 tok/s decode; 0.45s->5.77s TTFT (100->4K tok, up to 1040 tok/s prefill)"
            ),
            fallback_runtime="llama-server (GGUF Q4_K_M, --jinja)",
            fallback_launch_cmd=(
                "llama-server -m <path/medgemma-2-26B-A4B-it-Q4_K_M.gguf> -ngl 99 -c 8192 --jinja"
            ),
            rationale=(
                "On 32+ GiB Macs, 4-bit 26B-A4B MoE in mlx-lm is the raw throughput and RAM "
                "leader (45.3 tok/s in 14.44 GB, leaving >50% unified RAM free)."
            ),
            advisories=advisories,
        )

    # ---- E4B Branch ----
    if need_tools:
        advisories.append(
            "Safety note (a51.1): E4B matched 26B on calculator args (4/4) but scored 0% on "
            "out-of-corpus guideline abstention (vs 100% on 26B); enforce programmatic citation "
            "gates or use 26B for high-stakes refusal."
        )
    if ram < 16 or (ram < 24 and not need_tools):
        advisories.append(
            "Long-context note (a51.2): litert-e4b warned at 4K tokens; for 4K+ EHR notes "
            "prefer llama-server Q8_0 (6.23s TTFT) or 26B mlx-lm (5.77s TTFT)."
        )
        if (profile.macos_major or 0) >= 27:
            advisories.append(
                "Apple Core AI note (medgemma-ayd): macOS 27+ supports ANE via litert-lm >= 0.21, "
                "but published medgemma-2-e4b-it.litertlm declares Text Backends: CPU GPU only "
                "and silently falls back to slower CPU on --backend npu — keep --backend gpu "
                "(33.8 tok/s on M5) until a *_coreai_*.litertlm MedGemma export ships."
            )
        return RuntimeRecommendation(
            resolved_model="e4b",
            modality=modality,
            need_tools=need_tools,
            memory_safety="GO" if ram >= 8 else "WARN",
            primary_runtime="litert-lm (4/8-bit .litertlm)",
            primary_model_id="litert-community/medgemma-2-e4b-it-litert-lm",
            primary_launch_cmd=(
                "litert-lm serve --host 127.0.0.1 --port 9379"
                if modality == "text"
                else "litert-lm run medgemma-2-e4b-it --backend=gpu --vision-backend=gpu "
                "--attachment <image>"
            ),
            expected_ram_gb="3.18-3.21 GB",
            expected_perf="13.3-15.7 tok/s text; 11.7-14.8s imaging cold CLI (M5)",
            fallback_runtime="llama-server (GGUF Q4_K_M + mmproj)",
            fallback_launch_cmd=(
                "llama-server -m <path/medgemma-2-E4B-it-Q4_K_M.gguf> "
                "--mmproj <path/mmproj-medgemma-2-E4B-it-Q8_0.gguf> -ngl 99 --jinja"
            ),
            rationale=(
                f"On {ram:.0f} GiB hosts, LiteRT-LM E4B runs comfortably in ~3.2 GB RAM with "
                "verified tool calling and 4/4 medical imaging parity."
            ),
            advisories=advisories,
        )

    # 16+ GB with tools, or 24+ GB E4B: llama-server Q8_0 + mmproj vs mlx-lm 8-bit
    if modality == "multimodal" or need_tools:
        return RuntimeRecommendation(
            resolved_model="e4b",
            modality=modality,
            need_tools=need_tools,
            memory_safety="GO",
            primary_runtime="llama-server (GGUF Q8_0 + mmproj Q8_0, --jinja)",
            primary_model_id="ggml-org/medgemma-2-E4B-it-GGUF (Q8_0 + mmproj)",
            primary_launch_cmd=(
                "llama-server -m <path/medgemma-2-E4B-it-Q8_0.gguf> "
                "--mmproj <path/mmproj-medgemma-2-E4B-it-Q8_0.gguf> -ngl 99 -c 8192 --jinja"
            ),
            expected_ram_gb="6.62-6.71 GB RSS",
            expected_perf="220-335 prefill / 12.8-16.6 decode tok/s across 4 imaging modalities",
            fallback_runtime="litert-lm (4/8-bit .litertlm, ~3.2 GB)",
            fallback_launch_cmd="litert-lm serve --host 127.0.0.1 --port 9379",
            rationale=(
                "On 16-32+ GiB Macs needing multimodal OpenAI API or tool calling with E4B, "
                "llama-server Q8_0 + mmproj combines high-precision 8-bit weights with 4/4 "
                "medical imaging parity in ~6.7 GB RSS."
            ),
            advisories=advisories,
        )

    return RuntimeRecommendation(
        resolved_model="e4b",
        modality=modality,
        need_tools=need_tools,
        memory_safety="GO",
        primary_runtime="mlx-lm (MLX 8-bit)",
        primary_model_id="nativ-community/medgemma-2-E4B-it-8bit",
        primary_launch_cmd=(
            "mlx_lm.generate --model nativ-community/medgemma-2-E4B-it-8bit --max-tokens 1024"
        ),
        expected_ram_gb="8.12-8.16 GB Metal",
        expected_perf="115-132 prefill / 15.3-17.1 decode tok/s (text-only)",
        fallback_runtime="litert-lm (4/8-bit .litertlm, ~3.2 GB)",
        fallback_launch_cmd="litert-lm serve --host 127.0.0.1 --port 9379",
        rationale=(
            "For text-only E4B on 24+ GiB Macs, 8-bit MLX gives top E4B decode speed and "
            "near-bf16 fidelity; switch to llama-server + mmproj for medical imaging."
        ),
        advisories=advisories,
    )


def check_huggingface(skip_network: bool) -> list[CheckResult]:
    results: list[CheckResult] = []
    if skip_network:
        results.append(
            CheckResult("huggingface", "HF Auth & Gated Models", "SKIP", "--offline set")
        )
        return results

    api = HfApi()
    try:
        who = api.whoami()
        username = who.get("name") or who.get("fullname") or "authenticated"
        results.append(
            CheckResult("huggingface", "HF Auth", "PASS", f"Authenticated as {username}")
        )
    except Exception as exc:  # noqa: BLE001
        results.append(
            CheckResult(
                "huggingface",
                "HF Auth",
                "FAIL",
                f"Not authenticated ({type(exc).__name__})",
            )
        )
        return results

    for repo_id in GATED_MODELS:
        try:
            info = api.model_info(repo_id)
            sha = (info.sha or "")[:10]
            results.append(CheckResult("huggingface", repo_id, "PASS", f"Accessible (rev {sha})"))
        except GatedRepoError:
            results.append(
                CheckResult(
                    "huggingface",
                    repo_id,
                    "FAIL",
                    "Gated — accept HAI-DEF terms on Hugging Face",
                )
            )
        except RepositoryNotFoundError:
            results.append(
                CheckResult("huggingface", repo_id, "FAIL", "Repository not found or no access")
            )
        except HfHubHTTPError as exc:
            code = exc.response.status_code
            results.append(CheckResult("huggingface", repo_id, "FAIL", f"HTTP error: {code}"))
        except Exception as exc:  # noqa: BLE001
            results.append(
                CheckResult("huggingface", repo_id, "WARN", f"Check error: {type(exc).__name__}")
            )

    return results


def render_table(results: list[CheckResult]) -> None:
    console = Console()
    table = Table(title="MedGemma 2 Local Preflight Report", show_lines=False)
    table.add_column("Category", style="cyan", no_wrap=True)
    table.add_column("Check", style="bold")
    table.add_column("Status", no_wrap=True)
    table.add_column("Detail")

    style_map = {"PASS": "green", "WARN": "yellow", "FAIL": "red", "SKIP": "dim"}
    for item in results:
        color = style_map[item.status]
        table.add_row(item.category, item.name, f"[{color}]{item.status}[/{color}]", item.detail)

    console.print(table)


def render_recommendation(rec: RuntimeRecommendation) -> None:
    console = Console()
    border = {"GO": "green", "WARN": "yellow", "NO-GO": "red"}[rec.memory_safety]
    adv_lines = "\n".join(f"  • {a}" for a in rec.advisories)
    body = (
        f"[bold]Target:[/bold] MedGemma 2 {rec.resolved_model.upper()} · "
        f"modality={rec.modality} · need_tools={rec.need_tools}\n"
        f"[bold]Memory Safety:[/bold] {rec.memory_safety}\n\n"
        f"[bold cyan]Primary Runtime:[/bold cyan] {rec.primary_runtime}\n"
        f"[bold]Model:[/bold] {rec.primary_model_id}\n"
        f"[bold]Expected RAM / Perf:[/bold] {rec.expected_ram_gb} · {rec.expected_perf}\n"
        f"[bold]Launch:[/bold] {rec.primary_launch_cmd}\n\n"
        f"[bold]Fallback:[/bold] {rec.fallback_runtime}\n"
        f"[bold]Fallback Cmd:[/bold] {rec.fallback_launch_cmd}\n\n"
        f"[bold]Rationale:[/bold] {rec.rationale}\n\n"
        f"[bold]Operational Advisories:[/bold]\n{adv_lines}"
    )
    console.print(Panel(body, title="Hardware-Aware Runtime Recommendation", border_style=border))


def main() -> int:
    parser = argparse.ArgumentParser(
        description="MedGemma 2 local readiness preflight & runtime recommender."
    )
    parser.add_argument("--offline", action="store_true", help="Skip Hugging Face network checks.")
    parser.add_argument("--json", action="store_true", help="Print JSON report to stdout.")
    parser.add_argument("--output", type=Path, help="Optional path to write JSON report.")
    parser.add_argument(
        "--recommend",
        action="store_true",
        help="Emit a hardware-aware local serving recommendation.",
    )
    parser.add_argument(
        "--model",
        choices=("auto", "e4b", "26b"),
        default="auto",
        help="Model size for --recommend (default: auto).",
    )
    parser.add_argument(
        "--modality",
        choices=("text", "multimodal"),
        default="text",
        help="Workload modality for --recommend (default: text).",
    )
    parser.add_argument(
        "--need-tools",
        action="store_true",
        help="Prioritize OpenAI-compatible servers with verified structured tool calling.",
    )
    args = parser.parse_args()

    profile, host_results = probe_host_profile()
    results = [*host_results, *check_huggingface(skip_network=args.offline)]

    rec: RuntimeRecommendation | None = None
    if args.recommend:
        rec = recommend_runtime(
            profile,
            model=args.model,
            modality=args.modality,
            need_tools=args.need_tools,
        )

    payload: dict[str, object] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "summary": {
            s: sum(1 for r in results if r.status == s) for s in ("PASS", "WARN", "FAIL", "SKIP")
        },
        "checks": [asdict(r) for r in results],
    }
    if rec is not None:
        payload["recommendation"] = asdict(rec)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        render_table(results)
        if rec is not None:
            render_recommendation(rec)

    summary = payload["summary"]
    assert isinstance(summary, dict)
    return 1 if summary["FAIL"] > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
