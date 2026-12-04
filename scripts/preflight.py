#!/usr/bin/env python3
"""Preflight readiness check for MedGemma 2 local Apple Silicon development.

Verifies:
1. Host hardware, unified memory, memory_pressure, and competing model servers.
2. Local CLI runtimes (litert-lm, llama-server, mlx_lm, mlx_vlm, typst, hf, uv).
3. Sibling project directories (turbo-fieldfare-dgem, localmgr, knot-taxonomies)
   and LocalMgr gateway availability (http://127.0.0.1:4891/v1/models).
4. Hugging Face authentication and gated access to MedGemma 2 repositories.
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from huggingface_hub import HfApi
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError
from rich.console import Console
from rich.table import Table

Status = Literal["PASS", "WARN", "FAIL", "SKIP"]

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


def check_host() -> list[CheckResult]:
    results: list[CheckResult] = []
    arch = platform.machine()
    rc, brand = _run_cmd(["sysctl", "-n", "machdep.cpu.brand_string"])
    cpu_desc = brand if rc == 0 and brand else arch

    rc_mem, mem_raw = _run_cmd(["sysctl", "-n", "hw.memsize"])
    if rc_mem == 0 and mem_raw.isdigit():
        mem_gib = int(mem_raw) / (1024**3)
        mem_status: Status = "PASS" if mem_gib >= 24 else ("WARN" if mem_gib >= 12 else "FAIL")
        mem_detail = f"{mem_gib:.0f} GiB unified RAM ({cpu_desc}, {platform.platform()})"
    else:
        mem_status = "WARN"
        mem_detail = f"Unable to read hw.memsize ({cpu_desc})"
    results.append(CheckResult("host", "Hardware & RAM", mem_status, mem_detail))

    rc_mp, mp_out = _run_cmd(["memory_pressure", "-Q"])
    if rc_mp == 0 and mp_out:
        first_line = mp_out.splitlines()[-1].strip()
        mp_status: Status = "PASS" if "free percentage" in first_line.lower() else "WARN"
        results.append(CheckResult("host", "memory_pressure", mp_status, first_line))
    else:
        results.append(CheckResult("host", "memory_pressure", "WARN", mp_out or "unavailable"))

    rc_ps, ps_out = _run_cmd(
        ["pgrep", "-fl", "TurboFieldfare|llama-server|mlx_lm|litert-lm|diffgemma"]
    )
    if rc_ps == 0 and ps_out:
        procs = "; ".join(ps_out.splitlines()[:4])
        results.append(
            CheckResult("host", "Competing servers", "WARN", f"Active: {procs}")
        )
    else:
        results.append(
            CheckResult("host", "Competing servers", "PASS", "None running (clean benchmark host)")
        )

    return results


def check_runtimes() -> list[CheckResult]:
    results: list[CheckResult] = []
    for binary in CLI_RUNTIMES:
        found = shutil.which(binary)
        if found:
            home_str = str(Path.home())
            display = found.replace(home_str, "~", 1) if found.startswith(home_str) else found
            results.append(CheckResult("runtime", binary, "PASS", display))
        else:
            status: Status = "WARN" if binary in {"mlx_vlm.generate", "llama-cli"} else "FAIL"
            results.append(CheckResult("runtime", binary, status, "not found on PATH"))
    return results


def check_siblings() -> list[CheckResult]:
    results: list[CheckResult] = []
    home = Path.home()
    for label, rel in SIBLING_REPOS:
        path = home / rel
        if path.exists():
            extra = ""
            if label == "turbo-fieldfare-dgem":
                built = path / ".build" / "release" / "TurboFieldfareServer"
                extra = (
                    " (release binary built)"
                    if built.exists()
                    else " (source present; not built)"
                )
            results.append(CheckResult("sibling", label, "PASS", f"~/{rel}{extra}"))
        else:
            results.append(CheckResult("sibling", label, "WARN", f"~/{rel} not found"))

    # Probe LocalMgr OpenAI-compatible gateway (non-blocking)
    try:
        with urllib.request.urlopen("http://127.0.0.1:4891/v1/models", timeout=1.5) as resp:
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

    return results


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
            results.append(
                CheckResult("huggingface", repo_id, "PASS", f"Accessible (rev {sha})")
            )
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


def main() -> int:
    parser = argparse.ArgumentParser(description="MedGemma 2 local readiness preflight check.")
    parser.add_argument("--offline", action="store_true", help="Skip Hugging Face network checks.")
    parser.add_argument("--json", action="store_true", help="Print JSON report to stdout.")
    parser.add_argument("--output", type=Path, help="Optional path to write JSON report.")
    args = parser.parse_args()

    results = [
        *check_host(),
        *check_runtimes(),
        *check_siblings(),
        *check_huggingface(skip_network=args.offline),
    ]

    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "summary": {
            s: sum(1 for r in results if r.status == s) for s in ("PASS", "WARN", "FAIL", "SKIP")
        },
        "checks": [asdict(r) for r in results],
    }

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        render_table(results)

    return 1 if payload["summary"]["FAIL"] > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
