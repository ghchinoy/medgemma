"""Host memory-footprint & runtime-version telemetry helpers for MedGemma 2 benchmarks.

On macOS Apple Silicon, `ps -o rss=` excludes Metal GPU residency sets allocated via
IOAccelerator/mmap, which can severely under-report unified RAM usage for large quantized
GGUF models (e.g., reporting ~5.2 GB RSS for a ~22.6 GB Q6_K model).

This module reads the kernel's `rusage_info_v4` (`ri_phys_footprint` and
`ri_lifetime_max_phys_footprint`) via `libSystem.B.dylib`'s `proc_pid_rusage` without
requiring elevated privileges, alongside standard `ps -o rss=` and CLI version probes.
"""

from __future__ import annotations

import ctypes
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

RUSAGE_INFO_V4 = 4
_BYTES_PER_GIB = 1024**3


class RusageInfoV4(ctypes.Structure):
    """Exact macOS `<sys/resource.h>` `struct rusage_info_v4` layout."""

    _fields_ = [
        ("ri_uuid", ctypes.c_uint8 * 16),
        ("ri_user_time", ctypes.c_uint64),
        ("ri_system_time", ctypes.c_uint64),
        ("ri_pkg_idle_wkups", ctypes.c_uint64),
        ("ri_interrupt_wkups", ctypes.c_uint64),
        ("ri_pageins", ctypes.c_uint64),
        ("ri_wired_size", ctypes.c_uint64),
        ("ri_resident_size", ctypes.c_uint64),
        ("ri_phys_footprint", ctypes.c_uint64),
        ("ri_proc_start_abstime", ctypes.c_uint64),
        ("ri_proc_exit_abstime", ctypes.c_uint64),
        ("ri_child_user_time", ctypes.c_uint64),
        ("ri_child_system_time", ctypes.c_uint64),
        ("ri_child_pkg_idle_wkups", ctypes.c_uint64),
        ("ri_child_interrupt_wkups", ctypes.c_uint64),
        ("ri_child_pageins", ctypes.c_uint64),
        ("ri_child_elapsed_abstime", ctypes.c_uint64),
        ("ri_diskio_bytesread", ctypes.c_uint64),
        ("ri_diskio_byteswritten", ctypes.c_uint64),
        ("ri_cpu_time_qos_default", ctypes.c_uint64),
        ("ri_cpu_time_qos_maintenance", ctypes.c_uint64),
        ("ri_cpu_time_qos_background", ctypes.c_uint64),
        ("ri_cpu_time_qos_utility", ctypes.c_uint64),
        ("ri_cpu_time_qos_legacy", ctypes.c_uint64),
        ("ri_cpu_time_qos_user_initiated", ctypes.c_uint64),
        ("ri_cpu_time_qos_user_interactive", ctypes.c_uint64),
        ("ri_billed_system_time", ctypes.c_uint64),
        ("ri_serviced_system_time", ctypes.c_uint64),
        ("ri_logical_writes", ctypes.c_uint64),
        ("ri_lifetime_max_phys_footprint", ctypes.c_uint64),
        ("ri_instructions", ctypes.c_uint64),
        ("ri_cycles", ctypes.c_uint64),
        ("ri_billed_energy", ctypes.c_uint64),
        ("ri_serviced_energy", ctypes.c_uint64),
        ("ri_interval_max_phys_footprint", ctypes.c_uint64),
        ("ri_runnable_time", ctypes.c_uint64),
    ]


def _read_darwin_footprint(pid: int) -> tuple[float | None, float | None]:
    """Return `(phys_footprint_gb, lifetime_max_phys_footprint_gb)` on macOS."""
    if sys.platform != "darwin" or pid <= 0:
        return None, None
    try:
        lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        info = RusageInfoV4()
        rc = lib.proc_pid_rusage(
            ctypes.c_int(pid), ctypes.c_int(RUSAGE_INFO_V4), ctypes.byref(info)
        )
        if rc != 0:
            return None, None
        cur_gb = round(info.ri_phys_footprint / _BYTES_PER_GIB, 2)
        peak_gb = round(info.ri_lifetime_max_phys_footprint / _BYTES_PER_GIB, 2)
        return cur_gb, peak_gb
    except OSError:
        return None, None


def poll_rss_gb(pid: int) -> float | None:
    """Return process RSS in GiB via `ps -o rss=` (or None if unavailable)."""
    if pid <= 0:
        return None
    try:
        proc = subprocess.run(
            ["ps", "-o", "rss=", "-p", str(pid)],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        out = (proc.stdout or "").strip()
        if proc.returncode == 0 and out.isdigit():
            return round(int(out) / (1024 * 1024), 2)
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        pass
    return None


def poll_process_memory_gb(pid: int) -> dict[str, float | None]:
    """Return RSS plus macOS kernel physical/Metal footprint for `pid` in GiB."""
    rss_gb = poll_rss_gb(pid)
    cur_fp_gb, peak_fp_gb = _read_darwin_footprint(pid)
    return {
        "rss_gb": rss_gb,
        "phys_footprint_gb": cur_fp_gb,
        "peak_footprint_gb": peak_fp_gb,
    }


def effective_peak_mem_gb(
    rss_gb: float | None,
    peak_footprint_gb: float | None,
) -> float | None:
    """Return the higher of RSS and kernel `phys_footprint` to avoid Metal under-reporting."""
    candidates = [v for v in (rss_gb, peak_footprint_gb) if v is not None and v > 0]
    return max(candidates) if candidates else None


def _sanitize_version(raw: str) -> str:
    """Strip personal home paths and collapse to a single concise version line."""
    home = str(Path.home())
    first_line = next((line.strip() for line in raw.splitlines() if line.strip()), "")
    if home and home in first_line:
        first_line = first_line.replace(home, "~")
    return re.sub(r"\s+", " ", first_line)[:120]


def probe_runtime_versions() -> dict[str, str | None]:
    """Return concise version strings for installed local MedGemma runtimes."""
    probes: list[tuple[str, list[str]]] = [
        ("litert_lm", ["litert-lm", "--version"]),
        ("llama_server", ["llama-server", "--version"]),
        ("mlx_lm", ["mlx_lm", "--version"]),
    ]
    versions: dict[str, str | None] = {}
    for key, cmd in probes:
        if not shutil.which(cmd[0]):
            versions[key] = None
            continue
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=5, check=False)
            combined = proc.stdout or proc.stderr or ""
            cleaned = _sanitize_version(combined)
            versions[key] = cleaned or None
        except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
            versions[key] = None
    return versions


def format_runtime_versions(versions: dict[str, Any]) -> str:
    """Format a compact one-line runtime version summary for Markdown receipts."""
    parts = [f"`{k}={v}`" for k, v in versions.items() if v]
    return " · ".join(parts) if parts else "not detected"
