"""Unit tests for benchmark host telemetry helpers and CLI/report hardening."""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks import bench_e4b, feasibility_26b  # noqa: E402
from benchmarks._host_metrics import (  # noqa: E402
    RusageInfoV4,
    effective_peak_mem_gb,
    format_runtime_versions,
    poll_process_memory_gb,
    probe_runtime_versions,
)


def test_rusage_info_v4_exact_darwin_field_offsets() -> None:
    assert RusageInfoV4.ri_phys_footprint.offset == 72
    assert RusageInfoV4.ri_lifetime_max_phys_footprint.offset == 240
    assert ctypes.sizeof(RusageInfoV4) == 296


def test_poll_process_memory_gb_self_and_invalid_pid() -> None:
    mem = poll_process_memory_gb(os.getpid())
    assert mem["rss_gb"] is None or mem["rss_gb"] >= 0.0
    if sys.platform == "darwin":
        assert mem["phys_footprint_gb"] is not None
        assert mem["peak_footprint_gb"] is not None
        assert mem["peak_footprint_gb"] >= mem["phys_footprint_gb"]

    invalid = poll_process_memory_gb(-1)
    assert invalid == {"rss_gb": None, "phys_footprint_gb": None, "peak_footprint_gb": None}


def test_effective_peak_mem_gb_prefers_kernel_footprint_over_underreported_rss() -> None:
    # Mirrors 26B Q6_K on macOS where ps -o rss= reported 5.2 GB vs ~22.6 GB unified footprint
    assert effective_peak_mem_gb(5.2, 22.6) == 22.6
    assert effective_peak_mem_gb(8.61, 8.4) == 8.61
    assert effective_peak_mem_gb(14.4, None) == 14.4
    assert effective_peak_mem_gb(None, None) is None


def test_probe_runtime_versions_sanitized() -> None:
    versions = probe_runtime_versions()
    assert set(versions.keys()) == {"litert_lm", "llama_server", "mlx_lm"}
    home = str(Path.home())
    for val in versions.values():
        if val is not None:
            assert home not in val
    formatted = format_runtime_versions({"litert_lm": "0.20.1", "mlx_lm": None})
    assert "`litert_lm=0.20.1`" in formatted
    assert "mlx_lm" not in formatted


def test_bench_e4b_cli_defaults_and_staging_flags() -> None:
    parser = bench_e4b.build_arg_parser()
    defaults = parser.parse_args([])
    assert defaults.max_tokens == 2048
    assert defaults.vision_max_tokens == 3072
    assert defaults.litert_vision_mode == "both"
    assert defaults.skip_litert is False
    assert defaults.skip_llama is False
    assert defaults.skip_mlx is False
    assert defaults.skip_localmgr is False

    staged = parser.parse_args(
        [
            "--skip-litert",
            "--skip-mlx",
            "--max-tokens",
            "1024",
            "--vision-max-tokens",
            "4096",
            "--litert-vision-mode",
            "serve",
        ]
    )
    assert staged.skip_litert is True
    assert staged.skip_mlx is True
    assert staged.skip_llama is False
    assert staged.max_tokens == 1024
    assert staged.vision_max_tokens == 4096
    assert staged.litert_vision_mode == "serve"


def test_bench_e4b_litert_vision_payload_and_truncation_status() -> None:
    payload = bench_e4b.build_litert_vision_payload(
        model_id="medgemma-2-e4b-it",
        data_url="data:image/png;base64,AAAA",
        prompt="Describe CXR findings.",
    )
    assert payload["max_tokens"] >= 3072
    user_content = payload["messages"][1]["content"]
    assert user_content[0]["type"] == "image_url"
    assert user_content[1]["type"] == "text"

    assert bench_e4b.classify_completion_status("Clear lungs.", "stop") == "PASS"
    assert bench_e4b.classify_completion_status("Truncated JSON {", "length") == "WARN"
    assert bench_e4b.classify_completion_status("   ", "stop") == "WARN"


def test_feasibility_26b_cli_defaults_and_custom_quant_mmproj() -> None:
    parser = feasibility_26b.build_arg_parser()
    defaults = parser.parse_args([])
    assert defaults.max_tokens == 2048
    assert defaults.gguf_file == "medgemma-2-26B-A4B-it-Q4_K_M.gguf"
    assert defaults.mmproj_file is None

    custom = parser.parse_args(
        [
            "--skip-mlx",
            "--gguf-file",
            "medgemma-2-26B-A4B-it-Q6_K.gguf",
            "--mmproj-file",
            "mmproj-medgemma-2-26B-A4B-it-Q8_0.gguf",
        ]
    )
    assert custom.skip_mlx is True
    assert custom.gguf_file == "medgemma-2-26B-A4B-it-Q6_K.gguf"
    assert custom.mmproj_file == "mmproj-medgemma-2-26B-A4B-it-Q8_0.gguf"
    assert feasibility_26b._quant_label_from_filename(custom.gguf_file) == "Q6_K"


def test_feasibility_26b_write_markdown_renders_q6k_and_vision(tmp_path: Path) -> None:
    report = {
        "timestamp_utc": "2026-12-15T16:17:14+00:00",
        "host": {"cpu": "Apple M4 Pro", "unified_ram_gib": 48.0, "os": "macOS-27.2.1"},
        "runtime_versions": {"llama_server": "version: 9860 (fdb1db877)", "mlx_lm": "0.32.2"},
        "runtimes": {
            "turbo_fieldfare": {
                "source_repo": "nativ-community/medgemma-2-26B-A4B-it-4bit",
                "index_sha256": "abc123",
                "medgemma_tensor_count": 1695,
                "gemma4_tensor_count": 1697,
                "missing_keys_vs_gemma4": ["k1", "k2"],
                "expected_ram_gib": "~2.1 GiB",
                "verdict": "CONDITIONAL GO",
                "notes": "Parity verified.",
            },
            "llama_server": {
                "quant": "Q6_K",
                "mmproj": (
                    "ggml-org/medgemma-2-26B-A4B-it-GGUF/mmproj-medgemma-2-26B-A4B-it-Q8_0.gguf"
                ),
                "peak_mem_gb": 22.6,
                "peak_rss_gb": 5.2,
                "peak_footprint_gb": 22.6,
                "prefill_tok_s": 203.38,
                "decode_tok_s": 46.87,
                "tool_call_supported": True,
                "verdict": "GO",
                "vision_rows": [
                    {
                        "case_id": "img_radiology_cxr",
                        "modality": "radiology",
                        "status": "PASS",
                        "latency_s": 15.18,
                        "prefill_tok_s": 207.2,
                        "decode_tok_s": 51.7,
                        "peak_mem_gb": 23.1,
                    }
                ],
            },
        },
    }
    md_path = tmp_path / "feasibility_26b.md"
    feasibility_26b.write_markdown(report, md_path)
    text = md_path.read_text(encoding="utf-8")
    assert "GGUF `Q6_K` + `mmproj`" in text
    assert "`22.6 GB`" in text
    assert "## 26B Multimodal Imaging" in text
    assert "`img_radiology_cxr`" in text
    assert "`llama_server=version: 9860 (fdb1db877)`" in text
