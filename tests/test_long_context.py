"""Unit tests for benchmarks/bench_long_context.py (medgemma-a51.2).

Verifies deterministic zero-PHI synthetic EHR note generation at ~100 / ~2,000 /
~4,000 token targets, SSE/CLI metric parsers, and JSON/CSV/Markdown report
rendering completely offline without loading any live model.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.bench_long_context import (  # noqa: E402
    CSV_FIELDS,
    HANDOFF_QUESTION,
    SUPPORTED_RUNTIMES,
    TIER_TARGETS,
    generate_synthetic_ehr_prompt,
    main,
    parse_csv_selection,
    parse_mlx_output,
    parse_sse_stream,
    parse_turbo_cli_output,
    write_outputs,
)


def test_deterministic_byte_for_byte_generation() -> None:
    for tier in ("short", "medium", "long"):
        first = generate_synthetic_ehr_prompt(tier)
        second = generate_synthetic_ehr_prompt(tier)
        assert first.prompt == second.prompt
        assert first.sha256 == second.sha256
        assert first.approx_tokens == second.approx_tokens
        assert first.char_count == second.char_count
        assert first.word_count == second.word_count


def test_monotonically_increasing_lengths_and_token_targets() -> None:
    short = generate_synthetic_ehr_prompt("short")
    medium = generate_synthetic_ehr_prompt("medium")
    long = generate_synthetic_ehr_prompt("long")

    # Monotonicity across chars, words, and estimated tokens
    assert short.char_count < medium.char_count < long.char_count
    assert short.word_count < medium.word_count < long.word_count
    assert short.approx_tokens < medium.approx_tokens < long.approx_tokens

    # Target calibration (~100, ~2,000, ~4,000 tokens)
    assert 80 <= short.approx_tokens <= 150
    assert 1800 <= medium.approx_tokens <= 2200
    assert 3750 <= long.approx_tokens <= 4250


def test_shared_handoff_question_and_distinct_tier_prefixes() -> None:
    prompts = {t: generate_synthetic_ehr_prompt(t) for t in ("short", "medium", "long")}
    for tier, fx in prompts.items():
        assert fx.prompt.endswith(HANDOFF_QUESTION)
        assert fx.handoff_question == HANDOFF_QUESTION
        assert f"TIER: {tier}" in fx.prompt.splitlines()[0]

    first_lines = {fx.prompt.splitlines()[0] for fx in prompts.values()}
    assert len(first_lines) == 3


def test_zero_phi_and_non_diagnostic_framing() -> None:
    ssn_re = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
    email_re = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
    phone_re = re.compile(r"\b\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b")

    for tier in ("short", "medium", "long"):
        fx = generate_synthetic_ehr_prompt(tier)
        assert "ZERO-PHI" in fx.prompt
        assert "SYNTHETIC" in fx.prompt.upper()
        assert "Non-Diagnostic" in fx.prompt
        assert "Clinician Verification Required" in fx.prompt
        assert not ssn_re.search(fx.prompt)
        assert not email_re.search(fx.prompt)
        assert not phone_re.search(fx.prompt)


def test_invalid_tier_raises_value_error() -> None:
    with pytest.raises(ValueError, match="Unsupported tier"):
        generate_synthetic_ehr_prompt("extra-large")


def test_parse_sse_stream_captures_ttft_usage_and_timings() -> None:
    timestamps = iter([10.42, 11.85])

    def fake_clock() -> float:
        return next(timestamps)

    sse_lines = [
        'data: {"choices": [{"delta": {"role": "assistant"}}]}\n',
        'data: {"choices": [{"delta": {"reasoning_content": "Reviewing labs..."}}]}\n',
        'data: {"choices": [{"delta": {"content": "1. CKD stage 3b."}}]}\n',
        (
            'data: {"choices": [{"delta": {"content": " 2. Verify metformin."}}], '
            '"usage": {"prompt_tokens": 2012, "completion_tokens": 48}, '
            '"timings": {"prompt_n": 2012, "prompt_per_second": 480.5, '
            '"predicted_n": 48, "predicted_per_second": 32.1}}\n'
        ),
        "data: [DONE]\n",
    ]
    parsed = parse_sse_stream(sse_lines, t0=10.0, clock=fake_clock)
    assert parsed["ttft_s"] == pytest.approx(0.42)
    assert parsed["total_latency_s"] == pytest.approx(1.85)
    assert parsed["reasoning_content"] == "Reviewing labs..."
    assert parsed["content"] == "1. CKD stage 3b. 2. Verify metformin."
    assert parsed["usage"]["prompt_tokens"] == 2012
    assert parsed["timings"]["predicted_per_second"] == 32.1


def test_parse_mlx_and_turbo_cli_outputs() -> None:
    mlx_out = (
        "Summary output...\n"
        "Prompt: 2048 tokens, 512.000 tokens-per-sec\n"
        "Generation: 120 tokens, 44.500 tokens-per-sec\n"
        "Peak memory: 14.82 GB\n"
    )
    parsed_mlx = parse_mlx_output(mlx_out)
    assert parsed_mlx["prompt_tokens"] == 2048
    assert parsed_mlx["completion_tokens"] == 120
    assert parsed_mlx["prefill_tok_s"] == 512.0
    assert parsed_mlx["decode_tok_s"] == 44.5
    assert parsed_mlx["peak_ram_gb"] == 14.82
    assert parsed_mlx["ttft_s"] == 4.0

    turbo_out = (
        "prompt_tokens=2010 generated_tokens=96\n"
        "prefill: 145.2 tok/s | decode: 20.4 tok/s\n"
        "ttft: 13850 ms | peak footprint: 2.15 GiB\n"
    )
    parsed_turbo = parse_turbo_cli_output(turbo_out)
    assert parsed_turbo["prompt_tokens"] == 2010
    assert parsed_turbo["completion_tokens"] == 96
    assert parsed_turbo["prefill_tok_s"] == 145.2
    assert parsed_turbo["decode_tok_s"] == 20.4
    assert parsed_turbo["ttft_s"] == 13.85
    assert parsed_turbo["peak_ram_gb"] == 2.15


def test_write_outputs_renders_json_csv_and_markdown(tmp_path: Path) -> None:
    fixtures = [generate_synthetic_ehr_prompt(t) for t in ("short", "medium", "long")]
    ts = datetime(2026, 12, 8, 12, 0, 0, tzinfo=timezone.utc)
    report = {
        "benchmark": "medgemma-a51.2-long-context-ttft",
        "timestamp_utc": ts.isoformat(),
        "host": {
            "cpu": "Apple M5 (Synthetic Test)",
            "os": "macOS-26.0-arm64",
            "unified_ram_gib": 32.0,
        },
        "max_tokens": 512,
        "fixtures": [
            {
                "tier": fx.tier,
                "target_tokens": fx.target_tokens,
                "approx_tokens": fx.approx_tokens,
                "char_count": fx.char_count,
                "word_count": fx.word_count,
                "sha256": fx.sha256,
            }
            for fx in fixtures
        ],
        "rows": [
            {
                "runtime": "llama-26b",
                "model": "medgemma-2-26B-A4B-it-Q4_K_M.gguf",
                "tier": "short",
                "target_tokens": 100,
                "approx_prompt_tokens": fixtures[0].approx_tokens,
                "prompt_tokens": 145,
                "completion_tokens": 110,
                "ttft_s": 0.40,
                "total_latency_s": 3.85,
                "prefill_tok_s": 362.5,
                "decode_tok_s": 31.9,
                "peak_ram_gb": 17.2,
                "memory_pressure_before": 68,
                "memory_pressure_after": 61,
                "status": "PASS",
                "notes": "",
            },
            {
                "runtime": "llama-26b",
                "model": "medgemma-2-26B-A4B-it-Q4_K_M.gguf",
                "tier": "medium",
                "target_tokens": 2000,
                "approx_prompt_tokens": fixtures[1].approx_tokens,
                "prompt_tokens": 2040,
                "completion_tokens": 115,
                "ttft_s": 4.20,
                "total_latency_s": 7.90,
                "prefill_tok_s": 485.7,
                "decode_tok_s": 31.1,
                "peak_ram_gb": 17.6,
                "memory_pressure_before": 61,
                "memory_pressure_after": 59,
                "status": "PASS",
                "notes": "",
            },
            {
                "runtime": "llama-26b",
                "model": "medgemma-2-26B-A4B-it-Q4_K_M.gguf",
                "tier": "long",
                "target_tokens": 4000,
                "approx_prompt_tokens": fixtures[2].approx_tokens,
                "prompt_tokens": 4080,
                "completion_tokens": 118,
                "ttft_s": 8.80,
                "total_latency_s": 12.60,
                "prefill_tok_s": 463.6,
                "decode_tok_s": 31.0,
                "peak_ram_gb": 18.1,
                "memory_pressure_before": 59,
                "memory_pressure_after": 57,
                "status": "PASS",
                "notes": "",
            },
        ],
    }

    json_path, csv_path, md_path = write_outputs(report, tmp_path, ts)
    assert json_path.name == "bench_long_context_20261208T120000Z.json"
    assert csv_path.name == "bench_long_context.csv"
    assert md_path.name == "bench_long_context.md"

    loaded_json = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(loaded_json["rows"]) == 3
    assert loaded_json["benchmark"] == "medgemma-a51.2-long-context-ttft"

    with csv_path.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        assert tuple(reader.fieldnames or ()) == CSV_FIELDS
        csv_rows = list(reader)
        assert len(csv_rows) == 3
        assert [r["tier"] for r in csv_rows] == ["short", "medium", "long"]
        assert csv_rows[2]["ttft_s"] == "8.8"

    md_text = md_path.read_text(encoding="utf-8")
    assert "Long-Context EHR Prefill & TTFT Scaling Benchmark" in md_text
    assert "zero real PHI" in md_text
    assert "| **llama-26b** | `short` |" in md_text
    assert "| **llama-26b** | `long` |" in md_text
    assert "TTFT Scaling Ratios" in md_text
    assert "`22.0x`" in md_text


def test_parse_csv_selection_and_dry_run_cli() -> None:
    assert parse_csv_selection("mlx-lm,llama-26b,mlx-lm", SUPPORTED_RUNTIMES, "--runtimes") == [
        "mlx-lm",
        "llama-26b",
    ]
    assert parse_csv_selection("short,long", tuple(TIER_TARGETS.keys()), "--tiers") == [
        "short",
        "long",
    ]
    with pytest.raises(ValueError, match="Unsupported --runtimes"):
        parse_csv_selection("unknown-rt", SUPPORTED_RUNTIMES, "--runtimes")

    rc = main(["--runtimes", "mlx-lm,llama-26b", "--tiers", "short,medium,long", "--dry-run"])
    assert rc == 0
