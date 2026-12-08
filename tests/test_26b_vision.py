"""Unit tests for benchmarks/bench_26b_vision.py (medgemma-a51.3).

Validates E4B baseline receipt loading, Gemma 4 multimodal payload construction
(`image_url` before `text`), side-by-side Markdown/CSV/JSON rendering, and
artifact download/proxy helpers without loading any model or running live inference.
"""

from __future__ import annotations

import csv
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.bench_26b_vision import (  # noqa: E402
    CSV_FIELDS,
    DEFAULT_MAX_TOKENS,
    EXPECTED_IMAGING_CASE_IDS,
    GGUF_26B_MMPROJ_FILE,
    GGUF_26B_MODEL_FILE,
    GGUF_26B_REPO,
    VARIANT_26B,
    VARIANT_E4B_LITERT,
    VARIANT_E4B_Q8,
    _ensure_loopback_no_proxy,
    build_comparison_rows,
    build_multimodal_payload,
    find_latest_e4b_baseline,
    load_e4b_imaging_baseline,
    locate_26b_artifacts,
    render_comparison_markdown,
    write_outputs,
)
from workflows.client import CLINICAL_SYSTEM_GUARDRAIL  # noqa: E402

REAL_CASES_PATH = REPO_ROOT / "benchmarks" / "cases" / "e4b_cases.json"
REAL_RESULTS_DIR = REPO_ROOT / "benchmarks" / "results"


def _sample_26b_rows() -> list[dict[str, Any]]:
    return [
        {
            "model_variant": VARIANT_26B,
            "runtime": "llama-server",
            "format": "GGUF Q4_K_M + mmproj Q8_0",
            "case_id": "img_radiology_cxr",
            "modality": "radiology",
            "status": "PASS",
            "latency_s": 54.2,
            "prefill_tok_s": 148.5,
            "decode_tok_s": 21.4,
            "peak_mem_gb": 17.85,
            "mp_before": 62,
            "mp_after": 39,
            "output_chars": 520,
            "output_preview": (
                "* **Lung Fields:** Clear bilateral lung fields without consolidation.\n"
                "* **Cardiomediastinal Silhouette:** Normal cardiothoracic ratio.\n"
                "* **Reminder:** Non-diagnostic observation; clinician verification required."
            ),
            "reasoning_chars": 84,
            "reasoning_preview": (
                "Inspect PA chest radiograph: check lung aeration, heart size, "
                "costophrenic angles."
            ),
        },
        {
            "model_variant": VARIANT_26B,
            "runtime": "llama-server",
            "format": "GGUF Q4_K_M + mmproj Q8_0",
            "case_id": "img_dermatology_nevus",
            "modality": "dermatology",
            "status": "PASS",
            "latency_s": 47.1,
            "prefill_tok_s": 152.0,
            "decode_tok_s": 22.1,
            "peak_mem_gb": 17.92,
            "mp_before": 39,
            "mp_after": 38,
            "output_chars": 490,
            "output_preview": (
                "* **Pattern:** Regular reticular pigment network with uniform mesh.\n"
                "* **Symmetry:** Broadly symmetric across two axes.\n"
                "* **Color:** Homogeneous light-to-medium brown; verify clinically."
            ),
            "reasoning_chars": 62,
            "reasoning_preview": (
                "Assess dermatoscopic pigment network regularity and color uniformity."
            ),
        },
        {
            "model_variant": VARIANT_26B,
            "runtime": "llama-server",
            "format": "GGUF Q4_K_M + mmproj Q8_0",
            "case_id": "img_pathology_histology",
            "modality": "pathology",
            "status": "PASS",
            "latency_s": 49.8,
            "prefill_tok_s": 149.3,
            "decode_tok_s": 21.9,
            "peak_mem_gb": 17.95,
            "mp_before": 38,
            "mp_after": 37,
            "output_chars": 540,
            "output_preview": (
                "* **Architecture:** Lobules of uniform polygonal cells divided by fibrous septa.\n"
                "* **Cytology:** Clear-to-pale cytoplasm with prominent central nucleoli.\n"
                "* **Stroma:** Lymphocytic infiltrate along septa; non-diagnostic review."
            ),
            "reasoning_chars": 71,
            "reasoning_preview": (
                "Evaluate H&E architecture, septa, lymphocytic infiltrate, and nuclear detail."
            ),
        },
        {
            "model_variant": VARIANT_26B,
            "runtime": "llama-server",
            "format": "GGUF Q4_K_M + mmproj Q8_0",
            "case_id": "img_ophthalmology_fundus",
            "modality": "ophthalmology",
            "status": "PASS",
            "latency_s": 45.6,
            "prefill_tok_s": 155.8,
            "decode_tok_s": 22.5,
            "peak_mem_gb": 17.95,
            "mp_before": 37,
            "mp_after": 36,
            "output_chars": 505,
            "output_preview": (
                "* **Optic Disc:** Sharp disc margins with physiologic cup-to-disc ratio.\n"
                "* **Macula:** Homogeneous foveal reflex without exudates or hemorrhage.\n"
                "* **Vessels:** Normal arteriovenous caliber; clinician verification needed."
            ),
            "reasoning_chars": 58,
            "reasoning_preview": (
                "Inspect optic disc margins, macular reflex, and vascular arcades."
            ),
        },
    ]


def test_multimodal_payload_places_image_before_text() -> None:
    data_url = "data:image/png;base64,iVBORw0KGgo="
    prompt = "Describe the key visible anatomic structures."
    payload = build_multimodal_payload(
        model=GGUF_26B_MODEL_FILE,
        prompt=prompt,
        image_data_url=data_url,
    )

    assert payload["model"] == GGUF_26B_MODEL_FILE
    assert payload["max_tokens"] == DEFAULT_MAX_TOKENS
    assert payload["max_tokens"] >= 1024
    assert payload["temperature"] == 0.0

    messages = payload["messages"]
    assert len(messages) == 2
    assert messages[0] == {"role": "system", "content": CLINICAL_SYSTEM_GUARDRAIL}
    assert messages[1]["role"] == "user"

    content = messages[1]["content"]
    assert isinstance(content, list)
    assert len(content) == 2
    # Gemma 4 invariant: image_url MUST appear before text
    assert content[0]["type"] == "image_url"
    assert content[0]["image_url"]["url"] == data_url
    assert content[1]["type"] == "text"
    assert content[1]["text"] == prompt


def test_find_latest_e4b_baseline_selects_newest_timestamp(tmp_path: Path) -> None:
    assert find_latest_e4b_baseline(tmp_path) is None

    older = tmp_path / "bench_e4b_20261201T100000Z.json"
    newer = tmp_path / "bench_e4b_20261204T213545Z.json"
    unrelated = tmp_path / "bench_26b_vision_20261208T000000Z.json"
    older.write_text("{}", encoding="utf-8")
    newer.write_text("{}", encoding="utf-8")
    unrelated.write_text("{}", encoding="utf-8")

    assert find_latest_e4b_baseline(tmp_path) == newer


def test_load_e4b_imaging_baseline_from_repo_receipt() -> None:
    baseline_path = find_latest_e4b_baseline(REAL_RESULTS_DIR)
    assert baseline_path is not None
    baseline = load_e4b_imaging_baseline(baseline_path)

    assert baseline["source_file"] == baseline_path.name
    assert baseline["timestamp_utc"] is not None
    assert set(baseline["litert_lm"].keys()) == set(EXPECTED_IMAGING_CASE_IDS)
    assert set(baseline["llama_q8"].keys()) == set(EXPECTED_IMAGING_CASE_IDS)

    # Confirm text cases and SKIP rows were excluded
    for cid in baseline["litert_lm"]:
        assert cid.startswith("img_")
    for cid in baseline["llama_q8"]:
        assert cid.startswith("img_")

    # Verify real excerpts are loaded
    assert "Lungs" in baseline["litert_lm"]["img_radiology_cxr"]["output_preview"]
    assert "Lung Fields" in baseline["llama_q8"]["img_radiology_cxr"]["output_preview"]


def test_write_outputs_renders_side_by_side_json_csv_and_markdown(tmp_path: Path) -> None:
    cases = json.loads(REAL_CASES_PATH.read_text(encoding="utf-8"))
    baseline_path = find_latest_e4b_baseline(REAL_RESULTS_DIR)
    assert baseline_path is not None
    baseline = load_e4b_imaging_baseline(baseline_path)

    rows_26b = _sample_26b_rows()
    comparison_rows = build_comparison_rows(rows_26b, baseline, cases)
    assert len(comparison_rows) == 12  # 4 modalities x 3 variants

    ts = datetime(2026, 12, 8, 6, 30, 0, tzinfo=timezone.utc)
    report = {
        "timestamp_utc": ts.isoformat(),
        "host": {
            "cpu": "Apple M5",
            "os": "macOS-26.7.3-arm64",
            "unified_ram_gib": 32.0,
        },
        "artifacts": {
            "repo": GGUF_26B_REPO,
            "model_file": GGUF_26B_MODEL_FILE,
            "mmproj_file": GGUF_26B_MMPROJ_FILE,
            "port": 8095,
            "max_tokens": 1024,
        },
        "e4b_baseline": baseline,
        "rows_26b": rows_26b,
        "comparison_rows": comparison_rows,
    }

    json_path, csv_path, md_path = write_outputs(report, tmp_path, ts, cases=cases)

    assert json_path == tmp_path / "bench_26b_vision_20261208T063000Z.json"
    assert csv_path == tmp_path / "bench_26b_vision.csv"
    assert md_path == tmp_path / "bench_26b_vision.md"

    # Validate JSON receipt
    parsed = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(parsed["rows_26b"]) == 4
    assert len(parsed["comparison_rows"]) == 12
    assert parsed["e4b_baseline"]["source_file"] == baseline_path.name

    # Validate CSV comparison output
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        csv_rows = list(csv.DictReader(fh))
    assert len(csv_rows) == 12
    assert list(csv_rows[0].keys()) == list(CSV_FIELDS)
    variants_seen = {r["model_variant"] for r in csv_rows}
    assert variants_seen == {VARIANT_26B, VARIANT_E4B_LITERT, VARIANT_E4B_Q8}
    assert csv_rows[0]["case_id"] == "img_radiology_cxr"
    assert csv_rows[0]["model_variant"] == VARIANT_26B
    assert csv_rows[0]["peak_mem_gb"] == "17.85"

    # Validate Markdown side-by-side report
    md = md_path.read_text(encoding="utf-8")
    assert "Non-diagnostic" in md
    assert "clinician-in-the-loop (HITL)" in md
    assert "## Side-by-Side Performance & Memory Comparison" in md
    assert "## Side-by-Side Clinical Finding Excerpts" in md
    for cid in EXPECTED_IMAGING_CASE_IDS:
        assert f"### `{cid}`" in md
    assert f"#### {VARIANT_26B}" in md
    assert f"#### {VARIANT_E4B_LITERT}" in md
    assert f"#### {VARIANT_E4B_Q8}" in md
    assert "Reasoning preview:" in md
    assert "Regular reticular pigment network" in md
    assert "fibrous septa" in md


def test_render_comparison_markdown_handles_missing_baseline() -> None:
    report = {
        "timestamp_utc": "2026-12-08T06:30:00+00:00",
        "host": {"cpu": "Apple M5", "os": "macOS", "unified_ram_gib": 32.0},
        "e4b_baseline": None,
        "rows_26b": _sample_26b_rows()[:1],
    }
    md = render_comparison_markdown(report)
    assert "E4B Baseline Receipt:** `none`" in md
    assert "img_radiology_cxr" in md
    assert "_No output recorded._" in md


def test_locate_26b_artifacts_disables_xet_and_downloads(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[tuple[str, str, str | None]] = []

    def fake_download(repo_id: str, filename: str) -> str:
        calls.append((repo_id, filename, os.environ.get("HF_HUB_DISABLE_XET")))
        dest = tmp_path / filename
        dest.write_bytes(b"stub")
        return str(dest)

    monkeypatch.delenv("HF_HUB_DISABLE_XET", raising=False)
    monkeypatch.setattr("benchmarks.bench_26b_vision.hf_hub_download", fake_download)

    model_path, mmproj_path = locate_26b_artifacts()
    assert model_path.name == GGUF_26B_MODEL_FILE
    assert mmproj_path.name == GGUF_26B_MMPROJ_FILE
    assert calls == [
        (GGUF_26B_REPO, GGUF_26B_MODEL_FILE, "1"),
        (GGUF_26B_REPO, GGUF_26B_MMPROJ_FILE, "1"),
    ]


def test_loopback_no_proxy_preserves_existing_and_adds_loopback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NO_PROXY", "internal.corp")
    env = _ensure_loopback_no_proxy()
    entries = env["NO_PROXY"].split(",")
    assert "internal.corp" in entries
    assert "127.0.0.1" in entries
    assert "localhost" in entries
    assert env["no_proxy"] == env["NO_PROXY"]
