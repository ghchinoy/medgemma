"""Unit tests for the hardware-aware runtime recommender in scripts/preflight.py."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.preflight import HostProfile, recommend_runtime  # noqa: E402


def test_8gb_auto_selects_litert_e4b() -> None:
    profile = HostProfile(unified_ram_gib=8.0, macos_major=26, memory_pressure_free_pct=55)
    rec = recommend_runtime(profile, model="auto", modality="multimodal")
    assert rec.resolved_model == "e4b"
    assert rec.memory_safety == "GO"
    assert "litert-lm" in rec.primary_runtime


def test_8gb_26b_uses_turbo_fieldfare_on_macos26() -> None:
    profile = HostProfile(unified_ram_gib=8.0, macos_major=26, memory_pressure_free_pct=50)
    rec = recommend_runtime(profile, model="26b", modality="text")
    assert rec.memory_safety == "GO"
    assert "turbo-fieldfare" in rec.primary_runtime
    assert "2.15 GiB" in rec.expected_ram_gb


def test_16gb_26b_nogo_on_macos_lt_26() -> None:
    profile = HostProfile(unified_ram_gib=16.0, macos_major=15, memory_pressure_free_pct=60)
    rec = recommend_runtime(profile, model="26b", modality="text")
    assert rec.memory_safety == "NO-GO"
    assert "NO-GO" in rec.primary_runtime


def test_16gb_e4b_with_tools_uses_llama_server() -> None:
    profile = HostProfile(unified_ram_gib=16.0, macos_major=26, memory_pressure_free_pct=60)
    rec = recommend_runtime(profile, model="e4b", modality="multimodal", need_tools=True)
    assert rec.memory_safety == "GO"
    assert "llama-server" in rec.primary_runtime
    assert any("abstention" in a for a in rec.advisories)


def test_32gb_auto_text_selects_mlx_26b() -> None:
    profile = HostProfile(unified_ram_gib=32.0, macos_major=26, memory_pressure_free_pct=70)
    rec = recommend_runtime(profile, model="auto", modality="text", need_tools=False)
    assert rec.resolved_model == "26b"
    assert rec.memory_safety == "GO"
    assert "mlx-lm" in rec.primary_runtime


def test_32gb_26b_tools_selects_llama_server() -> None:
    profile = HostProfile(unified_ram_gib=32.0, macos_major=26, memory_pressure_free_pct=70)
    rec = recommend_runtime(profile, model="26b", modality="text", need_tools=True)
    assert rec.memory_safety == "GO"
    assert "llama-server" in rec.primary_runtime


def test_48gb_26b_notes_q6k_option() -> None:
    profile = HostProfile(unified_ram_gib=48.0, macos_major=27, memory_pressure_free_pct=70)
    rec = recommend_runtime(profile, model="26b", modality="text", need_tools=True)
    assert rec.memory_safety == "GO"
    assert "llama-server" in rec.primary_runtime
    assert any("Q6_K" in a for a in rec.advisories)


def test_64gb_26b_notes_8bit_option() -> None:
    profile = HostProfile(unified_ram_gib=64.0, macos_major=26, memory_pressure_free_pct=80)
    rec = recommend_runtime(profile, model="26b", modality="text")
    assert rec.memory_safety == "GO"
    assert any("8-bit 26B" in a for a in rec.advisories)


def test_low_memory_pressure_and_old_litert_emit_advisories() -> None:
    profile = HostProfile(
        unified_ram_gib=32.0,
        macos_major=26,
        memory_pressure_free_pct=15,
        litert_version=(0, 15, 0),
        localmgr_present=True,
    )
    rec = recommend_runtime(profile, model="auto", modality="text")
    assert any("memory_pressure" in a for a in rec.advisories)
    assert any("0.20.1" in a for a in rec.advisories)
    assert any("LocalMgr" in a for a in rec.advisories)


def test_macos27_litert_e4b_emits_coreai_silent_fallback_advisory() -> None:
    profile = HostProfile(unified_ram_gib=16.0, macos_major=27, memory_pressure_free_pct=75)
    rec = recommend_runtime(profile, model="e4b", modality="text", need_tools=False)
    assert "litert-lm" in rec.primary_runtime
    assert any("Apple Core AI note" in a and "--backend gpu" in a for a in rec.advisories)


def test_gated_models_use_canonical_hf_casing() -> None:
    from scripts.preflight import GATED_MODELS

    assert "google/medgemma-2-E4B-it" in GATED_MODELS
    assert "google/medgemma-2-26B-A4B-it" in GATED_MODELS
    assert "litert-community/medgemma-2-e4b-it-litert-lm" in GATED_MODELS
