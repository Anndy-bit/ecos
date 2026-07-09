"""Tests for hardware/ — device detection and profile selection.

All tests run on CPU (no GPU required).
"""
from __future__ import annotations

import pytest

from ecos.hardware import detect_vram_gb, get_device, select_profile
from ecos.hardware.profiles import VALID_PROFILES, get_profile_by_name


def test_get_device_returns_valid_string():
    device = get_device()
    assert device in {"cuda", "mps", "cpu"}


def test_get_device_is_deterministic():
    assert get_device() == get_device()


def test_detect_vram_gb_returns_none_on_cpu(monkeypatch):
    import ecos.hardware.device as _dev

    _dev.get_device.cache_clear()
    _dev.detect_vram_gb.cache_clear()

    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    monkeypatch.setattr("torch.backends.mps.is_available", lambda: False)

    device = _dev.get_device()
    vram = _dev.detect_vram_gb()

    assert device == "cpu"
    assert vram is None

    _dev.get_device.cache_clear()
    _dev.detect_vram_gb.cache_clear()


# --- Profile selection ---

@pytest.mark.parametrize("vram_gb,device,expected_name", [
    (None, "cpu", "cpu"),
    (None, "mps", "low_vram"),
    (None, "cuda", "low_vram"),   # GPU with unknown VRAM → conservative
    (4.0,  "cuda", "low_vram"),
    (8.0,  "cuda", "mid_vram"),
    (24.0, "cuda", "high_vram"),
])
def test_select_profile_auto(vram_gb, device, expected_name):
    profile = select_profile(vram_gb, device)
    assert profile.name == expected_name


def test_select_profile_force_override():
    profile = select_profile(vram_gb=24.0, device="cuda", force="low_vram")
    assert profile.name == "low_vram"


def test_select_profile_force_auto_is_no_override():
    profile = select_profile(vram_gb=24.0, device="cuda", force="auto")
    assert profile.name == "high_vram"


def test_select_profile_invalid_force_raises():
    with pytest.raises(ValueError, match="Unknown profile"):
        select_profile(vram_gb=None, device="cpu", force="super_gpu")


def test_all_profiles_have_consistent_precision_flags():
    for name in VALID_PROFILES:
        p = get_profile_by_name(name)
        # fp16 and bf16 must not both be True
        assert not (p.fp16 and p.bf16), f"Profile {name} has both fp16 and bf16 set"
        # precision field must match flags
        if p.precision == "bf16":
            assert p.bf16 and not p.fp16
        elif p.precision == "fp16":
            assert p.fp16 and not p.bf16
        else:
            assert not p.fp16 and not p.bf16


def test_cpu_profile_has_no_lora():
    p = get_profile_by_name("cpu")
    assert not p.use_lora
    assert not p.gradient_checkpointing
    assert p.batch_size == 1


def test_high_vram_profile_has_large_batch():
    p = get_profile_by_name("high_vram")
    assert p.batch_size >= 16
