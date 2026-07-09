"""Tests for config/ — schema validation and YAML loading."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from ecos.config import load_config
from ecos.config.schema import (
    EcosConfig,
    HardwareConfig,
    LoraConfig,
    PreprocessConfig,
)


# --- Schema unit tests ---

def test_default_ecos_config_is_valid():
    cfg = EcosConfig()
    assert cfg.hardware.profile == "auto"
    assert cfg.hardware.seed == 42
    assert cfg.asr is None


def test_hardware_config_invalid_profile_raises():
    with pytest.raises(Exception, match="profile must be one of"):
        HardwareConfig(profile="turbo_gpu")


@pytest.mark.parametrize("profile", ["auto", "cpu", "low_vram", "mid_vram", "high_vram"])
def test_hardware_config_valid_profiles(profile):
    cfg = HardwareConfig(profile=profile)
    assert cfg.profile == profile


def test_preprocess_config_speed_range_invalid():
    with pytest.raises(Exception, match="augment_speed_min must be less than"):
        PreprocessConfig(augment_speed_min=1.5, augment_speed_max=0.8)


def test_lora_config_defaults():
    lora = LoraConfig()
    assert lora.r == 8
    assert lora.lora_alpha == 16
    assert lora.bias == "none"


def test_lora_config_invalid_r_raises():
    with pytest.raises(Exception, match="must be > 0"):
        LoraConfig(r=0)


# --- YAML loading ---

def test_load_minimal_config(tmp_yaml):
    path = tmp_yaml("""
        hardware:
          profile: cpu
          seed: 7
    """)
    cfg = load_config(path)
    assert cfg.hardware.profile == "cpu"
    assert cfg.hardware.seed == 7


def test_load_config_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        load_config("/nonexistent/path/config.yaml")


def test_load_config_empty_file(tmp_yaml):
    path = tmp_yaml("")
    cfg = load_config(path)
    assert isinstance(cfg, EcosConfig)
    assert cfg.hardware.profile == "auto"


def test_env_override_profile(tmp_yaml, monkeypatch):
    path = tmp_yaml("""
        hardware:
          profile: auto
    """)
    monkeypatch.setenv("ECOS__HARDWARE__PROFILE", "low_vram")
    cfg = load_config(path)
    assert cfg.hardware.profile == "low_vram"
    monkeypatch.delenv("ECOS__HARDWARE__PROFILE")


def test_env_override_seed(tmp_yaml, monkeypatch):
    path = tmp_yaml("hardware:\n  seed: 42\n")
    monkeypatch.setenv("ECOS__HARDWARE__SEED", "99")
    cfg = load_config(path)
    assert cfg.hardware.seed == 99


def test_load_asr_config(tmp_yaml, tmp_path):
    out = tmp_path / "checkpoints" / "asr"
    path = tmp_yaml(f"""
        hardware:
          profile: low_vram
        asr:
          model_id: openai/whisper-small
          language_src: es
          task: transcribe
          train:
            output_dir: {out}
            num_train_epochs: 5
          lora:
            r: 4
    """)
    cfg = load_config(path)
    assert cfg.asr is not None
    assert cfg.asr.model_id == "openai/whisper-small"
    assert cfg.asr.lora.r == 4
    assert cfg.asr.train.num_train_epochs == 5


def test_load_export_config(tmp_yaml, tmp_path):
    out = tmp_path / "exports"
    path = tmp_yaml(f"""
        export:
          output_dir: {out}
          opset_version: 17
          quantization: int8
          models_to_export:
            - asr
            - mt
    """)
    cfg = load_config(path)
    assert cfg.export is not None
    assert cfg.export.quantization == "int8"
    assert "mt" in cfg.export.models_to_export
