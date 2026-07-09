"""Hardware profile selection: maps VRAM buckets to training hyperparams."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

PrecisionT = Literal["bf16", "fp16", "fp32"]

# VRAM thresholds (GB) that separate profile tiers
_LOW_VRAM_MAX = 6.0
_MID_VRAM_MAX = 16.0


@dataclass(frozen=True)
class HardwareProfile:
    name: str
    batch_size: int
    precision: PrecisionT
    gradient_checkpointing: bool
    use_lora: bool
    num_workers: int
    # Convenience flags consumed directly by HuggingFace TrainingArguments
    fp16: bool
    bf16: bool


_PROFILES: dict[str, HardwareProfile] = {
    "cpu": HardwareProfile(
        name="cpu",
        batch_size=1,
        precision="fp32",
        gradient_checkpointing=False,
        use_lora=False,
        num_workers=0,
        fp16=False,
        bf16=False,
    ),
    "low_vram": HardwareProfile(
        name="low_vram",
        batch_size=2,
        precision="fp16",
        gradient_checkpointing=True,
        use_lora=True,
        num_workers=2,
        fp16=True,
        bf16=False,
    ),
    "mid_vram": HardwareProfile(
        name="mid_vram",
        batch_size=8,
        precision="bf16",
        gradient_checkpointing=True,
        use_lora=True,
        num_workers=4,
        fp16=False,
        bf16=True,
    ),
    "high_vram": HardwareProfile(
        name="high_vram",
        batch_size=32,
        precision="bf16",
        gradient_checkpointing=False,
        use_lora=True,
        num_workers=8,
        fp16=False,
        bf16=True,
    ),
}

VALID_PROFILES = list(_PROFILES.keys())


def select_profile(
    vram_gb: Optional[float],
    device: str,
    force: Optional[str] = None,
) -> HardwareProfile:
    """Return the appropriate HardwareProfile.

    Args:
        vram_gb:  VRAM in GB as returned by detect_vram_gb(), or None.
        device:   Device string ('cuda', 'mps', 'cpu').
        force:    Optional profile name override ('auto' means no override).
    """
    if force and force != "auto":
        if force not in _PROFILES:
            raise ValueError(
                f"Unknown profile '{force}'. Valid options: {VALID_PROFILES}"
            )
        return _PROFILES[force]

    if device == "cpu":
        return _PROFILES["cpu"]

    if vram_gb is None:
        # MPS or GPU without reliable VRAM info → conservative
        return _PROFILES["low_vram"]

    if vram_gb < _LOW_VRAM_MAX:
        return _PROFILES["low_vram"]
    if vram_gb < _MID_VRAM_MAX:
        return _PROFILES["mid_vram"]
    return _PROFILES["high_vram"]


def get_profile_by_name(name: str) -> HardwareProfile:
    """Look up a profile by exact name; raises ValueError if unknown."""
    if name not in _PROFILES:
        raise ValueError(f"Unknown profile '{name}'. Valid options: {VALID_PROFILES}")
    return _PROFILES[name]
