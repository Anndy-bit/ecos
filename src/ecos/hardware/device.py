"""Runtime device detection and VRAM probing."""
from __future__ import annotations

import logging
from functools import lru_cache
from typing import Optional

import torch

log = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_device() -> str:
    """Return the best available device: 'cuda', 'mps', or 'cpu'."""
    if torch.cuda.is_available():
        device = "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    log.info("device_selected=%s", device)
    return device


@lru_cache(maxsize=1)
def detect_vram_gb() -> Optional[float]:
    """Return total VRAM in GB for the primary GPU, or None on CPU/MPS."""
    device = get_device()
    if device == "cuda":
        props = torch.cuda.get_device_properties(0)
        gb = props.total_memory / (1024**3)
        log.info("vram_gb=%.2f gpu=%s", gb, props.name)
        return gb
    # MPS does not expose VRAM reliably; treat as low_vram
    log.info("vram_gb=None device=%s", device)
    return None
