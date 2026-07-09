"""Load, merge and validate Ecos YAML configs with env-var overrides.

Override convention: ECOS__SECTION__KEY=value
  e.g. ECOS__HARDWARE__PROFILE=low_vram
       ECOS__HARDWARE__SEED=7
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

from .schema import EcosConfig


def _apply_env_overrides(data: dict[str, Any]) -> None:
    """Mutate `data` in-place with ECOS__* environment variables."""
    prefix = "ECOS__"
    for key, val in os.environ.items():
        if not key.startswith(prefix):
            continue
        parts = key.removeprefix(prefix).lower().split("__")
        node = data
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        # Attempt basic type coercion (bool, int, float) so YAML types are preserved
        node[parts[-1]] = _coerce(val)


def _coerce(val: str) -> Any:
    if val.lower() in {"true", "yes"}:
        return True
    if val.lower() in {"false", "no"}:
        return False
    try:
        return int(val)
    except ValueError:
        pass
    try:
        return float(val)
    except ValueError:
        pass
    return val


def load_config(path: str | Path) -> EcosConfig:
    """Parse a YAML config file, apply env overrides, and return a validated EcosConfig."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open(encoding="utf-8") as fh:
        data: dict[str, Any] = yaml.safe_load(fh) or {}

    _apply_env_overrides(data)
    return EcosConfig.model_validate(data)
