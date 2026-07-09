"""Project-root resolution and path utilities."""
from __future__ import annotations

from pathlib import Path


def get_project_root() -> Path:
    """Return the repository root (the directory containing pyproject.toml)."""
    current = Path(__file__).resolve()
    for parent in current.parents:
        if (parent / "pyproject.toml").exists():
            return parent
    raise RuntimeError("Could not locate project root (no pyproject.toml found in parents)")


def resolve_path(p: str | Path, base: Path | None = None) -> Path:
    """Resolve p relative to base (defaults to project root) and expand ~."""
    p = Path(p).expanduser()
    if p.is_absolute():
        return p
    root = base or get_project_root()
    return (root / p).resolve()
