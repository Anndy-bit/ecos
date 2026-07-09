"""Shared pytest fixtures for Ecos tests."""
from __future__ import annotations

import textwrap
from pathlib import Path

import pytest


@pytest.fixture()
def tmp_yaml(tmp_path: Path):
    """Factory: write a YAML string to a temp file and return its path."""

    def _write(content: str) -> Path:
        p = tmp_path / "config.yaml"
        p.write_text(textwrap.dedent(content), encoding="utf-8")
        return p

    return _write
