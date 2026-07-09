.PHONY: install install-dev test test-cov lint fmt type-check info clean

# ── Setup ────────────────────────────────────────────────────────────────────

install:
	uv pip install -e .

install-dev:
	uv pip install -e ".[dev]"

# ── Quality ──────────────────────────────────────────────────────────────────

test:
	pytest tests/

test-cov:
	pytest tests/ --cov=src/ecos --cov-report=term-missing

lint:
	ruff check src/ tests/

fmt:
	ruff format src/ tests/

type-check:
	mypy src/ecos --ignore-missing-imports

# ── Runtime ──────────────────────────────────────────────────────────────────

info:
	ecos info

# ── Ecos pipeline commands (fill in config paths as needed) ──────────────────

ingest:
	ecos ingest configs/base.yaml

preprocess:
	ecos preprocess configs/preprocess.yaml

train-asr:
	ecos train-asr configs/asr.yaml

train-mt:
	ecos train-mt configs/mt.yaml

eval:
	ecos evaluate configs/base.yaml

export:
	ecos export configs/export.yaml

# ── Cleanup ──────────────────────────────────────────────────────────────────

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null; true
	find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null; true
	find . -name "*.pyc" -delete 2>/dev/null; true
