"""Structured logging setup (plain or JSON via ECOS_LOG_JSON=1)."""
from __future__ import annotations

import json
import logging
import os
import sys
from datetime import datetime, timezone


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": datetime.now(tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def setup_logging(level: str = "INFO") -> None:
    """Configure root logger.  Set ECOS_LOG_JSON=1 for JSON output."""
    use_json = os.getenv("ECOS_LOG_JSON", "0") == "1"
    formatter: logging.Formatter = (
        _JsonFormatter() if use_json else logging.Formatter("%(asctime)s %(levelname)s %(name)s — %(message)s")
    )
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(formatter)
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
