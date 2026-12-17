"""Structured (JSON) logging for the serving API: one JSON object per line on stdout for
requests and errors, and a separate JSON-lines file of every prediction and feedback label,
which the production monitoring reads to detect drift and measure live performance."""
from __future__ import annotations

import json
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path

from cofoundr.config import ROOT, env


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        base = {"ts": datetime.now(UTC).isoformat(timespec="milliseconds"), "level": record.levelname, "logger": record.name,
                "msg": record.getMessage()}
        base.update(getattr(record, "extra_fields", {}))
        if record.exc_info:
            base["exception"] = self.formatException(record.exc_info)
        return json.dumps(base, default=str)


def app_logger() -> logging.Logger:
    log = logging.getLogger("cofoundr.serving")
    if not log.handlers:
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(JsonFormatter())
        log.addHandler(h)
        log.setLevel(env("LOG_LEVEL", "INFO"))
        log.propagate = False
    return log


def log_dir() -> Path:
    d = Path(env("PREDICTION_LOG_DIR", str(Path(env("DATA_DIR", ROOT / "data")) / "monitoring")))
    d.mkdir(parents=True, exist_ok=True)
    return d


def prediction_log_path(env: str) -> Path:
    return log_dir() / f"predictions_{env}.jsonl"


def feedback_log_path(env: str) -> Path:
    return log_dir() / f"feedback_{env}.jsonl"


def append_jsonl(p: Path, rows: list[dict]) -> None:
    with p.open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, default=str) + "\n")
