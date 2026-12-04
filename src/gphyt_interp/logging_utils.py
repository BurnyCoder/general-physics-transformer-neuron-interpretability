"""
Timestamped console/file logging and JSONL live metrics emission.

Global context:
    Satisfies experiment auditability and real-time monitoring requirements:
    every run emits un-truncated timestamped logs to both stdout and
    `logs/<run_name>_<timestamp>.log`, while structured metric events append to
    `logs/live_metrics.jsonl` for the local FastAPI monitoring dashboard.
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict


def setup_run_logger(run_name: str, logs_dir: Path, level: int = logging.INFO) -> logging.Logger:
    """Create a timestamped logger streaming to stdout and a dedicated log file.

    Local explanation:
        Avoids duplicate handlers when called repeatedly within one process by
        clearing existing handlers on the named logger before attaching fresh
        `StreamHandler` and `FileHandler` instances with ISO-like timestamps.
    """
    logs_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = logs_dir / f"{run_name}_{ts}.log"

    logger = logging.getLogger(f"gphyt_interp.{run_name}")
    logger.setLevel(level)
    logger.propagate = False
    logger.handlers.clear()

    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(fmt)
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(fmt)

    logger.addHandler(stream_handler)
    logger.addHandler(file_handler)
    logger.info("Initialized logger -> %s", log_path)
    return logger


class LiveMetricsWriter:
    """Append-only JSONL writer feeding the real-time local monitoring dashboard.

    Global context:
        Used during long GPU jobs (census sweeps, SAE training, rotational
        recovery optimization, and steering sweeps) so training/eval metrics
        appear live at `http://127.0.0.1:<port>` and persist for post-hoc audit.
    """

    def __init__(self, logs_dir: Path, filename: str = "live_metrics.jsonl") -> None:
        logs_dir.mkdir(parents=True, exist_ok=True)
        self.path = logs_dir / filename

    def emit(self, phase: str, step: int, metrics: Dict[str, Any]) -> None:
        """Append one timestamped JSON record and flush immediately to disk."""
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "phase": phase,
            "step": step,
            **metrics,
        }
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, default=float) + "\n")
            f.flush()
