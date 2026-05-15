from __future__ import annotations

import logging
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from cph200c.config import LOGS_DIR, ensure_output_dirs


def configure_logger(action: str) -> logging.Logger:
    ensure_output_dirs()
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    log_path = LOGS_DIR / f"log_{action}_{timestamp}.log"

    logger = logging.getLogger(action)
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    logger.propagate = False

    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    file_handler = logging.FileHandler(log_path)
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    logger.info("log_path=%s", log_path)
    return logger


@contextmanager
def logged_runtime(logger: logging.Logger, action: str) -> Iterator[None]:
    start = time.perf_counter()
    logger.info("started action=%s", action)
    try:
        yield
    except Exception:
        logger.exception("failed action=%s", action)
        raise
    finally:
        elapsed = time.perf_counter() - start
        logger.info("finished action=%s wall_seconds=%.3f", action, elapsed)


def require_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")
