import logging
import sys
import time
from pathlib import Path


class RelativeTimeFormatter(logging.Formatter):
    """Log formatter that prefixes each message with HH:MM:SS elapsed since it was created."""

    def __init__(self, fmt: str | None = None, datefmt: str | None = None) -> None:
        super().__init__(fmt, datefmt)
        self.start_time = time.time()

    def format(self, record: logging.LogRecord) -> str:
        elapsed = time.time() - self.start_time
        h, rem = divmod(int(elapsed), 3600)
        m, s = divmod(rem, 60)
        record.relativeTime = f"{h:02d}:{m:02d}:{s:02d}"
        return super().format(record)


def setup_logger(
    name: str,
    output_dir: Path,
    log_level: int = logging.INFO,
) -> logging.Logger:
    """Create (or retrieve) a named logger with a relative-time console handler.

    A second call with the same *name* clears the old handlers, so log lines are never duplicated.

    :param output_dir: Accepted for API symmetry; unused here."""
    logger = logging.getLogger(name)
    logger.setLevel(log_level)
    logger.handlers.clear()

    fmt = RelativeTimeFormatter("[%(relativeTime)s] %(levelname)s: %(message)s")
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(log_level)
    ch.setFormatter(fmt)
    logger.addHandler(ch)
    return logger
