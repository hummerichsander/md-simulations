import logging
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from md_simulations.core import logging as core_logging
from md_simulations.core.logging import RelativeTimeFormatter, setup_logger


def _record(message: str = "hello") -> logging.LogRecord:
    """A bare INFO record carrying *message*."""
    return logging.LogRecord("t", logging.INFO, __file__, 1, message, None, None)


def test_setup_logger_returns_the_named_logger_at_the_given_level(tmp_path: Path) -> None:
    """The logger has the requested name and level and one stdout handler with the relative formatter."""
    logger = setup_logger("core-logging-contract", tmp_path, logging.WARNING)

    assert logger is logging.getLogger("core-logging-contract")
    assert logger.level == logging.WARNING
    (handler,) = logger.handlers
    assert isinstance(handler.formatter, RelativeTimeFormatter)


def test_a_second_setup_does_not_duplicate_lines(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Calling ``setup_logger`` twice with one name still prints each message once."""
    setup_logger("core-logging-twice", tmp_path)
    logger = setup_logger("core-logging-twice", tmp_path)
    logger.info("once")

    assert capsys.readouterr().out.count("once") == 1


def test_the_elapsed_field_counts_up_in_hours_minutes_seconds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Formatted at 0 s, 61 s and 3700 s after creation, the field reads 00:00:00, 00:01:01, 01:01:40."""
    ticks = iter([1000.0, 1000.0, 1061.0, 4700.0])
    monkeypatch.setattr(core_logging, "time", SimpleNamespace(time=lambda: next(ticks)))
    formatter = RelativeTimeFormatter("%(relativeTime)s")

    assert [formatter.format(_record()) for _ in range(3)] == ["00:00:00", "00:01:01", "01:01:40"]


def test_a_log_line_leads_with_the_elapsed_field(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A message is printed as ``[HH:MM:SS] LEVEL: message``."""
    setup_logger("core-logging-line", tmp_path).info("hello")

    assert re.fullmatch(r"\[00:00:0\d\] INFO: hello\n", capsys.readouterr().out)
