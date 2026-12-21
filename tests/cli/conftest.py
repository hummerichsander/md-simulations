import json
from collections.abc import Callable

import pytest


@pytest.fixture(autouse=True)
def _no_ambient_roots(monkeypatch) -> None:
    """Keep the developer's data root and workspace out of every test here."""
    monkeypatch.delenv("MD_DATA_ROOT", raising=False)
    monkeypatch.delenv("MD_WORKSPACE", raising=False)


@pytest.fixture
def read_json(capsys) -> Callable[[], dict]:
    """Return a function that parses the one JSON object on the stdout captured so far.

    :return: ``read() -> dict``; it consumes the captured output."""

    def read() -> dict:
        return json.loads(capsys.readouterr().out)

    return read
