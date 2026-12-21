import argparse
import importlib
import sys
import types
from collections.abc import Callable
from pathlib import Path

import pytest

from md_simulations.cli._dispatch import GROUP_SUMMARIES, VERBS, alias, dispatch, verbs_of


@pytest.fixture
def fake_verb(monkeypatch) -> Callable[[Callable[[], object]], str]:
    """Return a function that registers a throwaway ``prep`` verb whose ``main`` is the given callable.

    :return: ``register(func) -> verb``."""

    def register(func: Callable[[], object]) -> str:
        module = types.ModuleType("fake_cli_verb")
        module.main = func
        monkeypatch.setitem(sys.modules, "fake_cli_verb", module)
        monkeypatch.setitem(VERBS, "fake", ("prep", "fake_cli_verb:main", "Fake."))
        return "fake"

    return register


def test_every_verb_names_a_group_and_an_importable_main() -> None:
    """Each table row sits in a known group and its ``module:function`` string resolves to a callable."""
    assert {group for group, _, _ in VERBS.values()} == set(GROUP_SUMMARIES)
    for verb, (_, target, _) in VERBS.items():
        module_name, _, func_name = target.partition(":")
        assert callable(getattr(importlib.import_module(module_name), func_name)), verb


def test_verbs_of_and_alias_follow_the_table() -> None:
    """``verbs_of`` keeps table order within one group and ``alias`` is ``md-sim-<verb>``."""
    assert list(verbs_of("analysis")) == ["tica", "cvs", "basins"]
    assert all(row[0] == "sampling" for row in verbs_of("sampling").values())
    assert alias("tica") == "md-sim-tica"


def test_passthrough_sets_argv0(fake_verb, monkeypatch) -> None:
    """The script sees ``md-sim-<verb>`` and every argument untouched; ``sys.argv`` is restored."""
    seen: list[list[str]] = []
    verb = fake_verb(lambda: seen.append(list(sys.argv)))
    argv = ["--json", "-x", "a b", "--help", "--", "--json"]
    before = list(sys.argv)
    assert dispatch("prep", verb, argv) == 0
    assert seen == [["md-sim-fake", *argv]]
    assert sys.argv == before


def test_usage_line_shows_the_alias(fake_verb, capsys) -> None:
    """A script's argparse usage line reads ``md-sim-<verb>``, as the standalone command's does."""
    verb = fake_verb(lambda: argparse.ArgumentParser(description="d").parse_args())
    assert dispatch("prep", verb, ["--help"]) == 0
    assert capsys.readouterr().out.startswith("usage: md-sim-fake ")


def test_exit_codes_survive_the_dispatcher(fake_verb, capsys) -> None:
    """A ``SystemExit`` code, a message exit, a plain return and an int return give the exit code."""

    def exit_three() -> None:
        raise SystemExit(3)

    def exit_message() -> None:
        sys.exit("boom")

    assert dispatch("prep", fake_verb(exit_three), []) == 3
    assert dispatch("prep", fake_verb(exit_message), []) == 1
    assert "boom" in capsys.readouterr().err
    assert dispatch("prep", fake_verb(lambda: None), []) == 0
    assert dispatch("prep", fake_verb(lambda: 4), []) == 4


def test_entry_points_match_the_table() -> None:
    """``md-sim`` plus one ``md-sim-<verb>`` alias per table row, pointing at the row's target."""
    tomllib = pytest.importorskip("tomllib")
    root = Path(__file__).resolve().parents[2]
    scripts = tomllib.loads((root / "pyproject.toml").read_text())["project"]["scripts"]
    assert scripts.pop("md-sim") == "md_simulations.cli:main"
    assert scripts == {alias(verb): target for verb, (_, target, _) in VERBS.items()}
    assert len(VERBS) == 15
