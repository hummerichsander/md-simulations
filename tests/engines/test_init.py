from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pytest

from md_simulations.cgschnet.engine import CGSchNetEngine
from md_simulations.config.base import SimulationConfig
from md_simulations.engines import build_engine
from md_simulations.engines.amber import AmberEngine
from md_simulations.engines.awsem import AwsemEngine
from md_simulations.engines.gromacs_input import GromacsInputEngine
from md_simulations.engines.gromacs_native import GromacsNativeEngine
from md_simulations.engines.martini_openmm import MartiniEngine
from md_simulations.engines.pure_liquid import PureLiquidEngine
from md_simulations.tracking import CsvTracker

from .conftest import LOG

ENGINES = {
    "amber": AmberEngine,
    "pure_liquid": PureLiquidEngine,
    "martini": MartiniEngine,
    "gromacs_input": GromacsInputEngine,
    "awsem": AwsemEngine,
    "cgschnet": CGSchNetEngine,
    "gromacs_native": GromacsNativeEngine,
}


@pytest.mark.parametrize(("kind", "cls"), ENGINES.items())
def test_each_config_gets_its_own_engine_class(
    make_config: Callable[..., SimulationConfig], kind: str, cls: type
) -> None:
    """The factory returns exactly the engine class named by the config's ``engine`` field."""
    assert type(build_engine(make_config(kind), None, LOG)) is cls  # type: ignore[arg-type]


def test_the_engine_keeps_what_the_factory_was_given(
    make_config: Callable[..., SimulationConfig], tmp_path: Path
) -> None:
    """Config, data root, logger, resume flag and tracker reach the engine; the tracker defaults to CSV."""
    config, tracker = make_config("amber"), CsvTracker()
    engine = build_engine(config, tmp_path, LOG, resume=True, tracker=tracker)

    assert (engine.config, engine.data_root, engine.logger) == (config, tmp_path, LOG)
    assert engine.resume is True and engine.tracker is tracker
    assert isinstance(build_engine(config, tmp_path, LOG).tracker, CsvTracker)


def test_an_unknown_engine_raises() -> None:
    """A config whose engine has no class is an error naming it, not a default engine."""
    with pytest.raises(ValueError, match="nope"):
        build_engine(SimpleNamespace(engine="nope"), None, LOG)  # type: ignore[arg-type]
