import logging
from pathlib import Path

import pytest

from md_simulations.config.base import (
    AmberConfig,
    GromacsInputConfig,
    MartiniConfig,
    PureLiquidConfig,
)
from md_simulations.engines import build_engine
from md_simulations.engines.amber import AmberEngine
from md_simulations.engines.gromacs_input import GromacsInputEngine
from md_simulations.engines.martini_openmm import MartiniEngine
from md_simulations.engines.pure_liquid import PureLiquidEngine

_LOG = logging.getLogger("test")
_ROOT = Path("/data")

_CASES = [
    (AmberConfig(system="t", output_subdir="t", input_pdb="a.pdb"), AmberEngine),
    (PureLiquidConfig(system="t", output_subdir="t", input_pdb="a.pdb"), PureLiquidEngine),
    (MartiniConfig(system="t", output_subdir="t", input_gro="a.gro", top="a.top"), MartiniEngine),
    (
        GromacsInputConfig(system="t", output_subdir="t", input_gro="a.gro", input_top="a.top"),
        GromacsInputEngine,
    ),
]


@pytest.mark.parametrize("config,cls", _CASES, ids=[c[0].engine for c in _CASES])
def test_build_engine_dispatch(config, cls: type) -> None:
    """The factory instantiates the engine class matching each config's engine."""
    assert isinstance(build_engine(config, _ROOT, _LOG), cls)


def test_resolve_constraints_maps_every_scheme() -> None:
    """Each constraints scheme maps to its OpenMM constant, and an unknown one raises."""
    import openmm.app as app

    from md_simulations.engines.amber import resolve_constraints

    assert resolve_constraints("hbonds") is app.HBonds
    assert resolve_constraints("allbonds") is app.AllBonds
    assert resolve_constraints("none") is None
    with pytest.raises(ValueError):
        resolve_constraints("hangles")  # type: ignore[arg-type]


def _built_system(tmp_path: Path, constraints: str):
    """Build an implicit-solvent AMBER system for the test peptide."""
    config = AmberConfig(
        system="ala3",
        output_subdir="ala3",
        input_pdb="ala3.pdb",
        forcefield=["amber14-all.xml", "implicit/gbn2.xml"],
        implicit_solvent=True,
        nonbonded_cutoff=2.0,
        constraints=constraints,  # type: ignore[arg-type]
    )
    return AmberEngine(config, tmp_path, _LOG).build_system()


def test_constraints_none_restores_the_hydrogen_bond_terms(tmp_path: Path, ala3_pdb: str) -> None:
    """constraints: none restores the X-H bond springs, which hbonds deletes and a reweighting target needs."""
    import openmm

    # written outside the guard below, so a filesystem failure cannot pass for a missing XML
    (tmp_path / "ala3.pdb").write_text(ala3_pdb)

    try:
        constrained = _built_system(tmp_path, "hbonds")
        flexible = _built_system(tmp_path, "none")
    except (OSError, ValueError, KeyError) as exc:  # pragma: no cover - needs the shipped XMLs
        pytest.skip(f"amber14 force field unavailable: {exc}")

    def bond_count(system) -> int:
        force = next(f for f in system.getForces() if isinstance(f, openmm.HarmonicBondForce))
        return force.getNumBonds()

    n_constraints = constrained.system.getNumConstraints()
    assert n_constraints > 0
    assert flexible.system.getNumConstraints() == 0

    # every bond the constrained build turned into a constraint comes back as a spring
    assert bond_count(flexible.system) == bond_count(constrained.system) + n_constraints


@pytest.mark.parametrize("config,cls", _CASES[1:], ids=[c[0].engine for c in _CASES[1:]])
def test_scoring_system_defaults_to_not_implemented(config, cls: type) -> None:
    """An engine that does not override ``scoring_system`` raises, naming itself."""
    with pytest.raises(NotImplementedError, match=config.engine):
        cls(config, _ROOT, _LOG).scoring_system(None)


def test_gromacs_input_velocity_flag_from_config() -> None:
    """The gromacs_input engine mirrors initialize_velocities from its config."""
    on = GromacsInputConfig(
        system="t",
        output_subdir="t",
        input_gro="a.gro",
        input_top="a.top",
        initialize_velocities=True,
    )
    off = GromacsInputConfig(
        system="t",
        output_subdir="t",
        input_gro="a.gro",
        input_top="a.top",
        initialize_velocities=False,
    )
    assert build_engine(on, _ROOT, _LOG).initialize_velocities is True
    assert build_engine(off, _ROOT, _LOG).initialize_velocities is False
