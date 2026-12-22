import logging
from pathlib import Path
from typing import NamedTuple

import numpy as np
import openmm.unit as unit
import pytest

from md_simulations.config.base import AmberConfig
from md_simulations.engines.base import BuiltSystem
from md_simulations.engines.constraints import constrained_bond_parameters
from md_simulations.sampling.h_bond_system import build_frozen_system

LOG = logging.getLogger("test")


class HBondSystem(NamedTuple):
    """The ALA tripeptide as the equilibration conditions on it."""

    config: AmberConfig
    data_root: Path
    built: BuiltSystem
    movers: np.ndarray
    anchors: np.ndarray
    r0: np.ndarray
    sigma: np.ndarray
    positions: np.ndarray


@pytest.fixture(scope="session")
def h_bond_system(tmp_path_factory: pytest.TempPathFactory, ala3_pdb: str) -> HBondSystem:
    """Build the unconstrained ALA tripeptide once, with every atom outside the bonds' free ends frozen.

    The engine adds hydrogens at build time, so the coordinates come from the build, not from the
    input PDB: it has 16 atoms where the built system has 42.

    :return: The config, the bond selection and its parameters, and the frozen build."""
    root = tmp_path_factory.mktemp("h_bond_system")
    (root / "ala3.pdb").write_text(ala3_pdb)
    config = AmberConfig(
        system="ala3",
        output_subdir="ala3",
        input_pdb="ala3.pdb",
        forcefield=["amber14-all.xml", "implicit/gbn2.xml"],
        implicit_solvent=True,
        nonbonded_cutoff=2.0,
        constraints="none",
        temperature=330.0,
    )
    movers, anchors, r0, sigma = constrained_bond_parameters(config, root, "hbonds", LOG)
    built = build_frozen_system(config, root, movers, LOG)
    positions = np.array(built.positions.value_in_unit(unit.nanometer))

    return HBondSystem(config, root, built, movers, anchors, r0, sigma, positions)
