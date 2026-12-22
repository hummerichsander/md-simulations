import logging
from collections.abc import Callable
from pathlib import Path

import openmm.app as app
import openmm.unit as unit
import pytest
from openmm import Vec3
from pydantic import TypeAdapter

from md_simulations.config.base import AmberConfig, SimulationConfig
from md_simulations.engines.amber import AmberEngine

LOG = logging.getLogger("test")

_GRO_ATOM = "{:5d}{:<5s}{:>5s}{:5d}{:8.3f}{:8.3f}{:8.3f}\n"

_LJ_TOP = """[ defaults ]
1 1 no 1.0 1.0
[ atomtypes ]
AR 18 39.948 0.0 A 0.34 0.996
[ moleculetype ]
ARG 1
[ atoms ]
1 AR 1 ARG AR 1 0.0 39.948
[ system ]
argon
[ molecules ]
ARG 8
"""

_MARTINI_ITP = """[ defaults ]
1 2
[ atomtypes ]
P1 72.0 0.0 A 0.47 3.0
"""

_MARTINI_TOP = """#include "martini.itp"
[ moleculetype ]
CHAIN 1
[ atoms ]
1 P1 1 CHN B1 1 0.0
2 P1 1 CHN B2 2 0.0
3 P1 1 CHN B3 3 0.0
[ bonds ]
1 2 1 0.47 7000
2 3 1 0.47 7000
[ angles ]
1 2 3 10 120.0 25.0
[ system ]
chains
[ molecules ]
CHAIN 2
"""


def _write_gro(
    path: Path, positions: list[tuple[float, float, float]], name: str, box: float
) -> None:
    """Write a cubic-box GRO file with one residue per atom."""
    lines = ["test\n", f"{len(positions):5d}\n"]
    lines += [_GRO_ATOM.format(i + 1, name, name, i + 1, *xyz) for i, xyz in enumerate(positions)]
    lines.append(f"{box:10.5f}{box:10.5f}{box:10.5f}\n")
    path.write_text("".join(lines))


@pytest.fixture
def make_config(sample_configs: dict[str, dict]) -> Callable[..., SimulationConfig]:
    """Return a factory ``make(kind="amber", **fields)`` that validates a sample payload with overrides.

    :return: The validated config of the engine the merged ``engine`` field names."""
    adapter = TypeAdapter(SimulationConfig)

    def make(kind: str = "amber", **fields) -> SimulationConfig:
        return adapter.validate_python(sample_configs[kind] | fields)

    return make


@pytest.fixture
def ala3_amber(tmp_path: Path, ala3_pdb: str) -> Callable[..., AmberEngine]:
    """Return a factory ``make(constraints="hbonds", **fields)`` for the AMBER engine of the ALA tripeptide.

    :return: An unbuilt engine in implicit solvent unless *fields* say otherwise; its data root is
        ``tmp_path``, which holds the PDB."""
    (tmp_path / "ala3.pdb").write_text(ala3_pdb)

    def make(constraints: str = "hbonds", **fields) -> AmberEngine:
        implicit = dict(
            forcefield=["amber14-all.xml", "implicit/gbn2.xml"],
            implicit_solvent=True,
            nonbonded_cutoff=2.0,
        )
        config = AmberConfig(
            system="ala3",
            output_subdir="ala3",
            input_pdb="ala3.pdb",
            constraints=constraints,  # type: ignore[arg-type]
            **(implicit | fields),
        )
        return AmberEngine(config, tmp_path, LOG)

    return make


@pytest.fixture(scope="session")
def lj_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A data root with ``a.gro`` and ``a.top``: eight uncharged argon atoms in a 3 nm periodic box."""
    root = tmp_path_factory.mktemp("lj")
    grid = [(x + 0.5, y + 0.5, z + 0.5) for x in (0.0, 1.5) for y in (0.0, 1.5) for z in (0.0, 1.5)]
    _write_gro(root / "a.gro", grid, "AR", 3.0)
    (root / "a.top").write_text(_LJ_TOP)
    return root


@pytest.fixture(scope="session")
def martini_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A data root with ``a.gro``, ``a.top`` and ``itp/martini.itp``: two three-bead chains, one restricted angle each."""
    root = tmp_path_factory.mktemp("martini")
    chain = [(0.0, 0.0, 0.0), (0.47, 0.0, 0.0), (0.705, 0.407, 0.0)]
    beads = [
        (x + dx, y + dy, z + dz)
        for dx, dy, dz in ((1.0, 1.0, 1.0), (3.0, 3.0, 3.0))
        for x, y, z in chain
    ]
    _write_gro(root / "a.gro", beads, "B", 4.0)
    (root / "a.top").write_text(_MARTINI_TOP)
    (root / "itp").mkdir()
    (root / "itp" / "martini.itp").write_text(_MARTINI_ITP)
    return root


@pytest.fixture(scope="session")
def water_box(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A periodic PDB of 2.5 nm of TIP3P-FB water, the smallest box that clears the engine's 1.2 nm cutoff.

    :return: The directory holding ``box.pdb``."""
    root = tmp_path_factory.mktemp("water")
    forcefield = app.ForceField("amber14/tip3pfb.xml")
    modeller = app.Modeller(app.Topology(), [] * unit.nanometer)
    modeller.addSolvent(forcefield, model="tip3p", boxSize=Vec3(2.5, 2.5, 2.5) * unit.nanometer)
    with open(root / "box.pdb", "w") as handle:
        app.PDBFile.writeFile(modeller.topology, modeller.positions, handle)
    return root
