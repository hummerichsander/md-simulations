"""Shared pytest fixtures for the md_simulations.torch_potentials test suite.

The whole directory is skipped without the ``torch-potentials`` extra, so the
fixtures below may import torch and ase freely.

Note the autouse ``_float64_default`` fixture: it is deliberately scoped to this
directory rather than the top-level ``tests/conftest.py``, so it cannot perturb the
default dtype for the rest of the suite (``test_cgschnet`` in particular)."""

import logging
from collections.abc import Callable
from pathlib import Path

import mdtraj as md
import numpy as np
import pytest

pytest.importorskip("torch", reason="requires the 'torch-potentials' extra")

import torch  # noqa: E402
from ase import Atoms  # noqa: E402
from ase.calculators.emt import EMT  # noqa: E402

from md_simulations.config.base import AmberConfig  # noqa: E402

from .traj_util import make_traj  # noqa: E402

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


@pytest.fixture(autouse=True)
def _float64_default():
    """Run every test in float64 so gradient checks are numerically tight.

    :return: Yields control to the test, then restores the default dtype."""
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(prev)


@pytest.fixture
def emt_cluster() -> Atoms:
    """A small non-periodic Cu cluster with an attached EMT calculator.

    Small and smooth -- ideal for ``gradcheck`` on positions."""
    atoms = Atoms(
        "Cu4",
        positions=[
            [0.0, 0.0, 0.0],
            [1.8, 0.2, 0.1],
            [0.1, 1.9, 0.0],
            [1.7, 1.6, 1.5],
        ],
    )
    atoms.calc = EMT()
    return atoms


@pytest.fixture
def cu_traj() -> md.Trajectory:
    """A 3-frame, non-periodic 4-atom Cu cluster trajectory (nm).

    The frame axis exercises the batched ``Potential`` path; the geometry is the
    non-periodic ``emt_cluster`` (in nm) with small per-frame perturbations.

    :return: An mdtraj ``Trajectory`` of shape ``(3, 4, 3)``."""
    base = np.array(
        [[0.0, 0.0, 0.0], [0.18, 0.02, 0.01], [0.01, 0.19, 0.0], [0.17, 0.16, 0.15]]
    )  # nm
    xyz = np.stack([base, base + 0.01, base - 0.008])
    return make_traj(["Cu"] * 4, xyz)


@pytest.fixture(scope="session")
def fixture_systems() -> dict:
    """The fixture systems by name, each a ``FixtureSystem(topology, system, conformers)``.

    Built once per session; skipped when openmm is not installed.

    :return: Name -> ``native.parity.FixtureSystem``."""
    pytest.importorskip("openmm", reason="requires the 'simulate' extra")
    from .native.parity import build_fixture_systems

    return build_fixture_systems()


@pytest.fixture(scope="session")
def fixtures_dir() -> Path:
    """The directory holding ``ala2.pdb``, usable as a data root."""
    return FIXTURES


@pytest.fixture(scope="session")
def ala2_config() -> Callable[..., AmberConfig]:
    """A factory of implicit-solvent AMBER configs for ``ala2.pdb``, unconstrained unless told otherwise.

    :return: ``make(**fields)``, the fields overriding the defaults."""

    def make(**fields) -> AmberConfig:
        options = dict(
            system="ala2",
            output_subdir="ala2",
            input_pdb="ala2.pdb",
            forcefield=["amber14-all.xml", "implicit/gbn2.xml"],
            implicit_solvent=True,
            constraints="none",
        )
        return AmberConfig(**{**options, **fields})

    return make


@pytest.fixture(scope="module")
def ala2_built(ala2_config, fixtures_dir) -> tuple[md.Topology, np.ndarray]:
    """The engine's own ala2 system, hydrogens as it adds them.

    :return: The mdtraj topology and the ``(N, 3)`` positions in nm."""
    pytest.importorskip("openmm", reason="requires the 'simulate' extra")
    import openmm.unit as unit

    from md_simulations.engines import build_engine

    system = build_engine(ala2_config(), fixtures_dir, logging.getLogger("test")).build_system()
    return md.Topology.from_openmm(system.topology), np.array(
        system.positions.value_in_unit(unit.nanometer)
    )
