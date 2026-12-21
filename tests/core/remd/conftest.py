import logging
import shutil
import struct
from collections.abc import Callable
from pathlib import Path

import openmm
import openmm.app as app
import openmm.unit as unit
import pytest
from openmm import Vec3

from md_simulations.config.base import AmberConfig
from md_simulations.core.remd.driver import ReplicaExchange, run_tracked
from md_simulations.core.system import BuiltSystem
from md_simulations.tracking import CsvTracker

KILL_STEP = 160


def _argon_pair() -> BuiltSystem:
    """Build a 2-particle harmonic system without data files."""
    topology = app.Topology()
    residue = topology.addResidue("AR2", topology.addChain())
    argon = app.Element.getBySymbol("Ar")
    topology.addAtom("A1", argon, residue)
    topology.addAtom("A2", argon, residue)

    system = openmm.System()
    system.addParticle(39.948)
    system.addParticle(39.948)
    bond = openmm.HarmonicBondForce()
    bond.addBond(0, 1, 0.2, 1000.0)
    system.addForce(bond)
    positions = [Vec3(0, 0, 0), Vec3(0.2, 0, 0)] * unit.nanometer
    return BuiltSystem(topology=topology, system=system, positions=positions)


@pytest.fixture
def built() -> BuiltSystem:
    """A fresh argon pair; a test that adds a force to it gets its own."""
    return _argon_pair()


@pytest.fixture(scope="session")
def remd_config() -> AmberConfig:
    """A two-replica T-REMD config: 200 steps, a frame every 10, an exchange every 20, a checkpoint at 120."""
    return AmberConfig(
        system="argon",
        output_subdir="argon/pair_remd",
        input_pdb="a.pdb",
        num_steps=200,
        output_freq=10,
        report_interval=10,
        temperature=300.0,
        replica_exchange=dict(
            temperatures=[300.0, 400.0],
            exchange_interval=20,
            other_output="full",
            seed=1,
            checkpoint_interval=120,
        ),
    )


@pytest.fixture(scope="session")
def run_remd() -> Callable[..., None]:
    """Run T-REMD on the argon pair through ``run_tracked``: ``run(config, output_dir, resume=False)``."""

    def run(config: AmberConfig, output_dir: Path, *, resume: bool = False) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        run_tracked(
            _argon_pair(),
            config,
            output_dir,
            CsvTracker(),
            resume=resume,
            logger=logging.getLogger("test"),
            initialize_velocities=True,
        )

    return run


@pytest.fixture(scope="session")
def dcd_frames() -> Callable[[Path], int]:
    """Read the frame count of a DCD and check that its size agrees with it."""

    def count(path: Path) -> int:
        data = path.read_bytes()
        (frames,) = struct.unpack_from("<i", data, 8)
        has_box = struct.unpack_from("<i", data, 48)[0]
        (n_atoms,) = struct.unpack_from("<i", data, 268)
        assert len(data) == 276 + frames * ((56 if has_box else 0) + 3 * (8 + 4 * n_atoms))
        return frames

    return count


@pytest.fixture(scope="session")
def straight_run(
    remd_config: AmberConfig,
    run_remd: Callable[..., None],
    tmp_path_factory: pytest.TempPathFactory,
) -> Path:
    """The output directory of the config run to its end, with its checkpoint at step 120; read-only."""
    root = tmp_path_factory.mktemp("straight")
    run_remd(remd_config, root)
    return root


@pytest.fixture(scope="session")
def killed_run(
    remd_config: AmberConfig,
    run_remd: Callable[..., None],
    tmp_path_factory: pytest.TempPathFactory,
) -> Path:
    """The output directory of a run that died at step 160, past its checkpoint at 120; read-only."""
    root = tmp_path_factory.mktemp("killed")
    original = ReplicaExchange._advance

    def die(self: ReplicaExchange, n_steps: int) -> None:
        if self.step >= KILL_STEP:
            raise RuntimeError("killed")
        original(self, n_steps)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ReplicaExchange, "_advance", die)
        with pytest.raises(RuntimeError, match="killed"):
            run_remd(remd_config, root)
    return root


@pytest.fixture(scope="session")
def resumed_run(
    killed_run: Path,
    remd_config: AmberConfig,
    run_remd: Callable[..., None],
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Path, int]:
    """The killed run resumed to its end, and the step its first advance started at; read-only."""
    root = tmp_path_factory.mktemp("resumed") / "run"
    shutil.copytree(killed_run, root)
    original = ReplicaExchange._advance
    starts: list[int] = []

    def record(self: ReplicaExchange, n_steps: int) -> None:
        starts.append(self.step)
        original(self, n_steps)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ReplicaExchange, "_advance", record)
        run_remd(remd_config, root, resume=True)
    return root, starts[0]


@pytest.fixture
def checkpointed(straight_run: Path, tmp_path: Path) -> Path:
    """A private copy of the finished run, whose checkpoint a test may resume from."""
    root = tmp_path / "run"
    shutil.copytree(straight_run, root)
    return root
