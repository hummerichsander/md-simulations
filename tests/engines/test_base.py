import csv
import json
from pathlib import Path

import openmm.unit as unit
import pytest

from md_simulations.config.base import FrozenAtomsConfig
from md_simulations.engines.base import BuiltSystem, OpenMMEngine
from md_simulations.run_layout import RunLayout

from ..argon import ArgonEngine, argon_config
from .conftest import LOG


class BrokenEngine(OpenMMEngine):
    """OpenMM engine whose system cannot be built."""

    def build_system(self) -> BuiltSystem:
        """Fail to build."""
        raise RuntimeError("no system")


def _masses(built: BuiltSystem) -> list[float]:
    """The particle masses of a built system in dalton."""
    system = built.system
    return [
        system.getParticleMass(i).value_in_unit(unit.dalton)
        for i in range(system.getNumParticles())
    ]


def _run_dir(root: Path) -> Path:
    """The one tracked run below ``<root>/tracking``."""
    (path,) = (p.parent for p in (root / "tracking").glob("*/run.json"))
    return path


def test_build_applies_the_frozen_atoms_and_build_system_does_not(tmp_path: Path) -> None:
    """``build()`` holds the configured atoms at zero mass while ``build_system()`` leaves every mass alone.

    It exists because a frozen run that silently moves its atoms still returns a plausible trajectory."""
    config = argon_config(frozen_atoms=FrozenAtomsConfig(indices=[0]))
    engine = ArgonEngine(config, tmp_path, LOG)

    assert _masses(engine.build_system()) == [39.948, 39.948]
    assert _masses(engine.build()) == [0.0, 39.948]
    assert _masses(ArgonEngine(argon_config(), tmp_path, LOG).build()) == [39.948, 39.948]


def test_an_openmm_simulation_is_one_finished_tracked_run(tmp_path: Path) -> None:
    """``run()`` returns the output folder and logs one finished run with its energies, tags and artifacts."""
    root = ArgonEngine(argon_config(), tmp_path, LOG).run()
    run_dir = _run_dir(root)
    info = json.loads((run_dir / "run.json").read_text())

    assert root == argon_config().output_dir(tmp_path)
    assert (info["name"], info["group"], info["status"], info["tags"]) == (
        "pair_300K",
        "argon",
        "finished",
        ["amber"],
    )
    assert info["config"]["output_dir"] == str(root)
    assert {Path(a) for a in info["artifacts"]} == set(RunLayout(root).outputs())
    assert all(Path(a).is_file() for a in info["artifacts"])

    with (run_dir / "metrics.csv").open() as f:
        rows = list(csv.reader(f))[1:]
    assert [int(step) for step, key, _ in rows if key == "energy/potential"] == [2, 4, 6, 8, 10]
    assert all(float(value) > 0 for _, key, value in rows if key == "temperature")


def test_a_failed_simulation_marks_its_run_failed_and_propagates(tmp_path: Path) -> None:
    """An exception while building ends the tracked run as ``failed`` and reaches the caller."""
    config = argon_config()
    with pytest.raises(RuntimeError, match="no system"):
        BrokenEngine(config, tmp_path, LOG).run()

    info = json.loads((_run_dir(config.output_dir(tmp_path)) / "run.json").read_text())
    assert info["status"] == "failed"


def test_resume_needs_replica_exchange(tmp_path: Path) -> None:
    """A plain run asked to resume is refused before any run is opened."""
    engine = ArgonEngine(argon_config(), tmp_path, LOG, resume=True)
    with pytest.raises(ValueError, match="replica-exchange"):
        engine.run()

    assert not (argon_config().output_dir(tmp_path) / "tracking").exists()


def test_scoring_a_topology_is_not_implemented_by_default(tmp_path: Path) -> None:
    """An engine that does not override ``scoring_system`` raises, naming its config's engine."""
    engine = ArgonEngine(argon_config(), tmp_path, LOG)
    with pytest.raises(NotImplementedError, match="amber"):
        engine.scoring_system(engine.build_system().topology)
