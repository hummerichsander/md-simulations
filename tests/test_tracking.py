import csv
import json
import logging
from pathlib import Path

import openmm
import openmm.app as app
import openmm.unit as unit
import pytest
from openmm import Vec3

from md_simulations.config.base import AmberConfig, CGSchNetConfig
from md_simulations.core.thermo import degrees_of_freedom
from md_simulations.engines.base import BuiltSystem, OpenMMEngine
from md_simulations.tracking import CsvTracker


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


class ArgonEngine(OpenMMEngine):
    """OpenMM engine on the argon pair."""

    def build_system(self) -> BuiltSystem:
        """Build the argon pair."""
        return _argon_pair()


class BrokenEngine(OpenMMEngine):
    """OpenMM engine whose system cannot be built."""

    def build_system(self) -> BuiltSystem:
        """Fail to build."""
        raise RuntimeError("no system")


def _config(**kwargs) -> AmberConfig:
    """Build a tiny AMBER config."""
    fields = dict(
        system="argon",
        output_subdir="argon/pair_300K",
        input_pdb="a.pdb",
        num_steps=10,
        output_freq=2,
        report_interval=2,
    )
    return AmberConfig(**(fields | kwargs))


def _info(run_dir: Path) -> dict:
    """Read the ``run.json`` of a run directory."""
    return json.loads((run_dir / "run.json").read_text())


def _metrics(run_dir: Path) -> list[tuple[int, str, float]]:
    """Read the ``step,key,value`` rows of a run directory."""
    with (run_dir / "metrics.csv").open() as f:
        rows = list(csv.reader(f))
    assert rows[0] == ["step", "key", "value"]
    return [(int(step), key, float(value)) for step, key, value in rows[1:]]


def _runs(root: Path) -> list[Path]:
    """List the run directories below ``<root>/tracking``."""
    return sorted(path.parent for path in (root / "tracking").glob("*/run.json"))


def test_tracking_location_defaults() -> None:
    """A run goes into the system's group, named after its output folder."""
    config = _config()
    assert config.tracking_group == "argon"
    assert config.tracking_name == "pair_300K"

    replica = _config(tracking={"group": "argon/pair_300K", "name": "r03"})
    assert replica.tracking_group == "argon/pair_300K"
    assert replica.tracking_name == "r03"


def test_openmm_engine_logs_one_run(tmp_path: Path) -> None:
    """An OpenMM simulation is one finished run with energies, its config and its outputs."""
    root = ArgonEngine(_config(), tmp_path / "data", logging.getLogger("test")).run()

    (run_dir,) = _runs(root)
    assert run_dir == root / "tracking/pair_300K"
    info = _info(run_dir)
    assert (info["name"], info["group"], info["status"], info["tags"]) == (
        "pair_300K",
        "argon",
        "finished",
        ["amber"],
    )
    assert info["config"]["output_dir"] == str(tmp_path / "data/argon/pair_300K")

    rows = _metrics(run_dir)
    assert [step for step, key, _ in rows if key == "energy/potential"] == [2, 4, 6, 8, 10]
    assert all(value > 0 for _, key, value in rows if key == "temperature")
    names = {Path(a).name for a in info["artifacts"]}
    assert {"trajectory.dcd", "energies.csv", "final_structure.pdb"} <= names


def test_failed_simulation_marks_run_failed(tmp_path: Path) -> None:
    """An exception during the simulation ends the run as failed and propagates."""
    config = _config()
    with pytest.raises(RuntimeError, match="no system"):
        BrokenEngine(config, tmp_path, logging.getLogger("test")).run()

    (run_dir,) = _runs(config.output_dir(tmp_path))
    assert _info(run_dir)["status"] == "failed"


def test_replica_runs_form_a_group(tmp_path: Path) -> None:
    """Batched replicas are runs ``r00, r01, ...`` in a group named after the output folder."""
    config = CGSchNetConfig(
        system="ala5",
        output_subdir="alaX/ala5_CGSchNet_330K",
        input_pdb="cg.pdb",
        model_file="m.pt",
        configurations_file="c.pt",
        n_replicas=3,
    )
    configs = [{"replica_index": i} for i in range(3)]
    runs = CsvTracker().start_group(
        root=tmp_path,
        group=f"{config.tracking_group}/{config.tracking_name}",
        names=["r00", "r01", "r02"],
        tags=[config.engine],
        configs=configs,
    )
    for i, run in enumerate(runs):
        with run:
            run.log({"energy/potential": float(i)}, step=1)

    run_dirs = _runs(tmp_path)
    assert [_info(d)["name"] for d in run_dirs] == ["r00", "r01", "r02"]
    for d in run_dirs:
        info = _info(d)
        assert info["group"] == "ala5/ala5_CGSchNet_330K"
        assert info["status"] == "finished"
        assert info["config"]["replica_index"] == int(info["name"][1:])
        assert _metrics(d) == [(1, "energy/potential", float(info["name"][1:]))]


def test_degrees_of_freedom() -> None:
    """Constraints and a centre-of-mass remover each remove degrees of freedom."""
    system = _argon_pair().system
    assert degrees_of_freedom(system) == 6
    system.addConstraint(0, 1, 0.2)
    system.addForce(openmm.CMMotionRemover())
    assert degrees_of_freedom(system) == 2


def test_cgschnet_writer_logs_each_replica(tmp_path: Path) -> None:
    """The CGSchNet trajectory writer logs every saved frame to its replica's run."""
    import numpy as np

    from md_simulations.engines.cgschnet import _IncrementalTrajectoryWriter

    config = CGSchNetConfig(
        system="ala5",
        output_subdir="alaX/ala5_CGSchNet_330K",
        input_pdb="cg.pdb",
        model_file="m.pt",
        configurations_file="c.pt",
        n_replicas=2,
    )
    raw = tmp_path / "raw"
    raw.mkdir()
    np.save(raw / "sim_coords_0000.npy", np.zeros((2, 3, 4, 3)))
    np.save(raw / "sim_potential_0000.npy", np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]))
    np.save(raw / "sim_forces_0000.npy", np.ones((2, 3, 4, 3)))

    runs = CsvTracker().start_group(
        root=tmp_path,
        group="ala5/ala5_CGSchNet_330K",
        names=["r00", "r01"],
        tags=[config.engine],
        configs=[{}, {}],
    )
    writer = _IncrementalTrajectoryWriter(tmp_path, raw, "sim", 10, 1.0, 3, 2, runs)
    writer.close()
    for run in runs:
        run.finish()

    for d in _runs(tmp_path):
        rows = _metrics(d)
        potentials = [(step, value) for step, key, value in rows if key == "energy/potential"]
        offset = 0.0 if _info(d)["name"] == "r00" else 3.0
        assert potentials == [(10, offset + 1.0), (20, offset + 2.0), (30, offset + 3.0)]
        # unit forces per Å are 10 kJ/mol/nm.
        assert all(value == pytest.approx(10.0) for _, key, value in rows if key == "force/rms")
