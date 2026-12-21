import json
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

from md_simulations.cgschnet.dataset import _run_constraints, _run_temperature
from md_simulations.cgschnet.engine import _replica_suffix
from md_simulations.cgschnet.masses import MassConvention
from md_simulations.config import CGSchNetConfig
from md_simulations.config.base import AmberConfig
from md_simulations.core.forces import FORCES_FILE
from md_simulations.core.summary import write_gromacs_native_summary
from md_simulations.engines import build_engine
from md_simulations.run_layout import RunLayout

from .test_tracking import ArgonEngine
from .test_tracking import _config as _md_config


def _remd_config(**rex) -> AmberConfig:
    """Build a tiny T-REMD config: 40 steps, a frame every 4, an exchange every 8."""
    block = dict(
        temperatures=[300.0, 400.0, 550.0], exchange_interval=8, seed=1, checkpoint_interval=16
    )
    return _md_config(
        output_subdir="argon/pair_remd",
        num_steps=40,
        output_freq=4,
        report_interval=4,
        temperature=300.0,
        replica_exchange=block | rex,
    )


def _remd_engine(tmp_path: Path, config: AmberConfig) -> ArgonEngine:
    """Make the argon engine for a T-REMD config."""
    return ArgonEngine(config, tmp_path, logging.getLogger("test"))


def _artifacts(run_dir: Path) -> list[Path]:
    """List the files a tracked run references."""
    return [Path(a) for a in json.loads((run_dir / "run.json").read_text())["artifacts"]]


def test_file_names(tmp_path: Path) -> None:
    """The suffix goes before the extension of the per-replica files, and only of those."""
    plain, replica = RunLayout(tmp_path), RunLayout(tmp_path, "_r01")
    assert plain.forces.name == FORCES_FILE
    assert [p.name for p in (replica.trajectory, replica.energies, replica.forces)] == [
        "trajectory_r01.dcd",
        "energies_r01.csv",
        "forces_r01.npy",
    ]
    assert [p.name for p in (replica.initial, replica.final)] == [
        "initial_structure_r01.pdb",
        "final_structure_r01.pdb",
    ]
    assert replica.summary == plain.summary == tmp_path / "simulation_summary.txt"
    assert replica.facts == tmp_path / "run_facts.json"
    assert replica.exchanges == tmp_path / "exchanges.csv"
    assert replica.checkpoint_dir == tmp_path / "checkpoint"


def test_replica_folders(tmp_path: Path) -> None:
    """Replica 0 is the layout itself and every other replica has its own folder."""
    layout = RunLayout(tmp_path)
    names = ["T00_300K", "T01_400K"]
    assert layout.replica(0, names) is layout
    assert layout.replica(1, names) == RunLayout(tmp_path / "T01_400K")


def test_outputs_list(tmp_path: Path) -> None:
    """outputs() is the six standard files plus the extra names in the folder."""
    layout = RunLayout(tmp_path, "_r00")
    assert [p.name for p in layout.outputs(extra=["md.xtc"])] == [
        "trajectory_r00.dcd",
        "energies_r00.csv",
        "forces_r00.npy",
        "initial_structure_r00.pdb",
        "final_structure_r00.pdb",
        "simulation_summary.txt",
        "md.xtc",
    ]


def test_replica_suffix_layout(tmp_path: Path) -> None:
    """A CGSchNet run with one replica has no suffix and with several has ``_NN``."""
    assert _replica_suffix(0, 1) == ""
    assert RunLayout(tmp_path, _replica_suffix(0, 1)).forces.name == "forces.npy"
    suffixes = [_replica_suffix(r, 3) for r in range(3)]
    assert suffixes == ["_00", "_01", "_02"]
    names = [RunLayout(tmp_path, s).forces.name for s in suffixes]
    assert names == ["forces_00.npy", "forces_01.npy", "forces_02.npy"]
    # The recorded list holds the force file the engine writes, not a legacy name.
    assert "forces_01.npy" in [p.name for p in RunLayout(tmp_path, suffixes[1]).outputs()]


def test_openmm_run_records_files_that_exist(tmp_path: Path) -> None:
    """Every artifact of a tiny OpenMM run is on disk, and every output file is recorded."""
    root = ArgonEngine(_md_config(), tmp_path, logging.getLogger("test")).run()
    (run_json,) = (root / "tracking").glob("*/run.json")
    artifacts = _artifacts(run_json.parent)
    assert all(path.exists() for path in artifacts)
    assert sorted(p.name for p in artifacts) == sorted(p.name for p in RunLayout(root).outputs())


@pytest.mark.parametrize("other_output", ["energies", "full", "none"])
def test_remd_outputs_match_disk(tmp_path: Path, other_output: str) -> None:
    """Each REMD run references the files it owns, and the replica folders hold no structures."""
    root = _remd_engine(
        tmp_path, _remd_config(other_output=other_output, other_output_freq=8)
    ).run()
    layout = RunLayout(root)
    runs = {
        d.name: _artifacts(d) for d in sorted(p.parent for p in root.glob("tracking/*/run.json"))
    }
    assert list(runs) == ["T00_300K", "T01_400K", "T02_550K"]

    assert runs["T00_300K"] == [
        layout.trajectory,
        layout.energies,
        layout.forces,
        layout.initial,
        layout.final,
        layout.summary,
        layout.exchanges,
    ]
    for name in ("T01_400K", "T02_550K"):
        folder = RunLayout(root / name)
        expected = {"none": [], "energies": [folder.energies]}.get(
            other_output, [folder.trajectory, folder.energies, folder.forces]
        )
        assert sorted(runs[name]) == sorted(expected + [layout.summary, layout.exchanges])
        assert not folder.initial.exists() and not folder.final.exists()
        assert all(path.exists() for path in runs[name])


def test_facts_round_trip(tmp_path: Path) -> None:
    """Facts come back as written, nulls included; a missing file reads as None."""
    layout = RunLayout(tmp_path / "run")
    assert layout.read_facts() is None
    layout.write_facts("amber", 300.0, None, 12)
    assert layout.read_facts() == {
        "engine": "amber",
        "temperature": 300.0,
        "n_constraints": None,
        "n_particles": 12,
    }
    assert not list(layout.output_dir.glob("*.tmp"))


def test_openmm_facts_round_trip(tmp_path: Path) -> None:
    """A real OpenMM run's summary and facts agree, and prep reads the facts back."""
    root = ArgonEngine(_md_config(), tmp_path, logging.getLogger("test")).run()
    facts = RunLayout(root).read_facts()
    assert facts is not None and facts["engine"] == "amber"
    assert facts["n_particles"] == 2 and facts["n_constraints"] == 0
    assert "Constraints:" in RunLayout(root).summary.read_text()
    assert _run_temperature(root) == facts["temperature"] == _md_config().temperature
    assert _run_constraints(root) == 0


def test_remd_facts_temperature(tmp_path: Path) -> None:
    """A REMD run's facts hold the target temperature, the bottom of the ladder."""
    root = _remd_engine(tmp_path, _remd_config()).run()
    facts = RunLayout(root).read_facts()
    assert facts is not None
    assert facts["temperature"] == 300.0
    assert _run_temperature(root) == 300.0


def test_gromacs_native_facts(tmp_path: Path) -> None:
    """gromacs_native takes ref-t from the mdp and leaves the constraint count unknown."""
    config = SimpleNamespace(
        gmx="gmx",
        engine="gromacs_native",
        system="s",
        input_gro="a.gro",
        top="a.top",
        mdp="a.mdp",
        mdrun_extra=[],
    )
    write_gromacs_native_summary(tmp_path, config, {"ref-t": "310 310"}, 99)
    assert RunLayout(tmp_path).read_facts() == {
        "engine": "gromacs_native",
        "temperature": 310.0,
        "n_constraints": None,
        "n_particles": 99,
    }


def test_cgschnet_facts(tmp_path: Path) -> None:
    """A CGSchNet run records 0 constraints, not a missing value, and its bead count."""
    config = CGSchNetConfig(
        system="s",
        output_subdir="s/cg",
        model_file="m.pt",
        configurations_file="c.pt",
        input_pdb="a.pdb",
        temperature=320.0,
    )
    engine = build_engine(config, tmp_path, logging.getLogger("test"))
    engine._write_summary(tmp_path, 7, MassConvention("amu", "kcal/mol"), None)
    assert RunLayout(tmp_path).read_facts() == {
        "engine": "cgschnet",
        "temperature": 320.0,
        "n_constraints": 0,
        "n_particles": 7,
    }
    assert _run_constraints(tmp_path) == 0
