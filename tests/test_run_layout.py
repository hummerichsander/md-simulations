import json
import logging
from pathlib import Path

import pytest
from test_replica_exchange import _config as _remd_config
from test_replica_exchange import _engine as _remd_engine
from test_tracking import ArgonEngine
from test_tracking import _config as _md_config

from md_simulations.cgschnet.engine import _replica_suffix
from md_simulations.core.forces import FORCES_FILE
from md_simulations.run_layout import RunLayout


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
    """A CGSchNet run with one replica has no suffix and with several has ``_rNN``."""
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
