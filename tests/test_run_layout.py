import json
import logging
from pathlib import Path

import pytest

from md_simulations.run_layout import RunLayout

from .argon import ArgonEngine, argon_config


@pytest.fixture(scope="module")
def md_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Output directory of a finished plain MD run on the argon pair."""
    return ArgonEngine(
        argon_config(), tmp_path_factory.mktemp("md"), logging.getLogger("test")
    ).run()


@pytest.fixture(scope="module")
def remd_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Output directory of a finished three-temperature REMD run that keeps only energies of the other replicas."""
    config = argon_config(
        output_subdir="argon/pair_remd",
        num_steps=40,
        output_freq=4,
        report_interval=4,
        temperature=300.0,
        replica_exchange={
            "temperatures": [300.0, 400.0, 550.0],
            "exchange_interval": 8,
            "seed": 1,
            "checkpoint_interval": 16,
            "other_output": "energies",
            "other_output_freq": 8,
        },
    )
    return ArgonEngine(config, tmp_path_factory.mktemp("remd"), logging.getLogger("test")).run()


def artifacts(run_dir: Path) -> list[Path]:
    """List the files a tracked run references."""
    return [Path(a) for a in json.loads((run_dir / "run.json").read_text())["artifacts"]]


def test_the_suffix_goes_before_the_extension_of_the_replica_files_only(tmp_path: Path) -> None:
    """Every name the layout owns, with and without a suffix."""
    plain, replica = RunLayout(tmp_path), RunLayout(tmp_path, "_r01")
    assert [p.name for p in (plain.trajectory, plain.energies, plain.forces)] == [
        "trajectory.dcd",
        "energies.csv",
        "forces.npy",
    ]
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


def test_replica_zero_is_the_layout_and_the_others_have_a_folder(tmp_path: Path) -> None:
    """``replica(k, names)`` hands back the layout itself for the target and a named folder otherwise."""
    layout = RunLayout(tmp_path, "_r")
    names = ["T00_300K", "T01_400K"]
    assert layout.replica(0, names) is layout
    assert layout.replica(1, names) == RunLayout(tmp_path / "T01_400K", "_r")


def test_outputs_are_the_six_files_plus_the_extras(tmp_path: Path) -> None:
    """``outputs()`` lists the six standard files, suffixed, then the extra names in the folder."""
    assert [p.name for p in RunLayout(tmp_path, "_r00").outputs(extra=["md.xtc"])] == [
        "trajectory_r00.dcd",
        "energies_r00.csv",
        "forces_r00.npy",
        "initial_structure_r00.pdb",
        "final_structure_r00.pdb",
        "simulation_summary.txt",
        "md.xtc",
    ]


def test_facts_come_back_as_written_and_a_missing_file_reads_as_none(tmp_path: Path) -> None:
    """``read_facts`` returns what ``write_facts`` stored, nulls included, and leaves no temp file."""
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


def test_outputs_match_disk(md_root: Path) -> None:
    """Every file a plain run references exists and is one the layout names, since readers find files by those names."""
    (run_json,) = (md_root / "tracking").glob("*/run.json")
    recorded = artifacts(run_json.parent)
    assert all(path.exists() for path in recorded)
    assert sorted(recorded) == sorted(RunLayout(md_root).outputs())


def test_remd_runs_reference_the_files_they_own(remd_root: Path) -> None:
    """The target replica references the layout's files, the others only their own folder's, and all share the summary and exchange log."""
    layout = RunLayout(remd_root)
    runs = {
        path.parent.name: artifacts(path.parent) for path in remd_root.glob("tracking/*/run.json")
    }
    assert sorted(runs) == ["T00_300K", "T01_400K", "T02_550K"]
    assert runs["T00_300K"] == [*layout.outputs(), layout.exchanges]
    for name in ("T01_400K", "T02_550K"):
        folder = RunLayout(remd_root / name)
        assert sorted(runs[name]) == sorted([folder.energies, layout.summary, layout.exchanges])
        assert all(path.exists() for path in runs[name])


def test_engines_write_the_facts_the_layout_reads_back(md_root: Path, remd_root: Path) -> None:
    """A plain run and a REMD run each leave facts: engine, target temperature, constraint and particle counts."""
    assert RunLayout(md_root).read_facts() == {
        "engine": "amber",
        "temperature": argon_config().temperature,
        "n_constraints": 0,
        "n_particles": 2,
    }
    facts = RunLayout(remd_root).read_facts()
    assert facts is not None
    assert facts["temperature"] == 300.0
