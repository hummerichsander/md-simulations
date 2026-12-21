import csv
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import md_simulations.tracking as tracking
from md_simulations.tracking import (
    CsvRun,
    CsvTracker,
    TrackedRun,
    Tracker,
    TrackerError,
    load_tracker,
    open_runs,
    record_outputs,
    select_tracker,
)

from .argon import argon_config


class FakeRun(TrackedRun):
    """Run that remembers its final status."""

    status = "running"

    @property
    def id(self) -> str:
        """Fixed id."""
        return "fake"

    @property
    def name(self) -> str:
        """Fixed name."""
        return "fake"

    def log(self, values: dict[str, float], *, step: int) -> None:
        """Ignore the values."""

    def event(self, message: str, **fields: object) -> None:
        """Ignore the event."""

    def artifact(self, path: Path) -> None:
        """Ignore the file."""

    def finish(self, status="finished") -> None:
        """Remember the status."""
        self.status = status


class MineTracker(CsvTracker):
    """Tracker registered under an entry point."""


def metrics(run_dir: Path) -> list[list[str]]:
    """Read ``metrics.csv`` of a run directory, header included."""
    with (run_dir / "metrics.csv").open(newline="") as f:
        return list(csv.reader(f))


def state(run_dir: Path) -> dict:
    """Read ``run.json`` of a run directory."""
    return json.loads((run_dir / "run.json").read_text())


def start(tmp_path: Path, name: str = "run") -> CsvRun:
    """Start one CSV run under ``tmp_path``."""
    return CsvTracker().start(
        root=tmp_path, group="g/s", name=name, tags=["amber"], config={"a": 1}
    )


def entry_points(monkeypatch: pytest.MonkeyPatch, **loaded: object) -> None:
    """Install fake ``md_simulations.trackers`` entry points that load the given objects."""
    points = [SimpleNamespace(name=name, load=lambda obj=obj: obj) for name, obj in loaded.items()]
    monkeypatch.setattr(tracking, "entry_points", lambda *, group: points)


def test_interfaces_are_abstract_and_a_run_context_finishes_by_outcome() -> None:
    """Neither interface instantiates; leaving a run's context ends it finished, or failed without hiding the error."""
    for interface in (TrackedRun, Tracker):
        with pytest.raises(TypeError):
            interface()
    with FakeRun() as run:
        pass
    assert run.status == "finished"
    with pytest.raises(KeyError), FakeRun() as run:
        raise KeyError("boom")
    assert run.status == "failed"


def test_csv_run_writes_step_key_value_rows_and_run_json(tmp_path: Path) -> None:
    """A run is a folder of ``metrics.csv`` and ``run.json`` holding what was logged, referenced and finished."""
    run = start(tmp_path)
    run_dir = tmp_path / "tracking" / "run"
    assert metrics(run_dir) == [["step", "key", "value"]]
    assert state(run_dir) | {"id": None, "started": None} == {
        "id": None,
        "name": "run",
        "group": "g/s",
        "tags": ["amber"],
        "config": {"a": 1},
        "status": "running",
        "started": None,
        "finished": None,
        "artifacts": [],
        "events": [],
    }

    run.log({"x": 1.0, "y": 2}, step=5)
    run.event("restarted", reason="test")
    present = tmp_path / "present.dcd"
    present.write_text("x")
    record_outputs(run, [present, tmp_path / "missing.dcd"])
    run.finish("failed")
    run.finish("finished")

    assert metrics(run_dir)[1:] == [["5", "x", "1.0"], ["5", "y", "2.0"]]
    info = state(run_dir)
    assert (info["status"], info["id"]) == ("failed", run.id)
    assert info["artifacts"] == [str(present.resolve())]
    assert info["events"][0]["message"] == "restarted"
    assert info["events"][0]["fields"] == {"reason": "test"}

    again = start(tmp_path)
    assert metrics(run_dir) == [["step", "key", "value"]]
    assert state(run_dir)["id"] == again.id != run.id


def test_resume_keeps_the_rows_up_to_the_checkpoint(tmp_path: Path) -> None:
    """A resume drops what a killed attempt logged after the checkpoint, torn rows included, and the same run goes on."""
    tracker = CsvTracker()
    runs = tracker.start_group(
        root=tmp_path, group="g/s", names=["T300", "T310"], tags=["a"], configs=[{}, {}]
    )
    for run in runs:
        for step in (10, 20, 30):
            run.log({"x": float(step)}, step=step)
    runs[0].finish("failed")
    with (tmp_path / "tracking/T310/metrics.csv").open("a") as f:
        f.write("7,x")
    ids = [run.id for run in runs]

    resumed = tracker.resume_group(
        root=tmp_path,
        group="g/s",
        names=["T300", "T310", "T320"],
        ids=[*ids, "f" * 32],
        tags=["b"],
        configs=[{"new": 0}, {"new": 1}, {"new": 2}],
        step=20,
    )
    for run in resumed:
        run.log({"x": 25.0}, step=25)

    assert [run.id for run in resumed[:2]] == ids
    assert resumed[2].id != "f" * 32
    for name in ("T300", "T310"):
        assert metrics(tmp_path / "tracking" / name)[1:] == [
            ["10", "x", "10.0"],
            ["20", "x", "20.0"],
            ["25", "x", "25.0"],
        ]
    assert metrics(tmp_path / "tracking/T320")[1:] == [["25", "x", "25.0"]]
    info = state(tmp_path / "tracking/T300")
    assert (info["status"], info["finished"], info["tags"], info["config"]) == (
        "running",
        None,
        ["b"],
        {"new": 0},
    )


def test_load_tracker_finds_csv_and_entry_points(monkeypatch: pytest.MonkeyPatch) -> None:
    """``csv`` is built in; any other name comes from the ``md_simulations.trackers`` entry points."""
    assert type(load_tracker("csv")) is CsvTracker
    entry_points(monkeypatch, mine=MineTracker)
    assert isinstance(load_tracker("mine"), MineTracker)


def test_select_tracker_precedence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The flag beats the workspace, and the workspace beats the ``csv`` default."""
    entry_points(monkeypatch, mine=MineTracker)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("MD_WORKSPACE", raising=False)
    assert type(select_tracker(None)) is CsvTracker

    (tmp_path / "md-workspace.yaml").write_text("tracker: mine\n")
    monkeypatch.setenv("MD_WORKSPACE", str(tmp_path))
    assert isinstance(select_tracker(None), MineTracker)
    assert type(select_tracker("csv")) is CsvTracker


def test_open_runs_opens_one_run_or_a_replica_group(tmp_path: Path) -> None:
    """No names: one run named after the config. Names: one run each in ``<group>/<name>``, resumable by id."""
    config = argon_config()
    (single,) = open_runs(CsvTracker(), config, tmp_path)
    single.finish()
    info = state(tmp_path / "tracking/pair_300K")
    assert (info["group"], info["name"], info["tags"]) == ("argon", "pair_300K", ["amber"])
    assert info["config"]["output_dir"] == str(tmp_path.resolve())
    assert "replica_index" not in info["config"]

    names = ["r00", "r01"]
    group = open_runs(CsvTracker(), config, tmp_path, names=names)
    for run in group:
        run.finish()
    for i, name in enumerate(names):
        info = state(tmp_path / "tracking" / name)
        assert info["group"] == "argon/pair_300K"
        assert info["config"]["replica_index"] == i

    resumed = open_runs(
        CsvTracker(),
        config,
        tmp_path,
        names=names,
        resume={"ids": [run.id for run in group], "step": 0},
    )
    assert [run.id for run in resumed] == [run.id for run in group]


def test_misuse_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A non-number metric, ragged per-run lists, a resume without names and a bad entry point are errors."""
    run = start(tmp_path)
    with pytest.raises(TypeError, match="must be a number"):
        run.log({"x": 1.0, "y": "high"}, step=1)
    assert metrics(tmp_path / "tracking/run") == [["step", "key", "value"]]

    with pytest.raises(ValueError, match="differ in length"):
        CsvTracker().start_group(root=tmp_path, group="g", names=["a", "b"], tags=[], configs=[{}])
    with pytest.raises(ValueError, match="resume needs names"):
        open_runs(CsvTracker(), argon_config(), tmp_path, resume={"ids": [], "step": 0})

    entry_points(monkeypatch, mine=MineTracker, bad=dict)
    with pytest.raises(ValueError, match="csv, mine"):
        load_tracker("nope")
    with pytest.raises(TypeError, match="Tracker subclass"):
        load_tracker("bad")


def test_broken_plugin_is_a_tracker_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An unknown name, an invalid workspace and a plugin's ``ImportError`` all surface as ``TrackerError``."""

    class Broken:
        name = "broken"

        def load(self) -> None:
            raise ImportError("no module named beamtime_client")

    monkeypatch.setattr(tracking, "entry_points", lambda *, group: [Broken()])
    with pytest.raises(TrackerError, match="beamtime_client"):
        select_tracker("broken")
    with pytest.raises(TrackerError, match="unknown tracker 'nope'"):
        select_tracker("nope")

    (tmp_path / "md-workspace.yaml").write_text("run_store: beamtime\n")
    monkeypatch.setenv("MD_WORKSPACE", str(tmp_path))
    with pytest.raises(TrackerError, match="run_store"):
        select_tracker(None)
