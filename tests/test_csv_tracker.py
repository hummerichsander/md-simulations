"""Tests of the Tracker interface and the built-in CSV tracker."""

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
    load_tracker,
    record_outputs,
)


def read_metrics(run_dir: Path) -> list[list[str]]:
    """Read ``metrics.csv`` of a run directory, header included."""
    with (run_dir / "metrics.csv").open(newline="") as f:
        return list(csv.reader(f))


def read_state(run_dir: Path) -> dict:
    """Read ``run.json`` of a run directory."""
    return json.loads((run_dir / "run.json").read_text())


def start(tmp_path: Path, name: str = "run", **kwargs) -> CsvRun:
    """Start one CSV run under ``tmp_path``."""
    args = {"root": tmp_path, "group": "g/s", "name": name, "tags": ["amber"], "config": {"a": 1}}
    return CsvTracker().start(**(args | kwargs))


def test_interfaces_are_abstract() -> None:
    """Neither the run nor the tracker interface can be instantiated."""
    with pytest.raises(TypeError):
        TrackedRun()
    with pytest.raises(TypeError):
        Tracker()


def test_start_writes_files(tmp_path: Path) -> None:
    """A started run has a header-only metrics file and a running ``run.json``."""
    run = start(tmp_path)
    run_dir = tmp_path / "tracking" / "run"
    assert read_metrics(run_dir) == [["step", "key", "value"]]
    state = read_state(run_dir)
    assert state["id"] == run.id and len(run.id) == 32
    assert run.name == "run"
    assert state["name"] == "run" and state["group"] == "g/s"
    assert state["tags"] == ["amber"] and state["config"] == {"a": 1}
    assert state["status"] == "running" and state["finished"] is None
    assert state["started"] and state["artifacts"] == [] and state["events"] == []
    assert not list(run_dir.glob("*.tmp"))


def test_start_twice_replaces_the_run(tmp_path: Path) -> None:
    """Starting a name again discards the earlier run's rows and gives a new id."""
    first = start(tmp_path)
    first.log({"x": 1.0}, step=1)
    second = start(tmp_path)
    assert second.id != first.id
    assert read_metrics(tmp_path / "tracking" / "run") == [["step", "key", "value"]]


def test_log_appends_one_row_per_value(tmp_path: Path) -> None:
    """``log`` writes ``step,key,value`` rows and flushes them at once."""
    run = start(tmp_path)
    run.log({"energy/potential": -1.5, "temperature": 300}, step=10)
    run.log({"temperature": 301.5}, step=20)
    assert read_metrics(tmp_path / "tracking" / "run") == [
        ["step", "key", "value"],
        ["10", "energy/potential", "-1.5"],
        ["10", "temperature", "300.0"],
        ["20", "temperature", "301.5"],
    ]


@pytest.mark.parametrize("bad", ["1.0", None, True, [1.0]])
def test_log_rejects_non_numbers(tmp_path: Path, bad: object) -> None:
    """A value that is not a number raises ``TypeError`` before any row is written."""
    run = start(tmp_path)
    with pytest.raises(TypeError):
        run.log({"good": 1.0, "bad": bad}, step=1)
    with pytest.raises(TypeError):
        run.log({1: 1.0}, step=1)
    assert read_metrics(tmp_path / "tracking" / "run") == [["step", "key", "value"]]


def test_event_and_artifact(tmp_path: Path) -> None:
    """Events and artifacts land in ``run.json``, artifacts as resolved paths."""
    run = start(tmp_path)
    run.event("equilibrated", steps=100)
    artifact = tmp_path / "out.dcd"
    run.artifact(artifact)
    state = read_state(tmp_path / "tracking" / "run")
    (event,) = state["events"]
    assert event["step"] is None and event["message"] == "equilibrated"
    assert event["fields"] == {"steps": 100} and event["time"]
    assert state["artifacts"] == [str(artifact.resolve())]
    assert not list((tmp_path / "tracking" / "run").glob("*.tmp"))


def test_finish(tmp_path: Path) -> None:
    """``finish`` sets the status and time, and a second call changes nothing."""
    run = start(tmp_path)
    run.finish()
    state = read_state(tmp_path / "tracking" / "run")
    assert state["status"] == "finished" and state["finished"]
    run.finish("failed")
    assert read_state(tmp_path / "tracking" / "run") == state


def test_context_manager_finishes(tmp_path: Path) -> None:
    """Leaving the context normally finishes the run."""
    with start(tmp_path) as run:
        assert isinstance(run, CsvRun)
    assert read_state(tmp_path / "tracking" / "run")["status"] == "finished"


def test_failed_run(tmp_path: Path) -> None:
    """An exception in the context marks the run failed and propagates."""
    with pytest.raises(RuntimeError, match="boom"):
        with start(tmp_path):
            raise RuntimeError("boom")
    assert read_state(tmp_path / "tracking" / "run")["status"] == "failed"


def test_start_group(tmp_path: Path) -> None:
    """``start_group`` makes one run per name in the given group, each with its own config."""
    runs = CsvTracker().start_group(
        root=tmp_path,
        group="g/s",
        names=["T300", "T310"],
        tags=["amber"],
        configs=[{"replica_index": 0}, {"replica_index": 1}],
    )
    assert [run.name for run in runs] == ["T300", "T310"]
    assert len({run.id for run in runs}) == 2
    for i, name in enumerate(["T300", "T310"]):
        state = read_state(tmp_path / "tracking" / name)
        assert state["group"] == "g/s" and state["config"] == {"replica_index": i}


def test_group_lengths_must_match(tmp_path: Path) -> None:
    """Lists of different lengths are rejected."""
    with pytest.raises(ValueError, match="differ in length"):
        CsvTracker().start_group(root=tmp_path, group="g", names=["a", "b"], tags=[], configs=[{}])


def test_resume_truncates_after_checkpoint(tmp_path: Path) -> None:
    """A resume drops rows after the checkpoint step and the new attempt's rows follow."""
    tracker = CsvTracker()
    names = ["T300", "T310"]
    runs = tracker.start_group(
        root=tmp_path, group="g/s", names=names, tags=["amber"], configs=[{}, {}]
    )
    for run in runs:
        run.artifact(tmp_path / "a.dcd")
        for step in (10, 20, 30):
            run.log({"x": float(step)}, step=step)
    ids = [run.id for run in runs]

    resumed = tracker.resume_group(
        root=tmp_path,
        group="g/s",
        names=names,
        ids=ids,
        tags=["amber"],
        configs=[{"new": 1}, {"new": 2}],
        step=20,
    )
    assert [run.id for run in resumed] == ids
    for run in resumed:
        run.log({"x": 25.0}, step=25)
    for name in names:
        run_dir = tmp_path / "tracking" / name
        assert read_metrics(run_dir) == [
            ["step", "key", "value"],
            ["10", "x", "10.0"],
            ["20", "x", "20.0"],
            ["25", "x", "25.0"],
        ]
        state = read_state(run_dir)
        assert state["status"] == "running" and state["finished"] is None
        assert state["config"] == {"new": names.index(name) + 1}
        assert state["artifacts"] == [str((tmp_path / "a.dcd").resolve())]


def test_resume_reopens_finished_run(tmp_path: Path) -> None:
    """A run that was finished or failed is running again after a resume."""
    run = start(tmp_path)
    run.log({"x": 1.0}, step=5)
    run.finish("failed")
    (resumed,) = CsvTracker().resume_group(
        root=tmp_path, group="g/s", names=["run"], ids=[run.id], tags=[], configs=[{}], step=5
    )
    assert read_state(tmp_path / "tracking" / "run")["status"] == "running"
    resumed.finish()
    assert read_state(tmp_path / "tracking" / "run")["status"] == "finished"


def test_resume_skips_torn_rows(tmp_path: Path) -> None:
    """A half-written last line from a kill is dropped on resume."""
    run = start(tmp_path)
    run.log({"x": 1.0}, step=5)
    with (tmp_path / "tracking" / "run" / "metrics.csv").open("a") as f:
        f.write("7,x")
    CsvTracker().resume_group(
        root=tmp_path, group="g/s", names=["run"], ids=[run.id], tags=[], configs=[{}], step=9
    )
    assert read_metrics(tmp_path / "tracking" / "run") == [
        ["step", "key", "value"],
        ["5", "x", "1.0"],
    ]


def test_resume_unknown_id_starts_new_run(tmp_path: Path) -> None:
    """An id that is not found starts a new run under its name."""
    (run,) = CsvTracker().resume_group(
        root=tmp_path,
        group="g/s",
        names=["T300"],
        ids=["f" * 32],
        tags=["amber"],
        configs=[{"a": 1}],
        step=10,
    )
    assert run.id != "f" * 32 and run.name == "T300"
    state = read_state(tmp_path / "tracking" / "T300")
    assert state["status"] == "running" and state["group"] == "g/s"


def test_record_outputs_skips_missing_files(tmp_path: Path) -> None:
    """Only existing files are referenced."""
    run = start(tmp_path)
    present = tmp_path / "present.dcd"
    present.write_text("x")
    record_outputs(run, [present, tmp_path / "missing.dcd"])
    assert read_state(tmp_path / "tracking" / "run")["artifacts"] == [str(present.resolve())]


def test_load_csv_tracker() -> None:
    """``csv`` is built in."""
    assert isinstance(load_tracker("csv"), CsvTracker)


def test_unknown_tracker() -> None:
    """An unknown name raises ``ValueError`` listing the installed trackers."""
    with pytest.raises(ValueError, match="nope.*csv"):
        load_tracker("nope")


def test_entry_point_tracker(monkeypatch: pytest.MonkeyPatch) -> None:
    """A tracker registered under ``md_simulations.trackers`` is loaded by name and listed on a miss."""

    class Mine(CsvTracker):
        """Test tracker."""

    seen = []

    def fake_entry_points(*, group: str) -> list:
        """Stand in for the installed entry points."""
        seen.append(group)
        return [SimpleNamespace(name="mine", load=lambda: Mine)]

    monkeypatch.setattr(tracking, "entry_points", fake_entry_points)
    assert isinstance(load_tracker("mine"), Mine)
    assert seen == ["md_simulations.trackers"]
    with pytest.raises(ValueError, match="csv, mine"):
        load_tracker("nope")


def test_entry_point_must_be_a_tracker(monkeypatch: pytest.MonkeyPatch) -> None:
    """An entry point loading something else raises ``TypeError``."""
    monkeypatch.setattr(
        tracking,
        "entry_points",
        lambda *, group: [SimpleNamespace(name="bad", load=lambda: dict)],
    )
    with pytest.raises(TypeError, match="Tracker subclass"):
        load_tracker("bad")
