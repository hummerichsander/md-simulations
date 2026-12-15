"""Run tracking: a simulation is a run, a replica set is a group of runs.

Engines log through the :class:`Tracker` interface. :class:`CsvTracker` is the built-in default;
others are discovered through the ``md_simulations.trackers`` entry point. :func:`select_tracker`
chooses one and :func:`open_runs` opens the runs of a simulation through it. Stdlib only at import
time; :func:`select_tracker` reads the workspace, which needs only the core install."""

import csv
import json
import os
import uuid
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from importlib.metadata import entry_points
from numbers import Real
from pathlib import Path
from typing import Any, Literal

TRACKERS_ENTRY_POINT = "md_simulations.trackers"
TRACKING_DIR = "tracking"
METRICS_FILE = "metrics.csv"
RUN_FILE = "run.json"


class TrackedRun(ABC):
    """One logged run: scalar metrics per step, events, and references to output files."""

    @property
    @abstractmethod
    def id(self) -> str:
        """Identifier that :meth:`Tracker.resume_group` continues the run from."""
        raise NotImplementedError

    @property
    @abstractmethod
    def name(self) -> str:
        """Name of the run within its group."""
        raise NotImplementedError

    @abstractmethod
    def log(self, values: dict[str, float], *, step: int) -> None:
        """Record scalar values at a simulation step.

        :param values: Metric name to value.
        :param step: Simulation step the values belong to."""
        raise NotImplementedError

    @abstractmethod
    def event(self, message: str, **fields: object) -> None:
        """Record a free-text event with optional structured fields."""
        raise NotImplementedError

    @abstractmethod
    def artifact(self, path: Path) -> None:
        """Reference an output file, leaving it where it is."""
        raise NotImplementedError

    @abstractmethod
    def finish(self, status: Literal["finished", "failed"] = "finished") -> None:
        """End the run with a final status."""
        raise NotImplementedError

    def __enter__(self) -> "TrackedRun":
        """Enter the run's context."""
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        """Finish as failed on an exception and as finished otherwise, never suppressing it."""
        self.finish("failed" if exc else "finished")


class Tracker(ABC):
    """Factory of tracked runs."""

    @abstractmethod
    def start(
        self, *, root: Path, group: str, name: str, tags: list[str], config: dict
    ) -> TrackedRun:
        """Start the run of one simulation.

        :param root: The simulation's output directory.
        :param group: Group the run belongs to.
        :param config: Configuration the run records."""
        raise NotImplementedError

    @abstractmethod
    def start_group(
        self, *, root: Path, group: str, names: list[str], tags: list[str], configs: list[dict]
    ) -> list[TrackedRun]:
        """Start one run per name, all in ``group`` as the caller passes it.

        :param configs: One configuration per name."""
        raise NotImplementedError

    @abstractmethod
    def resume_group(
        self,
        *,
        root: Path,
        group: str,
        names: list[str],
        ids: list[str],
        tags: list[str],
        configs: list[dict],
        step: int,
    ) -> list[TrackedRun]:
        """Continue the runs :meth:`start_group` made, dropping what they logged after ``step``.

        An id that can no longer be found starts a new run under its name.

        :param ids: One run id per name, as :attr:`TrackedRun.id` returned them."""
        raise NotImplementedError


def run_config(config: Any, root: Path) -> dict[str, Any]:
    """Build the config a run records: the simulation config plus where its files are."""
    return config.model_dump(mode="json") | {"output_dir": str(root.resolve())}


def open_runs(
    tracker: Tracker,
    config: Any,
    root: Path,
    *,
    names: list[str] | None = None,
    resume: dict[str, Any] | None = None,
) -> list[TrackedRun]:
    """Open the tracked runs of one simulation: one run, or a group with one run per name.

    The group is named ``<tracking_group>/<tracking_name>``, and each run records its
    ``replica_index``. The caller enters the runs.

    :param config: A simulation config with ``engine``, ``tracking_group`` and ``tracking_name``.
    :param root: The simulation's output directory.
    :param names: One run name per replica; ``None`` opens a single run named after the config.
    :param resume: ``{"ids": [...], "step": int}`` of an earlier attempt to continue, with ``names``.
    :raises ValueError: If ``resume`` is given without ``names``."""
    recorded = run_config(config, root)
    if names is None:
        if resume is not None:
            raise ValueError("resume needs names: only a group of runs is resumed")
        return [
            tracker.start(
                root=root,
                group=config.tracking_group,
                name=config.tracking_name,
                tags=[config.engine],
                config=recorded,
            )
        ]
    group = f"{config.tracking_group}/{config.tracking_name}"
    configs = [recorded | {"replica_index": i} for i in range(len(names))]
    if resume is None:
        return tracker.start_group(
            root=root, group=group, names=names, tags=[config.engine], configs=configs
        )
    return tracker.resume_group(
        root=root,
        group=group,
        names=names,
        ids=resume["ids"],
        tags=[config.engine],
        configs=configs,
        step=resume["step"],
    )


def record_outputs(run: TrackedRun, paths: list[Path]) -> None:
    """Reference the output files of a simulation from its run, skipping missing ones."""
    for path in paths:
        if path.exists():
            run.artifact(path)


def _now() -> str:
    """Current UTC time as an ISO 8601 string."""
    return datetime.now(timezone.utc).isoformat()


def _write_json(path: Path, data: dict[str, Any]) -> None:
    """Write ``data`` to ``path`` through a temp file, so a kill never leaves half a file."""
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str))
    os.replace(tmp, path)


class CsvRun(TrackedRun):
    """Run stored in ``<root>/tracking/<name>/``: ``metrics.csv`` and ``run.json``."""

    def __init__(self, *, directory: Path, state: dict[str, Any]) -> None:
        """Open the run's metrics file for appending.

        :param directory: The run's directory, holding a ``metrics.csv`` with its header.
        :param state: Contents of ``run.json``."""
        self.directory = directory
        self.state = state
        self._metrics = (directory / METRICS_FILE).open("a", newline="")
        self._writer = csv.writer(self._metrics)
        self._save()

    @property
    def id(self) -> str:
        """Identifier of the run."""
        return self.state["id"]

    @property
    def name(self) -> str:
        """Name of the run."""
        return self.state["name"]

    def log(self, values: dict[str, float], *, step: int) -> None:
        """Append one ``step,key,value`` row per value.

        :raises TypeError: If a key is not a string or a value is not a real number; nothing is written."""
        for key, value in values.items():
            if not isinstance(key, str):
                raise TypeError(f"metric name must be a string, got {key!r}")
            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(f"metric {key!r} must be a number, got {value!r}")
        self._writer.writerows((step, key, float(value)) for key, value in values.items())
        self._metrics.flush()

    def event(self, message: str, **fields: object) -> None:
        """Append an event to ``run.json``."""
        self.state["events"].append(
            {"step": None, "message": message, "fields": fields, "time": _now()}
        )
        self._save()

    def artifact(self, path: Path) -> None:
        """Append the resolved path to ``run.json``."""
        self.state["artifacts"].append(str(path.resolve()))
        self._save()

    def finish(self, status: Literal["finished", "failed"] = "finished") -> None:
        """Set the final status and close the metrics file; a second call changes nothing."""
        if self.state["status"] != "running":
            return
        self.state["status"] = status
        self.state["finished"] = _now()
        self._metrics.close()
        self._save()

    def _save(self) -> None:
        """Rewrite ``run.json`` atomically."""
        _write_json(self.directory / RUN_FILE, self.state)


class CsvTracker(Tracker):
    """Tracker that writes each run to ``<root>/tracking/<name>/``."""

    def start(self, *, root: Path, group: str, name: str, tags: list[str], config: dict) -> CsvRun:
        """Start a run, replacing the files of an earlier run of the same name."""
        directory = root / TRACKING_DIR / name
        directory.mkdir(parents=True, exist_ok=True)
        self._write_metrics(directory, [])
        state = {
            "id": uuid.uuid4().hex,
            "name": name,
            "group": group,
            "tags": list(tags),
            "config": config,
            "status": "running",
            "started": _now(),
            "finished": None,
            "artifacts": [],
            "events": [],
        }
        return CsvRun(directory=directory, state=state)

    def start_group(
        self, *, root: Path, group: str, names: list[str], tags: list[str], configs: list[dict]
    ) -> list[CsvRun]:
        """Start one run per name."""
        self._check_lengths(names=names, configs=configs)
        return [
            self.start(root=root, group=group, name=name, tags=tags, config=config)
            for name, config in zip(names, configs)
        ]

    def resume_group(
        self,
        *,
        root: Path,
        group: str,
        names: list[str],
        ids: list[str],
        tags: list[str],
        configs: list[dict],
        step: int,
    ) -> list[CsvRun]:
        """Reopen each run with that id, keeping only its rows up to ``step``."""
        self._check_lengths(names=names, ids=ids, configs=configs)
        runs = []
        for name, run_id, config in zip(names, ids, configs):
            if (directory := self._find(root, run_id)) is None:
                runs.append(self.start(root=root, group=group, name=name, tags=tags, config=config))
                continue
            state = json.loads((directory / RUN_FILE).read_text())
            state |= {"group": group, "tags": list(tags), "config": config}
            state |= {"status": "running", "finished": None}
            self._write_metrics(directory, self._rows_up_to(directory / METRICS_FILE, step))
            runs.append(CsvRun(directory=directory, state=state))
        return runs

    @staticmethod
    def _check_lengths(**lists: list) -> None:
        """Require the per-run lists to have one entry per name."""
        if len({len(values) for values in lists.values()}) > 1:
            raise ValueError(f"lists differ in length: { {k: len(v) for k, v in lists.items()} }")

    @staticmethod
    def _find(root: Path, run_id: str) -> Path | None:
        """Find the run directory whose ``run.json`` holds ``run_id``."""
        for path in sorted((root / TRACKING_DIR).glob(f"*/{RUN_FILE}")):
            try:
                if json.loads(path.read_text()).get("id") == run_id:
                    return path.parent
            except json.JSONDecodeError:
                continue
        return None

    @staticmethod
    def _rows_up_to(path: Path, step: int) -> list[list[str]]:
        """Read the rows of a metrics file with ``step`` at most the given one, skipping torn lines."""
        if not path.exists():
            return []
        with path.open(newline="") as f:
            rows = list(csv.reader(f))[1:]
        kept = []
        for row in rows:
            try:
                if len(row) == 3 and int(row[0]) <= step:
                    kept.append(row)
            except ValueError:
                continue
        return kept

    @staticmethod
    def _write_metrics(directory: Path, rows: list[list[str]]) -> None:
        """Replace ``metrics.csv`` by the header and ``rows``, atomically."""
        path = directory / METRICS_FILE
        tmp = path.with_name(f"{path.name}.tmp")
        with tmp.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["step", "key", "value"])
            writer.writerows(rows)
        os.replace(tmp, path)


def load_tracker(name: str) -> Tracker:
    """Return the tracker called ``name``: the built-in ``csv`` or an ``md_simulations.trackers`` entry point.

    :raises ValueError: If no tracker has that name; the message lists the installed ones.
    :raises TypeError: If the entry point does not load a :class:`Tracker` subclass."""
    if name == "csv":
        return CsvTracker()
    points = {point.name: point for point in entry_points(group=TRACKERS_ENTRY_POINT)}
    if name not in points:
        installed = ", ".join(sorted({"csv", *points}))
        raise ValueError(f"unknown tracker {name!r}; installed trackers: {installed}")
    cls = points[name].load()
    if not (isinstance(cls, type) and issubclass(cls, Tracker)):
        raise TypeError(f"entry point {name!r} must load a Tracker subclass, got {cls!r}")
    return cls()


class TrackerError(ValueError):
    """The tracker cannot be chosen or loaded: an invalid workspace, an unknown name, a broken plugin."""


def select_tracker(name: str | None) -> Tracker:
    """Return the tracker ``name``, else the workspace's ``tracker``, else ``csv``.

    :raises TrackerError: If the workspace is invalid, no tracker has that name, or the entry point
        fails to import or does not load a :class:`Tracker`; the message is the cause's."""
    from md_simulations.workspace import WorkspaceError, WorkspaceNotFound, load_workspace

    try:
        if name is None:
            try:
                name = load_workspace().tracker
            except WorkspaceNotFound:
                name = "csv"
        return load_tracker(name)
    except (WorkspaceError, ValueError, TypeError, ImportError) as err:
        raise TrackerError(str(err)) from err
