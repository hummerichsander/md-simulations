from pathlib import Path
from typing import Literal

import numpy as np
import openmm.app as app
import openmm.unit as unit
import pytest

from md_simulations.core.forces import read_forces
from md_simulations.core.reporters import ForceReporter, TrackerReporter, add_standard_reporters
from md_simulations.tracking import TrackedRun


class _Run(TrackedRun):
    """A tracked run that keeps what was logged in a list."""

    def __init__(self) -> None:
        self.rows: list[tuple[int, dict[str, float]]] = []

    @property
    def id(self) -> str:
        """Fixed identifier."""
        return "run"

    @property
    def name(self) -> str:
        """Fixed name."""
        return "run"

    def log(self, values: dict[str, float], *, step: int) -> None:
        """Keep the row."""
        self.rows.append((step, values))

    def event(self, message: str, **fields: object) -> None:
        """Ignore events."""

    def artifact(self, path: Path) -> None:
        """Ignore artifacts."""

    def finish(self, status: Literal["finished", "failed"] = "finished") -> None:
        """Ignore the end."""


def test_force_reporter_writes_frames_atoms_three_at_its_interval(
    simulation: app.Simulation, tmp_path: Path
) -> None:
    """Ten steps at interval two leave five frames of shape (atoms, 3) in float32."""
    simulation.reporters.append(ForceReporter(str(tmp_path / "forces.npy"), 2))
    simulation.step(10)

    forces = read_forces(tmp_path / "forces.npy")
    assert forces.shape == (5, simulation.system.getNumParticles(), 3)
    assert forces.dtype == np.float32


def test_force_reporter_writes_the_forces_of_the_context_for_its_atom_subset(
    simulation: app.Simulation, tmp_path: Path
) -> None:
    """The last frame is the context's own force at that step, restricted to the subset, in kJ/mol/nm."""
    subset = [1, 3, 5]
    simulation.reporters.append(ForceReporter(str(tmp_path / "forces.npy"), 2, atomSubset=subset))
    simulation.step(4)

    state = simulation.context.getState(getForces=True)
    full = state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer)
    assert np.array_equal(read_forces(tmp_path / "forces.npy")[-1], full[subset].astype(np.float32))


def test_tracker_reporter_asks_for_energies_at_the_next_multiple(
    simulation: app.Simulation,
) -> None:
    """Three steps in at interval five, the next report is two steps away and wants the energy."""
    reporter = TrackerReporter(run=_Run(), report_interval=5)
    simulation.step(3)

    assert reporter.describeNextReport(simulation) == {
        "steps": 2,
        "periodic": None,
        "include": ["energy"],
    }


def test_tracker_reporter_emits_one_metric_row_per_report(simulation: app.Simulation) -> None:
    """Ten steps at interval five give rows at steps 5 and 10, each with total = potential + kinetic."""
    run = _Run()
    simulation.reporters.append(TrackerReporter(run=run, report_interval=5))
    simulation.context.setVelocitiesToTemperature(300.0, 1)
    simulation.step(10)

    assert [step for step, _ in run.rows] == [5, 10]
    for _, values in run.rows:
        assert values["energy/total"] == values["energy/potential"] + values["energy/kinetic"]
        assert values["temperature"] > 0.0


@pytest.mark.parametrize("write_forces", [True, False])
def test_add_standard_reporters_attaches_what_the_config_asks_for(
    simulation: app.Simulation, tmp_path: Path, write_forces: bool
) -> None:
    """The trajectory and energy files are always written, the forces only when asked for."""
    add_standard_reporters(
        simulation,
        tmp_path,
        report_interval=5,
        output_freq=2,
        num_steps=10,
        write_forces=write_forces,
    )
    simulation.step(10)

    assert (tmp_path / "trajectory.dcd").stat().st_size > 0
    assert len((tmp_path / "energies.csv").read_text().splitlines()) == 1 + 5
    assert (tmp_path / "forces.npy").exists() is write_forces
    assert any(isinstance(r, ForceReporter) for r in simulation.reporters) is write_forces
