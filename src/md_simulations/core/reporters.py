import logging
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import openmm
import openmm.app as app
import openmm.unit as unit

from md_simulations.core.forces import ForceWriter
from md_simulations.core.thermo import degrees_of_freedom, kinetic_temperature
from md_simulations.run_layout import RunLayout
from md_simulations.tracking import TrackedRun


class ForceReporter:
    """Write per-atom (or per-bead) forces to a float32 ``.npy`` file.

    The array has shape (frames, atoms, 3), in kJ mol⁻¹ nm⁻¹, for every atom in *atomSubset*
    (all atoms when ``None``).

    :param reportInterval: Steps between successive force writes."""

    def __init__(
        self,
        file: str,
        reportInterval: int,
        atomSubset: list[int] | None = None,
    ) -> None:
        self._file = Path(file)
        self._reportInterval = reportInterval
        self._atomSubset = atomSubset
        # The site count is only known once a frame arrives, since atomSubset may be None.
        self._writer: ForceWriter | None = None

    def __del__(self) -> None:
        try:
            if self._writer is not None:
                self._writer.close()
        except Exception:
            pass

    def describeNextReport(self, simulation: app.Simulation) -> dict:
        steps = self._reportInterval - simulation.currentStep % self._reportInterval
        return {"steps": steps, "periodic": None, "include": ["forces"]}

    def report(self, simulation: app.Simulation, state: openmm.State) -> None:
        forces = np.asarray(
            state.getForces().value_in_unit(unit.kilojoules / unit.mole / unit.nanometer)
        )
        if self._atomSubset is not None:
            forces = forces[self._atomSubset]
        if self._writer is None:
            self._writer = ForceWriter(self._file, len(forces))
        self._writer.write(forces)


def add_standard_reporters(
    simulation: app.Simulation,
    output_dir: Path,
    report_interval: int,
    output_freq: int,
    num_steps: int,
    logger: logging.Logger | None = None,
    write_forces: bool = True,
) -> None:
    """Attach the standard reporters to *simulation* in-place.

    Adds a stdout ``StateDataReporter``, ``<output_dir>/trajectory.dcd``, ``energies.csv`` (step and
    configurational potential energy per frame) and, unless *write_forces* is false, ``forces.npy``.

    :param output_freq: Steps between DCD frame and force writes.
    :param num_steps: Total number of steps (used by the progress reporter)."""
    _log = logger or logging.getLogger(__name__)

    layout = RunLayout(output_dir)
    trajectory_dcd, energies_csv, forces_npy = layout.trajectory, layout.energies, layout.forces

    simulation.reporters.append(
        app.StateDataReporter(
            sys.stdout,
            reportInterval=report_interval,
            step=True,
            temperature=True,
            potentialEnergy=True,
            totalEnergy=True,
            progress=True,
            remainingTime=True,
            speed=True,
            totalSteps=num_steps,
            separator="\t",
        )
    )
    simulation.reporters.append(app.DCDReporter(str(trajectory_dcd), output_freq))
    simulation.reporters.append(
        app.StateDataReporter(
            str(energies_csv),
            reportInterval=output_freq,
            step=True,
            potentialEnergy=True,
            separator=",",
        )
    )
    if write_forces:
        simulation.reporters.append(ForceReporter(str(forces_npy), output_freq))

    _log.info(f"DCD trajectory → {trajectory_dcd}")
    _log.info(f"Energies       → {energies_csv}")
    _log.info(
        f"Forces         → {forces_npy}" if write_forces else "Forces         → (not written)"
    )


class TrackerReporter:
    """OpenMM reporter that logs energies, temperature and speed to a tracked run."""

    def __init__(self, *, run: TrackedRun, report_interval: int) -> None:
        """Create the reporter."""
        self.run = run
        self.report_interval = report_interval
        self.dof: int | None = None
        self.last: tuple[float, float] | None = None

    def describeNextReport(self, simulation: app.Simulation) -> dict[str, Any]:
        """Ask for energies at the next multiple of the report interval."""
        steps = self.report_interval - simulation.currentStep % self.report_interval
        return {"steps": steps, "periodic": None, "include": ["energy"]}

    def report(self, simulation: app.Simulation, state: openmm.State) -> None:
        """Log the state at the current step."""
        if self.dof is None:
            self.dof = degrees_of_freedom(simulation.system)
        potential = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        kinetic = state.getKineticEnergy().value_in_unit(unit.kilojoule_per_mole)
        values = {
            "energy/potential": potential,
            "energy/kinetic": kinetic,
            "energy/total": potential + kinetic,
            "temperature": kinetic_temperature(kinetic, self.dof),
        }

        now, ps = time.time(), state.getTime().value_in_unit(unit.picosecond)
        if self.last is not None and now > self.last[0]:
            values["speed/ns_per_day"] = (ps - self.last[1]) * 86.4 / (now - self.last[0])
        self.last = (now, ps)
        self.run.log(values, step=simulation.currentStep)
