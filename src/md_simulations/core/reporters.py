import logging
import sys
from pathlib import Path

import numpy as np
import openmm
import openmm.app as app
import openmm.unit as unit

from md_simulations.core.forces import FORCES_FILE, ForceWriter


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

    trajectory_dcd = output_dir / "trajectory.dcd"
    energies_csv = output_dir / "energies.csv"
    forces_npy = output_dir / FORCES_FILE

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
