"""Files of a replica-exchange run: per-temperature frame writer, checkpoint state, truncation on resume.

The checkpoint is ``checkpoint/state.json`` (written last and atomically), the context checkpoints beside
it and the DCD, forces and CSV files of :class:`FrameWriter`; a resume cuts each back to the checkpointed step."""

import json
import os
import struct
from collections.abc import Callable
from pathlib import Path
from typing import Any

import openmm
import openmm.app as app
import openmm.unit as unit

from md_simulations.core.forces import ForceWriter
from md_simulations.run_layout import RunLayout

CHECKPOINT_STATE = "state.json"
ENERGIES_HEADER = '#"Step","Potential Energy (kJ/mole)"\n'

KJ = unit.kilojoules_per_mole
_FORCE = unit.kilojoules_per_mole / unit.nanometer


def complete_rows(path: Path, step: int, rows: int) -> None:
    """Cut a CSV with a header and a ``step`` first column back to the rows up to *step*.

    A trailing line a kill cut short is dropped as well. Fewer than *rows* rows is an error, since
    appending after missing rows would shift this file against the others."""
    kept = _rewrite_lines(
        path, lambda i, line: i == 0 or (line.endswith("\n") and int(line.split(",")[0]) <= step)
    )
    if kept - 1 != rows:
        raise ValueError(
            f"{path} holds {kept - 1} rows up to step {step}, the checkpoint needs {rows}"
        )


def read_checkpoint(output_dir: Path) -> dict | None:
    """Read ``checkpoint/state.json`` of an output directory, or ``None`` without a checkpoint."""
    path = RunLayout(output_dir).checkpoint_dir / CHECKPOINT_STATE
    return json.loads(path.read_text()) if path.exists() else None


def atomic_write(path: Path, data: bytes) -> None:
    """Write a file so that readers see the old or the new content, never a part."""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _rewrite_lines(path: Path, keep: Callable[[int, str], bool]) -> int:
    """Keep only some lines of a text file, streaming; the file is replaced in place."""
    tmp = path.with_name(path.name + ".tmp")
    kept = 0
    with open(path) as src, open(tmp, "w") as dst:
        for i, line in enumerate(src):
            if keep(i, line):
                dst.write(line)
                kept += 1
    os.replace(tmp, path)
    return kept


def truncate_dcd(path: Path, frames: int) -> None:
    """Cut a DCD back to its first frames and fix its header, so it can be appended to."""
    with open(path, "r+b") as f:
        header = f.read(276)
        first_step, interval = struct.unpack_from("<ii", header, 12)
        box = struct.unpack_from("<i", header, 48)[0]
        n_atoms = struct.unpack_from("<i", header, 268)[0]
        frame_size = (56 if box else 0) + 3 * (8 + 4 * n_atoms)
        end = len(header) + frames * frame_size
        if os.fstat(f.fileno()).st_size < end:
            raise ValueError(f"{path} has fewer than the {frames} frames its checkpoint expects")
        f.truncate(end)
        f.seek(8)
        f.write(struct.pack("<i", frames))
        f.seek(20)
        f.write(struct.pack("<i", first_step + (frames - 1) * interval if frames else 0))


class FrameWriter:
    """The files of one temperature: ``energies.csv``, plus trajectory and forces when ``full``."""

    def __init__(
        self,
        layout: RunLayout,
        topology: app.Topology,
        timestep: Any,
        interval: int,
        full: bool,
        resume_step: int | None = None,
    ) -> None:
        layout.output_dir.mkdir(parents=True, exist_ok=True)
        self.interval = interval
        self.full = full
        self._dcd: app.DCDFile | None = None
        self._dcd_file = None
        self._forces = None
        energies, dcd, forces = layout.energies, layout.trajectory, layout.forces
        frames = 0 if resume_step is None else resume_step // interval
        if resume_step is None:
            self._energies = open(energies, "w")
            self._energies.write(ENERGIES_HEADER)
        else:
            complete_rows(energies, resume_step, frames)
            self._energies = open(energies, "a")
        if full:
            if resume_step is None:
                self._dcd_file = open(dcd, "wb")
                self._forces = ForceWriter(forces, topology.getNumAtoms())
            else:
                truncate_dcd(dcd, frames)
                self._forces = ForceWriter(forces, topology.getNumAtoms(), append=True)
                self._forces.truncate(frames)
                self._dcd_file = open(dcd, "r+b")
            self._dcd = app.DCDFile(
                self._dcd_file, topology, timestep, interval, interval, resume_step is not None
            )

    def due(self, step: int) -> bool:
        """Whether a frame is written at *step*."""
        return step % self.interval == 0

    def write(self, step: int, state: openmm.State) -> None:
        """Write one frame; *state* carries positions and forces if ``full``."""
        self._energies.write(f"{step},{state.getPotentialEnergy().value_in_unit(KJ)}\n")
        self._energies.flush()
        if self._dcd is not None and self._forces is not None:
            self._dcd.writeModel(
                state.getPositions(asNumpy=True), periodicBoxVectors=state.getPeriodicBoxVectors()
            )
            self._forces.write(state.getForces(asNumpy=True).value_in_unit(_FORCE))

    def sync(self) -> None:
        """Force everything written so far to disk."""
        for f in (self._energies, self._forces, self._dcd_file):
            if f is not None:
                f.flush()
                os.fsync(f.fileno())

    def close(self) -> None:
        """Close the files."""
        self._energies.close()
        if self._forces is not None and self._dcd_file is not None:
            self._forces.close()
            self._dcd_file.close()
