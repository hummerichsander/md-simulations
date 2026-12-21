import json
import struct
from collections.abc import Callable
from pathlib import Path

import openmm
import openmm.app as app
import pytest

from md_simulations.core.forces import count_frames
from md_simulations.core.remd.io import (
    CHECKPOINT_STATE,
    ENERGIES_HEADER,
    FrameWriter,
    atomic_write,
    read_checkpoint,
    truncate_dcd,
)
from md_simulations.run_layout import RunLayout

DCD_HEADER = 276
INTERVAL = 4


def _frame(simulation: app.Simulation) -> openmm.State:
    """Advance the simulation one interval and read the state a frame is written from."""
    simulation.step(INTERVAL)
    return simulation.context.getState(
        getEnergy=True, getPositions=True, getForces=True, enforcePeriodicBox=True
    )


def _write_frames(layout: RunLayout, simulation: app.Simulation, n: int, full: bool) -> None:
    """Write *n* frames, at steps ``INTERVAL, 2 * INTERVAL, ...``, and close the writer."""
    writer = FrameWriter(
        layout, simulation.topology, simulation.integrator.getStepSize(), INTERVAL, full
    )
    for i in range(1, n + 1):
        writer.write(i * INTERVAL, _frame(simulation))
    writer.close()


def _steps(layout: RunLayout) -> list[int]:
    """Read the step column of ``energies.csv``."""
    rows = layout.energies.read_text().splitlines()[1:]
    return [int(row.split(",")[0]) for row in rows]


def test_frame_writer_writes_what_it_says(
    simulation: app.Simulation, dcd_frames: Callable[[Path], int], tmp_path: Path
) -> None:
    """A full writer fills energies, DCD and forces frame for frame; a plain one writes energies only."""
    full, plain = RunLayout(tmp_path / "full"), RunLayout(tmp_path / "plain")
    _write_frames(full, simulation, 3, full=True)
    _write_frames(plain, simulation, 3, full=False)

    assert full.energies.read_text().startswith(ENERGIES_HEADER)
    assert _steps(full) == [4, 8, 12]
    assert dcd_frames(full.trajectory) == 3
    assert count_frames(full.forces) == 3
    assert _steps(plain) == [4, 8, 12]
    assert not plain.trajectory.exists() and not plain.forces.exists()


def test_checkpoint_round_trips_including_run_ids(tmp_path: Path) -> None:
    """A state written atomically reads back as written, and a directory without one reads as None."""
    assert read_checkpoint(tmp_path) is None
    state = {"step": 120, "run_ids": ["a1", "b2"], "replica_at": [1, 0]}
    directory = RunLayout(tmp_path).checkpoint_dir
    directory.mkdir()
    atomic_write(directory / CHECKPOINT_STATE, json.dumps(state).encode())
    assert read_checkpoint(tmp_path) == state
    assert not list(directory.glob("*.tmp"))


def test_truncation_cuts_every_output_back_to_the_checkpoint_step(
    simulation: app.Simulation, dcd_frames: Callable[[Path], int], tmp_path: Path
) -> None:
    """Resuming at step 12 leaves exactly the frames up to 12 in CSV, DCD and forces, and appends at 16."""
    layout = RunLayout(tmp_path)
    _write_frames(layout, simulation, 5, full=True)
    whole = layout.trajectory.read_bytes()
    frame_size = (len(whole) - DCD_HEADER) // 5

    writer = FrameWriter(
        layout, simulation.topology, simulation.integrator.getStepSize(), INTERVAL, True, 12
    )
    assert _steps(layout) == [4, 8, 12]
    assert count_frames(layout.forces) == 3
    cut = layout.trajectory.read_bytes()
    assert dcd_frames(layout.trajectory) == 3
    assert struct.unpack_from("<i", cut, 20)[0] == 12
    assert cut[DCD_HEADER:] == whole[DCD_HEADER : DCD_HEADER + 3 * frame_size]

    writer.write(16, _frame(simulation))
    writer.close()
    assert _steps(layout) == [4, 8, 12, 16]
    assert dcd_frames(layout.trajectory) == 4
    assert count_frames(layout.forces) == 4


def test_resume_rejects_a_csv_behind_the_checkpoint(
    simulation: app.Simulation, tmp_path: Path
) -> None:
    """An energies file that lost rows the checkpoint counts on stops the resume, naming the file."""
    layout = RunLayout(tmp_path)
    _write_frames(layout, simulation, 2, full=False)
    with pytest.raises(ValueError, match="energies.csv"):
        FrameWriter(layout, simulation.topology, 0.002, INTERVAL, False, 12)


def test_resume_rejects_a_dcd_behind_the_checkpoint(
    simulation: app.Simulation, tmp_path: Path
) -> None:
    """A DCD with fewer frames than the checkpoint expects stops the resume, naming the file."""
    layout = RunLayout(tmp_path)
    _write_frames(layout, simulation, 2, full=True)
    with pytest.raises(ValueError, match="trajectory.dcd"):
        truncate_dcd(layout.trajectory, 3)
