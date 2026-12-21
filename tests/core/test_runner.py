import logging
from pathlib import Path

import numpy as np
import openmm.app as app
import openmm.unit as unit
import pytest

from md_simulations.core.runner import run_simulation_loop, save_structure


@pytest.mark.parametrize(("num_steps", "output_freq"), [(7, 3), (6, 3)])
def test_the_loop_advances_exactly_num_steps(
    simulation: app.Simulation, num_steps: int, output_freq: int
) -> None:
    """With and without a trailing remainder, the simulation ends ``num_steps`` further on."""
    run_simulation_loop(simulation, num_steps=num_steps, output_freq=output_freq)

    assert simulation.currentStep == num_steps


def test_the_loop_steps_in_chunks_with_a_short_last_one(
    simulation: app.Simulation, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Steps come in chunks of the output interval so reporters flush, then the remainder."""
    chunks: list[int] = []
    monkeypatch.setattr(simulation, "step", chunks.append)

    run_simulation_loop(simulation, num_steps=7, output_freq=3)

    assert chunks == [3, 3, 1]


def test_save_structure_writes_the_current_frame_as_a_pdb(
    simulation: app.Simulation, tmp_path: Path
) -> None:
    """The returned path holds the positions the context has now, not the initial ones."""
    simulation.context.setVelocitiesToTemperature(300.0, 1)
    simulation.step(20)
    path = save_structure(simulation, tmp_path / "frame.pdb")

    written = np.array(app.PDBFile(str(path)).getPositions().value_in_unit(unit.nanometer))
    state = simulation.context.getState(getPositions=True)
    now = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    assert path == tmp_path / "frame.pdb"
    assert written.shape == now.shape
    assert np.allclose(written, now, atol=1e-4)


def test_save_structure_logs_what_it_saved(
    simulation: app.Simulation, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The label and the path go to the logger that was passed."""
    with caplog.at_level(logging.INFO, logger="runner-test"):
        save_structure(simulation, tmp_path / "a.pdb", logging.getLogger("runner-test"), "start")

    assert f"Saving start → {tmp_path / 'a.pdb'}" in caplog.messages
