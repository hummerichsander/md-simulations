import json
import logging
from collections.abc import Callable
from pathlib import Path

import numpy as np
import openmm
import openmm.unit as unit
import pytest

from md_simulations.config.base import AmberConfig
from md_simulations.core.forces import FORCES_FILE, count_frames
from md_simulations.core.remd import driver
from md_simulations.core.remd.driver import ReplicaExchange, resolve_ladder, temperature_names
from md_simulations.core.system import BuiltSystem
from md_simulations.run_layout import RunLayout

CHECKPOINT_STEP = 120


def _rows(path: Path) -> list[str]:
    """Read the lines of a text file."""
    return path.read_text().splitlines()


def _steps(path: Path) -> list[int]:
    """Read the step column of a CSV with a header."""
    return [int(row.split(",")[0]) for row in _rows(path)[1:]]


def _runs(root: Path) -> dict[str, dict]:
    """Read the ``run.json`` of every tracked run below ``<root>/tracking``, by run name."""
    return {
        path.parent.name: json.loads(path.read_text())
        for path in sorted((root / "tracking").glob("*/run.json"))
    }


def test_the_ladder_is_explicit_or_geometric(remd_config: AmberConfig) -> None:
    """The ladder is given as temperatures, or built from the target up to t_max; rungs name their folders."""
    assert resolve_ladder(remd_config) == [300.0, 400.0]
    assert temperature_names([300.0, 400.4]) == ["T00_300K", "T01_400K"]

    geometric = remd_config.model_copy(
        update={
            "replica_exchange": remd_config.replica_exchange.model_copy(
                update={"temperatures": None, "t_max": 500.0, "n_replicas": 4}
            )
        }
    )
    ladder = resolve_ladder(geometric)
    assert (ladder[0], ladder[-1], len(ladder)) == (300.0, 500.0, 4)


def test_run_tracked_writes_the_recorded_outputs(
    straight_run: Path, dcd_frames: Callable[[Path], int]
) -> None:
    """One run writes the plain-MD files at the target, the folder of the other rung, and a tracked run each."""
    layout = RunLayout(straight_run)
    for path in (*layout.outputs(), layout.exchanges, layout.summary):
        assert path.stat().st_size > 0, path.name
    assert _steps(layout.energies) == list(range(10, 201, 10))
    assert dcd_frames(layout.trajectory) == 20
    assert np.load(layout.forces).shape == (20, 2, 3)

    other = straight_run / "T01_400K"
    assert _steps(other / "energies.csv") == list(range(10, 201, 10))
    assert dcd_frames(other / "trajectory.dcd") == 20
    assert count_frames(other / FORCES_FILE) == 20

    exchanges = _rows(layout.exchanges)
    assert exchanges[0] == "step,parity,replica_at_T00,replica_at_T01,accepted_T00_T01"
    assert len(exchanges) == 1 + 10
    for i, row in enumerate(exchanges[1:]):
        step, parity, *rest = row.split(",")
        assert (int(step), int(parity)) == (20 * (i + 1), i % 2)
        assert sorted(int(r) for r in rest[:2]) == [0, 1]
        assert rest[2] in (("",) if int(parity) else ("0", "1"))

    runs = _runs(straight_run)
    assert list(runs) == ["T00_300K", "T01_400K"]
    for info in runs.values():
        assert (info["status"], info["group"]) == ("finished", "argon/pair_remd")


def test_exchange_moves_temperatures_not_coordinates(
    built: BuiltSystem,
    remd_config: AmberConfig,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An accepted swap sets the integrators' temperatures, rescales velocities, keeps positions."""
    replicas = ReplicaExchange(
        built=built,
        config=remd_config,
        output_dir=tmp_path,
        runs=[None] * 2,  # type: ignore[list-item]
        logger=logging.getLogger("test"),
    )
    replicas.writers = [None] * 2
    replicas._exchanges = open(tmp_path / "exchanges.csv", "w")
    for r, simulation in enumerate(replicas.simulations):
        simulation.context.setVelocitiesToTemperature(replicas.temperatures[r] * unit.kelvin, r)
    monkeypatch.setattr(driver, "attempt_swaps", lambda e, b, replica_at, p, rng: ([1, 0], [0]))

    def snapshot(r: int) -> tuple[float, np.ndarray]:
        state = replicas.simulations[r].context.getState(getEnergy=True, getPositions=True)
        return state.getKineticEnergy()._value, state.getPositions(asNumpy=True)._value

    (ke0, pos0), (ke1, pos1) = snapshot(0), snapshot(1)
    replicas._exchange(replicas._sample())
    replicas._exchanges.close()

    assert replicas.replica_at == [1, 0]
    assert [s.integrator.getTemperature()._value for s in replicas.simulations] == [400, 300]
    (new_ke0, new_pos0), (new_ke1, new_pos1) = snapshot(0), snapshot(1)
    assert new_ke0 == pytest.approx(ke0 * 400 / 300)
    assert new_ke1 == pytest.approx(ke1 * 300 / 400)
    assert np.array_equal(new_pos0, pos0) and np.array_equal(new_pos1, pos1)


def test_resume_continues_the_same_trajectory(
    resumed_run: tuple[Path, int],
    killed_run: Path,
    straight_run: Path,
    dcd_frames: Callable[[Path], int],
) -> None:
    """A run killed past its checkpoint and resumed picks up at the checkpoint, with the frames of a straight run."""
    resumed, first_step = resumed_run
    assert first_step == CHECKPOINT_STEP

    killed, straight = RunLayout(killed_run), RunLayout(straight_run)
    layout = RunLayout(resumed)
    assert _steps(killed.energies)[-1] > CHECKPOINT_STEP
    for name in ("energies", "exchanges", "forces"):
        assert getattr(layout, name).exists() and getattr(straight, name).exists()
    assert _steps(layout.energies) == _steps(straight.energies)
    assert _steps(layout.exchanges) == _steps(straight.exchanges)
    assert count_frames(layout.forces) == count_frames(straight.forces)
    assert dcd_frames(layout.trajectory) == dcd_frames(straight.trajectory) == 20

    # the frames before the checkpoint are the killed run's own, not a restart's.
    kept = _rows(killed.energies)[: 1 + CHECKPOINT_STEP // 10]
    assert _rows(layout.energies)[: len(kept)] == kept
    frame_size = (len(killed.trajectory.read_bytes()) - 276) // dcd_frames(killed.trajectory)
    end = 276 + frame_size * (CHECKPOINT_STEP // 10)
    assert layout.trajectory.read_bytes()[276:end] == killed.trajectory.read_bytes()[276:end]

    before, after = _runs(killed_run), _runs(resumed)
    assert {info["status"] for info in before.values()} == {"failed"}
    assert {info["status"] for info in after.values()} == {"finished"}
    assert {name: info["id"] for name, info in after.items()} == {
        name: info["id"] for name, info in before.items()
    }


def test_resume_may_extend_num_steps(
    checkpointed: Path, remd_config: AmberConfig, run_remd: Callable[..., None]
) -> None:
    """A resume with a larger num_steps continues past the original end."""
    longer = remd_config.model_copy(update={"num_steps": 240})
    run_remd(longer, checkpointed, resume=True)
    layout = RunLayout(checkpointed)
    assert _steps(layout.energies) == list(range(10, 241, 10))
    assert _steps(layout.exchanges) == list(range(20, 241, 20))


def test_the_resume_flag_and_the_checkpoint_must_agree(
    straight_run: Path, tmp_path: Path, remd_config: AmberConfig, run_remd: Callable[..., None]
) -> None:
    """Resuming without a checkpoint, and running over one without resuming, both stop."""
    with pytest.raises(FileNotFoundError, match="no checkpoint to resume from"):
        run_remd(remd_config, tmp_path, resume=True)
    with pytest.raises(FileExistsError, match="holds a checkpoint"):
        run_remd(remd_config, straight_run)


def test_resume_rejects_another_ladder_or_output_grid(
    checkpointed: Path, remd_config: AmberConfig, run_remd: Callable[..., None], tmp_path: Path
) -> None:
    """A checkpoint of one ladder or output grid cannot be resumed with another."""
    rex = remd_config.replica_exchange
    other_ladder = remd_config.model_copy(
        update={"replica_exchange": rex.model_copy(update={"temperatures": [300.0, 450.0]})}
    )
    with pytest.raises(ValueError, match="ladder"):
        run_remd(other_ladder, checkpointed, resume=True)

    other_grid = remd_config.model_copy(update={"output_freq": 20})
    with pytest.raises(ValueError, match="output grid"):
        run_remd(other_grid, checkpointed, resume=True)


def test_barostat_is_rejected(built: BuiltSystem, remd_config: AmberConfig, tmp_path: Path) -> None:
    """An NPT system cannot be replica-exchanged with the potential-energy criterion."""
    built.system.addForce(openmm.MonteCarloBarostat(1.0 * unit.bar, 300 * unit.kelvin))
    with pytest.raises(NotImplementedError, match="barostat"):
        ReplicaExchange(
            built=built,
            config=remd_config,
            output_dir=tmp_path,
            runs=[None] * 2,  # type: ignore[list-item]
            logger=logging.getLogger("test"),
        )
