"""Temperature replica exchange MD (T-REMD) for OpenMM systems.

One simulation per replica runs at a rung of a temperature ladder; every ``exchange_interval``
steps neighbouring temperatures attempt to swap (Metropolis criterion of
:mod:`md_simulations.core.remd.exchange`). A swap exchanges the *temperatures* of two replicas
(``integrator.setTemperature``) and rescales their velocities by ``sqrt(T_new / T_old)``; no
coordinates move and ``replica_at[k]`` is all the bookkeeping. Frames are written before the swap
of the same step. The system must be NVT: the criterion uses the potential energy only.

Outputs at the target temperature are the plain-MD files plus ``exchanges.csv`` (one row per
attempt); the other temperatures write into ``T{k:02d}_{T:.0f}K/`` as ``other_output`` says.

Every ``checkpoint_interval`` steps ``checkpoint/`` receives each replica's context checkpoint and
``state.json``, written last and atomically, after every open output is fsynced. ``md-sim run
--resume`` cuts every output back to the checkpointed step and appends; the output intervals must
be unchanged and the platform and OpenMM version the same, and a checkpoint without ``--resume``
is an error. The resumed run is a valid continuation, not bitwise identical. The files and the checkpoint
format are in :mod:`md_simulations.core.remd.io`."""

import json
import logging
import math
import os
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import numpy as np
import openmm
import openmm.app as app
import openmm.unit as unit
from tqdm import tqdm

from md_simulations.core.remd.exchange import (
    ExchangeStats,
    attempt_swaps,
    attempted_pairs,
    geometric_ladder,
)
from md_simulations.core.remd.io import (
    CHECKPOINT_STATE,
    KJ,
    FrameWriter,
    atomic_write,
    complete_rows,
    read_checkpoint,
)
from md_simulations.core.runner import save_structure
from md_simulations.core.summary import write_simulation_summary
from md_simulations.core.system import BuiltSystem
from md_simulations.core.thermo import SpeedClock, degrees_of_freedom, state_metrics
from md_simulations.run_layout import RunLayout
from md_simulations.tracking import TrackedRun, Tracker, open_runs, record_outputs

_R = unit.MOLAR_GAS_CONSTANT_R.value_in_unit(unit.kilojoule_per_mole / unit.kelvin)
_BAROSTATS = (
    openmm.MonteCarloBarostat,
    openmm.MonteCarloAnisotropicBarostat,
    openmm.MonteCarloMembraneBarostat,
    openmm.MonteCarloFlexibleBarostat,
)


def resolve_ladder(config: Any) -> list[float]:
    """Resolve the temperature ladder of a simulation config, in Kelvin, ascending, from ``config.temperature``."""
    rex = config.replica_exchange
    if rex.temperatures is not None:
        return list(rex.temperatures)
    return geometric_ladder(config.temperature, rex.t_max, rex.n_replicas)


def temperature_names(temperatures: list[float]) -> list[str]:
    """Name every temperature as ``T{k:02d}_{T:.0f}K``, for its output folder and tracked run."""
    return [f"T{k:02d}_{t:.0f}K" for k, t in enumerate(temperatures)]


def rescale_velocities(simulation: app.Simulation, factor: float) -> None:
    """Scale the velocities of a simulation, which scales its kinetic energy by ``factor**2``."""
    velocities = simulation.context.getState(getVelocities=True).getVelocities(asNumpy=True)
    simulation.context.setVelocities(velocities * factor)


class ReplicaExchange:
    """Run T-REMD on one system, see the module docstring.

    :param built: The (already frozen) system; each replica's simulation is built from it.
    :param runs: One tracked run per temperature, in ladder order."""

    def __init__(
        self,
        *,
        built: BuiltSystem,
        config: Any,
        output_dir: Path,
        runs: list[TrackedRun],
        logger: logging.Logger,
        initialize_velocities: bool = True,
    ) -> None:
        system = built.system
        if any(isinstance(force, _BAROSTATS) for force in system.getForces()):
            raise NotImplementedError("replica exchange needs an NVT system, but it has a barostat")
        self.config = config
        self.rex = config.replica_exchange
        self.output_dir = output_dir
        self.layout = RunLayout(output_dir)
        self.runs = runs
        self.logger = logger
        self.initialize_velocities = initialize_velocities
        self.built = built
        self.system = system

        self.temperatures = resolve_ladder(config)
        self.names = temperature_names(self.temperatures)
        self.betas = [1.0 / (_R * t) for t in self.temperatures]
        if len(runs) != len(self.temperatures):
            raise ValueError(f"need {len(self.temperatures)} runs, got {len(runs)}")

        other_freq = self.rex.other_output_freq or config.output_freq
        freqs = [config.output_freq, self.rex.exchange_interval]
        if self.rex.other_output != "none":
            freqs.append(other_freq)
        self.chunk = min(freqs)
        self.log_every = self.chunk * max(1, round(config.report_interval / self.chunk))
        self.other_freq = other_freq

        self.simulations = [self._create_simulation(r) for r in self.indices]
        self.periodic = system.usesPeriodicBoundaryConditions()
        self.dof = degrees_of_freedom(system)

        self.replica_at = list(self.indices)
        self.parity = 0
        self.step = 0
        self.rng = np.random.default_rng(self.rex.seed)
        self.stats = ExchangeStats(len(self.temperatures))
        self.writers: list[FrameWriter | None] = []
        self._exchanges = None
        self._clocks = [SpeedClock() for _ in runs]

    @property
    def indices(self) -> range:
        """The replica indices, which are also the starting temperature indices."""
        return range(len(self.temperatures))

    def _create_simulation(self, r: int) -> app.Simulation:
        """Build the simulation of replica *r*, starting at temperature ``r``."""
        cfg = self.config
        return self.built.simulation(
            self.temperatures[r],
            friction=cfg.friction,
            timestep=cfg.timestep,
            integrator=cfg.integrator,
            seed=None if self.rex.seed is None else self.rex.seed + 1 + r,
        )

    def run(self, resume: dict | None = None) -> None:
        """Run to ``num_steps``, from the start or from a checkpoint state (:func:`read_checkpoint`)."""
        cfg = self.config
        if resume is None:
            self._initialise()
        else:
            self._restore(resume)
        self._open_outputs(resume)
        try:
            self.logger.info(
                f"Running T-REMD with {len(self.temperatures)} replicas at "
                f"{', '.join(f'{t:.1f}' for t in self.temperatures)} K for {cfg.num_steps:,} steps "
                f"(from step {self.step:,}, exchange every {self.rex.exchange_interval} steps)..."
            )
            n_chunks = math.ceil((cfg.num_steps - self.step) / self.chunk)
            for _ in tqdm(range(n_chunks), desc="T-REMD Progress"):
                self._advance(self.chunk)
                self.step += self.chunk
                self._boundary()
        finally:
            self._close_outputs()
        self._write_summary()
        self._log_statistics()
        self.logger.info("Simulation completed successfully!")
        self.logger.info(f"Output files: {self.output_dir}")

    def _initialise(self) -> None:
        """Save the initial structure and summary, minimise and thermalise every replica."""
        save_structure(
            self.simulations[0],
            self.layout.initial,
            self.logger,
            "initial structure",
        )
        self._write_summary()
        for r, simulation in enumerate(self.simulations):
            if self.config.minimize_energy:
                self.logger.info(f"Minimizing energy of replica {r}...")
                simulation.minimizeEnergy()
            if self.initialize_velocities:
                seed = [] if self.rex.seed is None else [self.rex.seed + 1 + r]
                simulation.context.setVelocitiesToTemperature(
                    self.temperatures[r] * unit.kelvin,  # type: ignore[arg-type]
                    *seed,
                )
        self.stats.touch_ends(self.replica_at)

    def _restore(self, state: dict) -> None:
        """Restore the contexts and the exchange state of a checkpoint."""
        saved = state["temperatures"]
        if len(saved) != len(self.temperatures) or not np.allclose(saved, self.temperatures):
            raise ValueError(f"the checkpoint ladder {saved} differs from {self.temperatures}")
        platform = self.simulations[0].context.getPlatform().getName()
        if state["platform"] != platform:
            raise ValueError(
                f"the checkpoint was written on the {state['platform']} platform, "
                f"this is {platform}; OpenMM checkpoints do not cross platforms"
            )
        if state["grid"] != self._grid():
            raise ValueError(
                f"the output grid changed since the checkpoint: {state['grid']} became "
                f"{self._grid()}; only num_steps may differ on resume"
            )
        self.step = state["step"]
        self.replica_at = list(state["replica_at"])
        self.parity = state["parity"]
        self.rng.bit_generator.state = state["rng_state"]
        self.stats = ExchangeStats.from_dict(state["stats"])
        directory = self.layout.checkpoint_dir
        for r, simulation in enumerate(self.simulations):
            simulation.context.loadCheckpoint((directory / state["files"][r]).read_bytes())
            simulation.context.setStepCount(self.step)
        for k, r in enumerate(self.replica_at):
            self.simulations[r].integrator.setTemperature(self.temperatures[k] * unit.kelvin)
        self.logger.info(f"Restored the checkpoint at step {self.step:,}.")

    def _open_outputs(self, resume: dict | None) -> None:
        """Open every output file, fresh or cut back to the checkpoint."""
        cfg, rex = self.config, self.rex
        resume_step = None if resume is None else resume["step"]
        timestep = self.simulations[0].integrator.getStepSize()
        self.writers = [
            FrameWriter(
                self.layout, self.built.topology, timestep, cfg.output_freq, True, resume_step
            )
        ]
        for k in range(1, len(self.temperatures)):
            if rex.other_output == "none":
                self.writers.append(None)
                continue
            self.writers.append(
                FrameWriter(
                    self.layout.replica(k, self.names),
                    self.built.topology,
                    timestep,
                    self.other_freq,
                    rex.other_output == "full",
                    resume_step,
                )
            )

        path = self.layout.exchanges
        if resume_step is None:
            self._exchanges = open(path, "w")
            n = len(self.temperatures)
            header = ["step", "parity"]
            header += [f"replica_at_T{k:02d}" for k in range(n)]
            header += [f"accepted_T{k:02d}_T{k + 1:02d}" for k in range(n - 1)]
            self._exchanges.write(",".join(header) + "\n")
        else:
            complete_rows(path, resume_step, resume_step // self.rex.exchange_interval)
            self._exchanges = open(path, "a")

    def _close_outputs(self) -> None:
        """Close every output file."""
        for writer in self.writers:
            if writer is not None:
                writer.close()
        if self._exchanges is not None:
            self._exchanges.close()

    def _advance(self, n_steps: int) -> None:
        """Step every replica, the only place that does."""
        for simulation in self.simulations:
            simulation.step(n_steps)

    def _boundary(self) -> None:
        """Write the outputs, exchange and checkpoint that are due at the current step."""
        step, rex = self.step, self.rex
        states = self._sample()
        for writer, state in zip(self.writers, states):
            if writer is not None and writer.due(step):
                writer.write(step, state)
        if step == self.config.num_steps:
            # the last sampled frame, before the final swap can move another replica to the target.
            save_structure(
                self.simulations[self.replica_at[0]],
                self.layout.final,
                self.logger,
                "final structure",
            )
        if step % rex.exchange_interval == 0:
            self._exchange(states)
        if step % self.log_every == 0:
            self._log_runs(states)
        if rex.checkpoint_interval and step % rex.checkpoint_interval == 0:
            self._checkpoint()

    def _sample(self) -> list[openmm.State]:
        """Read the states in ladder order, with positions and forces where a writer wants them."""
        states = []
        for k, r in enumerate(self.replica_at):
            writer = self.writers[k]
            full = writer is not None and writer.full and writer.due(self.step)
            state = self.simulations[r].context.getState(
                getEnergy=True, getPositions=full, getForces=full, enforcePeriodicBox=self.periodic
            )
            if not math.isfinite(state.getPotentialEnergy().value_in_unit(KJ)):
                raise ValueError(
                    f"non-finite potential energy at step {self.step}, replica {r} "
                    f"({self.temperatures[k]:.1f} K)"
                )
            states.append(state)
        return states

    def _exchange(self, states: list[openmm.State]) -> None:
        """Attempt the swaps of the current parity and move the temperatures."""
        energies = [s.getPotentialEnergy().value_in_unit(KJ) for s in states]
        new_replica_at, accepted = attempt_swaps(
            energies, self.betas, self.replica_at, self.parity, self.rng
        )
        old_k = {r: k for k, r in enumerate(self.replica_at)}
        for k, r in enumerate(new_replica_at):
            if old_k[r] != k:
                self.simulations[r].integrator.setTemperature(self.temperatures[k] * unit.kelvin)
                rescale_velocities(
                    self.simulations[r],
                    math.sqrt(self.temperatures[k] / self.temperatures[old_k[r]]),
                )
        self.replica_at = new_replica_at
        self.stats.record(self.parity, accepted, new_replica_at)

        n = len(self.temperatures)
        attempted = attempted_pairs(self.parity, n)
        flags = ["" if k not in attempted else str(int(k in accepted)) for k in range(n - 1)]
        row = [self.step, self.parity, *new_replica_at, *flags]
        assert self._exchanges is not None
        self._exchanges.write(",".join(str(v) for v in row) + "\n")
        self._exchanges.flush()
        self.parity = 1 - self.parity

    def _log_runs(self, states: list[openmm.State]) -> None:
        """Log every temperature's state, and the exchange statistics, to its tracked run."""
        for k, (run, state) in enumerate(zip(self.runs, states)):
            values = state_metrics(
                state.getPotentialEnergy().value_in_unit(KJ),
                state.getKineticEnergy().value_in_unit(KJ),
                self.dof,
                self._clocks[k],
                state.getTime().value_in_unit(unit.picosecond),
            )
            values["exchange/round_trips"] = self.stats.round_trips
            if k < len(self.temperatures) - 1:
                values["exchange/acceptance"] = self.stats.acceptance(k)
            run.log(values, step=self.step)

    def _grid(self) -> dict:
        """Describe what the output files are cut by, which a resume must not change."""
        other = None if self.rex.other_output == "none" else self.other_freq
        return {
            "output_freq": self.config.output_freq,
            "other_output": self.rex.other_output,
            "other_output_freq": other,
            "exchange_interval": self.rex.exchange_interval,
            "n_atoms": self.system.getNumParticles(),
        }

    def _checkpoint(self) -> None:
        """Write the checkpoint of the current step and drop the previous one.

        The outputs are synced first: a checkpoint ahead of its files after a node crash would
        shift them against each other on resume."""
        for writer in self.writers:
            if writer is not None:
                writer.sync()
        assert self._exchanges is not None
        self._exchanges.flush()
        os.fsync(self._exchanges.fileno())
        directory = self.layout.checkpoint_dir
        directory.mkdir(exist_ok=True)
        files = [f"replica_{r:02d}_{self.step}.chk" for r in self.indices]
        for simulation, name in zip(self.simulations, files):
            atomic_write(directory / name, simulation.context.createCheckpoint())
        state = {
            "step": self.step,
            "replica_at": self.replica_at,
            "parity": self.parity,
            "rng_state": self.rng.bit_generator.state,
            "stats": self.stats.to_dict(),
            "temperatures": self.temperatures,
            "platform": self.simulations[0].context.getPlatform().getName(),
            "openmm_version": openmm.version.version,
            "files": files,
            "grid": self._grid(),
            "run_ids": [run.id for run in self.runs],
        }
        atomic_write(directory / CHECKPOINT_STATE, json.dumps(state).encode())
        for old in directory.glob("replica_*.chk"):
            if old.name not in files:
                old.unlink()
        self.logger.info(f"Wrote checkpoint at step {self.step:,}.")

    def _write_summary(self) -> None:
        """Write ``simulation_summary.txt`` with the replica-exchange section."""
        rex, stats = self.rex, self.stats
        ps = rex.exchange_interval * self.config.timestep
        rows = [
            ("Temperatures", ", ".join(f"{t:.2f} K" for t in self.temperatures)),
            ("Exchange interval", f"{rex.exchange_interval:,} steps ({ps:.4g} ps)"),
            ("Exchange seed", "none (random)" if rex.seed is None else str(rex.seed)),
            (
                "Other temperatures",
                "none"
                if rex.other_output == "none"
                else f"{rex.other_output} every {self.other_freq:,} steps",
            ),
        ]
        if any(stats.attempts):
            for k, (low, high) in enumerate(zip(self.temperatures, self.temperatures[1:])):
                rows.append(
                    (
                        f"Acceptance {low:.1f}-{high:.1f} K",
                        f"{stats.acceptance(k):.3f} ({stats.accepted[k]}/{stats.attempts[k]})",
                    )
                )
            rows.append(("Round trips", str(stats.round_trips)))
        write_simulation_summary(
            self.output_dir,
            self.config,
            self.simulations[self.replica_at[0]],
            self.logger,
            extra_sections={"Replica exchange": rows},
            temperature=self.temperatures[0],
        )

    def _log_statistics(self) -> None:
        """Log the final acceptance per pair and the round trips."""
        for k, (low, high) in enumerate(zip(self.temperatures, self.temperatures[1:])):
            self.logger.info(
                f"Swap acceptance {low:.1f}-{high:.1f} K: {self.stats.acceptance(k):.3f} "
                f"({self.stats.accepted[k]}/{self.stats.attempts[k]})"
            )
        self.logger.info(f"Replica round trips: {self.stats.round_trips}")


def run_tracked(
    built: BuiltSystem,
    config: Any,
    output_dir: Path,
    tracker: Tracker,
    *,
    resume: bool,
    logger: logging.Logger,
    initialize_velocities: bool,
) -> None:
    """Run T-REMD with one tracked run per temperature, resuming from a checkpoint if asked.

    On resume the checkpointed attempt's runs continue as new attempts, so one simulation's logs
    stay in one run per temperature.

    :param built: The (already frozen) system.
    :raises FileExistsError: A checkpoint exists and *resume* is not set.
    :raises FileNotFoundError: *resume* is set and there is no checkpoint."""
    layout = RunLayout(output_dir)
    state = read_checkpoint(output_dir)
    if state is not None and not resume:
        raise FileExistsError(
            f"{layout.checkpoint_dir} holds a checkpoint: pass --resume to continue "
            "it, or remove it to start over."
        )
    if state is None and resume:
        raise FileNotFoundError(f"no checkpoint to resume from in {layout.checkpoint_dir}")

    names = temperature_names(resolve_ladder(config))
    with ExitStack() as stack:
        ids = None if state is None else {"ids": state["run_ids"], "step": state["step"]}
        runs = [
            stack.enter_context(run)
            for run in open_runs(tracker, config, output_dir, names=names, resume=ids)
        ]
        ReplicaExchange(
            built=built,
            config=config,
            output_dir=output_dir,
            runs=runs,
            logger=logger,
            initialize_velocities=initialize_velocities,
        ).run(state)

        for k, run in enumerate(runs):
            # Replica k >= 1 folders hold no structures or summary; record_outputs skips them.
            files = layout.replica(k, names).outputs() + [layout.exchanges, layout.summary]
            record_outputs(run, list(dict.fromkeys(files)))
