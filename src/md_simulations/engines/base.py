import logging
from abc import ABC, abstractmethod
from contextlib import ExitStack
from pathlib import Path

import openmm.unit as unit

from md_simulations.core.freezing import freeze_atoms
from md_simulations.core.remd.driver import ReplicaExchange, resolve_ladder, temperature_names
from md_simulations.core.remd.io import read_checkpoint
from md_simulations.core.reporters import TrackerReporter, add_standard_reporters
from md_simulations.core.runner import (
    run_simulation_loop,
    save_structure,
)
from md_simulations.core.summary import write_simulation_summary
from md_simulations.core.system import BuiltSystem
from md_simulations.run_layout import RunLayout
from md_simulations.tracking import CsvTracker, TrackedRun, Tracker, open_runs, record_outputs


class Engine(ABC):
    """Base class for all simulation engines.

    :param resume: Continue from the checkpoint of an earlier run (replica exchange only).
    :param tracker: Where runs are logged; a :class:`CsvTracker` if omitted."""

    def __init__(
        self,
        config,
        data_root: Path,
        logger: logging.Logger,
        resume: bool = False,
        *,
        tracker: Tracker | None = None,
    ) -> None:
        self.config = config
        self.data_root = data_root
        self.logger = logger
        self.resume = resume
        self.tracker = tracker if tracker is not None else CsvTracker()

    @abstractmethod
    def run(self) -> Path:
        """Run the simulation end-to-end."""
        raise NotImplementedError


class OpenMMEngine(Engine):
    """Shared OpenMM flow: build, integrate, minimise/equilibrate, run."""

    initialize_velocities: bool = True

    @abstractmethod
    def build_system(self) -> BuiltSystem:
        """Build the OpenMM system for this engine."""
        raise NotImplementedError

    def build(self) -> BuiltSystem:
        """Build the system and hold ``config.frozen_atoms``, if any, at zero mass."""
        built = self.build_system()
        if self.config.frozen_atoms is not None:
            freeze_atoms(built.system, built.topology, self.config.frozen_atoms, self.logger)
        return built

    def run(self) -> Path:
        """Run the simulation as one tracked run, or as a group of runs for replica exchange."""
        output_dir = self.config.output_dir(self.data_root)
        output_dir.mkdir(parents=True, exist_ok=True)
        if self.config.replica_exchange is not None:
            self.run_replica_exchange(output_dir)
            return output_dir
        if self.resume:
            raise ValueError("resume is only supported for replica-exchange runs")
        with open_runs(self.tracker, self.config, output_dir)[0] as run:
            self.simulate(output_dir, run)
            record_outputs(run, RunLayout(output_dir).outputs())
        return output_dir

    def simulate(self, output_dir: Path, run: TrackedRun) -> None:
        """Build, minimise, equilibrate and run the simulation, logging to *run*."""
        cfg = self.config
        built = self.build()

        self.logger.info("Creating simulation...")
        simulation = built.simulation(
            cfg.temperature, friction=cfg.friction, timestep=cfg.timestep, integrator=cfg.integrator
        )

        # Save the starting frame and parameter summary up front, before the run.
        save_structure(simulation, RunLayout(output_dir).initial, self.logger, "initial structure")
        write_simulation_summary(output_dir, cfg, simulation, self.logger)

        if cfg.minimize_energy:
            self.logger.info("Minimizing energy...")
            simulation.minimizeEnergy()
        if self.initialize_velocities:
            self.logger.info(f"Initializing velocities at {cfg.temperature} K...")
            simulation.context.setVelocitiesToTemperature(
                cfg.temperature * unit.kelvin  # type: ignore[arg-type]
            )

        self.logger.info("Setting up reporters...")
        add_standard_reporters(
            simulation,
            output_dir,
            report_interval=cfg.report_interval,
            output_freq=cfg.output_freq,
            num_steps=cfg.num_steps,
            logger=self.logger,
            write_forces=cfg.write_forces,
        )
        simulation.reporters.append(TrackerReporter(run=run, report_interval=cfg.report_interval))

        self.logger.info(
            f"Running {cfg.engine} MD for {cfg.num_steps:,} steps "
            f"(dt={cfg.timestep} ps, T={cfg.temperature} K)..."
        )
        run_simulation_loop(simulation, cfg.num_steps, cfg.output_freq)

        save_structure(simulation, RunLayout(output_dir).final, self.logger, "final structure")

        self.logger.info("Simulation completed successfully!")
        self.logger.info(f"Output files: {output_dir}")

    def run_replica_exchange(self, output_dir: Path) -> None:
        """Run T-REMD with one tracked run per temperature, resuming from a checkpoint if asked.

        On resume the checkpointed attempt's runs continue as new attempts, so one simulation's logs
        stay in one run per temperature."""
        cfg = self.config
        layout = RunLayout(output_dir)
        state = read_checkpoint(output_dir)
        if state is not None and not self.resume:
            raise FileExistsError(
                f"{layout.checkpoint_dir} holds a checkpoint: pass --resume to continue "
                "it, or remove it to start over."
            )
        if state is None and self.resume:
            raise FileNotFoundError(f"no checkpoint to resume from in {layout.checkpoint_dir}")

        temperatures = resolve_ladder(cfg)
        names = temperature_names(temperatures)
        with ExitStack() as stack:
            resume = None if state is None else {"ids": state["run_ids"], "step": state["step"]}
            runs = open_runs(self.tracker, cfg, output_dir, names=names, resume=resume)
            runs = [stack.enter_context(run) for run in runs]

            ReplicaExchange(
                built=self.build(),
                config=cfg,
                output_dir=output_dir,
                runs=runs,
                logger=self.logger,
                initialize_velocities=self.initialize_velocities,
            ).run(state)

            for k, run in enumerate(runs):
                # Replica k >= 1 folders hold no structures or summary; record_outputs skips them.
                files = layout.replica(k, names).outputs() + [layout.exchanges, layout.summary]
                record_outputs(run, list(dict.fromkeys(files)))
