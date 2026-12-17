import logging
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
import openmm.app as app
import openmm.unit as unit

from md_simulations.core.freezing import freeze_atoms
from md_simulations.core.remd.driver import run_tracked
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

    :param data_root: ``None`` only when no root was given and the engine only scores a caller's
        topology; resolving a relative input against it then raises.
    :param resume: Continue from the checkpoint of an earlier run (replica exchange only).
    :param tracker: Where runs are logged; a :class:`CsvTracker` if omitted."""

    def __init__(
        self,
        config,
        data_root: Path | None,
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

    def scoring_system(
        self, topology: app.Topology, positions: object | None = None
    ) -> tuple[BuiltSystem, np.ndarray | None]:
        """Parameterise a caller's topology as is, for scoring: the config's constraints, no added atoms or box.

        :param topology: Taken as it is; its atoms are the system's particles, in order.
        :param positions: Where the engine needs them to parameterise (CG maps), else ``None``.
        :return: The built system, and the all-atom to particle map when the engine has one, else ``None``.
        :raises NotImplementedError: If the engine cannot parameterise a caller's topology."""
        raise NotImplementedError(f"{self.config.engine} cannot parameterise a caller's topology")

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
        """Run T-REMD with one tracked run per temperature, see :func:`run_tracked`."""
        run_tracked(
            self.build(),
            self.config,
            output_dir,
            self.tracker,
            resume=self.resume,
            logger=self.logger,
            initialize_velocities=self.initialize_velocities,
        )
