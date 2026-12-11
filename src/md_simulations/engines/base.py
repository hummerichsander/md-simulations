import logging
from abc import ABC, abstractmethod
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import openmm
import openmm.app as app
import openmm.unit as unit

from md_simulations.core.freezing import freeze_atoms
from md_simulations.core.integrators import create_integrator
from md_simulations.core.remd import (
    CHECKPOINT_DIR,
    EXCHANGES_FILE,
    ReplicaExchange,
    read_checkpoint,
    resolve_ladder,
    temperature_names,
)
from md_simulations.core.reporters import TrackerReporter, add_standard_reporters
from md_simulations.core.runner import (
    run_simulation_loop,
    save_structure,
)
from md_simulations.core.summary import write_simulation_summary
from md_simulations.tracking import CsvTracker, TrackedRun, Tracker, record_outputs

# The files every OpenMM engine writes, referenced from its tracked run.
OUTPUT_FILES = (
    "trajectory.dcd",
    "energies.csv",
    "forces.npy",
    "initial_structure.pdb",
    "final_structure.pdb",
    "simulation_summary.txt",
)


def run_config(config: Any, output_dir: Path) -> dict[str, Any]:
    """Build the config a run records: the simulation config plus where its files are."""
    return config.model_dump(mode="json") | {"output_dir": str(output_dir.resolve())}


@dataclass
class BuiltSystem:
    """The pieces an OpenMM engine produces before simulation starts.

    :param box_vectors: Periodic box vectors to set on the context, if any (needed for GRO systems)."""

    topology: app.Topology
    system: openmm.System
    positions: object
    box_vectors: object | None = None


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

    def run(self) -> Path:
        """Run the simulation as one tracked run, or as a group of runs for replica exchange."""
        output_dir = self.config.output_dir(self.data_root)
        output_dir.mkdir(parents=True, exist_ok=True)
        if self.config.replica_exchange is not None:
            self.run_replica_exchange(output_dir)
            return output_dir
        if self.resume:
            raise ValueError("resume is only supported for replica-exchange runs")
        with self.tracker.start(
            root=output_dir,
            group=self.config.tracking_group,
            name=self.config.tracking_name,
            tags=[self.config.engine],
            config=run_config(self.config, output_dir),
        ) as run:
            self.simulate(output_dir, run)
            record_outputs(run, [output_dir / name for name in OUTPUT_FILES])
        return output_dir

    def simulate(self, output_dir: Path, run: TrackedRun) -> None:
        """Build, minimise, equilibrate and run the simulation, logging to *run*."""
        cfg = self.config
        built = self.build_system()
        if cfg.frozen_atoms is not None:
            freeze_atoms(built.system, built.topology, cfg.frozen_atoms, self.logger)

        integrator = create_integrator(
            cfg.temperature, cfg.friction, cfg.timestep, kind=cfg.integrator
        )

        self.logger.info("Creating simulation...")
        simulation = app.Simulation(built.topology, built.system, integrator)
        simulation.context.setPositions(built.positions)
        if built.box_vectors is not None:
            simulation.context.setPeriodicBoxVectors(*built.box_vectors)

        # Save the starting frame and parameter summary up front, before the run.
        save_structure(
            simulation, output_dir / "initial_structure.pdb", self.logger, "initial structure"
        )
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

        save_structure(
            simulation, output_dir / "final_structure.pdb", self.logger, "final structure"
        )

        self.logger.info("Simulation completed successfully!")
        self.logger.info(f"Output files: {output_dir}")

    def run_replica_exchange(self, output_dir: Path) -> None:
        """Run T-REMD with one tracked run per temperature, resuming from a checkpoint if asked.

        On resume the checkpointed attempt's runs continue as new attempts, so one simulation's logs
        stay in one run per temperature."""
        cfg = self.config
        state = read_checkpoint(output_dir)
        if state is not None and not self.resume:
            raise FileExistsError(
                f"{output_dir / CHECKPOINT_DIR} holds a checkpoint: pass --resume to continue "
                "it, or remove it to start over."
            )
        if state is None and self.resume:
            raise FileNotFoundError(
                f"no checkpoint to resume from in {output_dir / CHECKPOINT_DIR}"
            )

        temperatures = resolve_ladder(cfg)
        names = temperature_names(temperatures)
        group = f"{cfg.tracking_group}/{cfg.tracking_name}"
        configs = [run_config(cfg, output_dir) | {"replica_index": i} for i in range(len(names))]
        with ExitStack() as stack:
            if state is None:
                runs = self.tracker.start_group(
                    root=output_dir, group=group, names=names, tags=[cfg.engine], configs=configs
                )
            else:
                runs = self.tracker.resume_group(
                    root=output_dir,
                    group=group,
                    names=names,
                    ids=state["run_ids"],
                    tags=[cfg.engine],
                    configs=configs,
                    step=state["step"],
                )
            runs = [stack.enter_context(run) for run in runs]

            built = self.build_system()
            if cfg.frozen_atoms is not None:
                freeze_atoms(built.system, built.topology, cfg.frozen_atoms, self.logger)
            ReplicaExchange(
                topology=built.topology,
                system=built.system,
                positions=built.positions,
                box_vectors=built.box_vectors,
                config=cfg,
                output_dir=output_dir,
                runs=runs,
                logger=self.logger,
                initialize_velocities=self.initialize_velocities,
            ).run(state)

            shared = [EXCHANGES_FILE, "simulation_summary.txt"]
            for k, run in enumerate(runs):
                folder = output_dir if k == 0 else output_dir / names[k]
                files = [folder / name for name in ("energies.csv", "trajectory.dcd", "forces.npy")]
                if k == 0:
                    files += [output_dir / name for name in OUTPUT_FILES]
                record_outputs(run, files + [output_dir / name for name in shared])
