"""System construction, per-frame integration and shard arithmetic for ``equilibrate_h_bonds``.

The building blocks ``sampling/equilibrate_h_bonds.py`` drives: the unconstrained system with its
heavy atoms frozen, the per-frame integrate-and-measure loop, the per-element-pair bond statistics,
and the frame-range arithmetic that lets slurm array tasks split a trajectory.
"""

import logging
from pathlib import Path

import numpy as np
import openmm
import openmm.unit as unit
from openmm import app
from tqdm import tqdm

from md_simulations.config import FrozenAtomsConfig, SimulationConfig
from md_simulations.core.freezing import freeze_atoms
from md_simulations.core.integrators import create_integrator
from md_simulations.engines import build_engine
from md_simulations.engines.base import BuiltSystem, OpenMMEngine


def build_frozen_system(
    config: SimulationConfig,
    data_root: Path,
    mobile: np.ndarray,
    logger: logging.Logger,
) -> BuiltSystem:
    """Build the unconstrained system with every atom outside *mobile* frozen.

    :param config: An unconstrained configuration (``constraints: none``).
    :param data_root: Root the configuration's paths resolve against.
    :param mobile: Indices of the atoms left free.
    :param logger: Logger handed to the engine.
    :return: The build, its frozen atoms at zero mass. Its ``positions`` are the config's input
        structure, not the trajectory's -- useful as a reference frame, not as a starting point.
    :raises NotImplementedError: If the config names a non-OpenMM engine."""
    engine = build_engine(config, data_root, logger)
    if not isinstance(engine, OpenMMEngine):
        raise NotImplementedError(f"equilibration needs an OpenMM engine, got {config.engine!r}")
    built = engine.build_system()

    free = set(int(i) for i in mobile)
    frozen = [i for i in range(built.system.getNumParticles()) if i not in free]
    if not frozen:
        raise ValueError("every atom is a constrained-bond end; there is nothing to condition on")

    # freeze_atoms also drops the centre-of-mass motion remover, and refuses up front any
    # constraint touching a frozen atom -- which `constraints: none` has already ruled out, but
    # rigid water would not.
    freeze_atoms(built.system, built.topology, FrozenAtomsConfig(indices=frozen), logger)

    return built


def equilibrate_frames(
    positions: np.ndarray,
    system: openmm.System,
    topology: app.Topology,
    mobile: np.ndarray,
    temperature: float,
    timestep: float,
    equilibration_time: float,
    friction: float | None = None,
    platform: str | None = None,
    seed: int = 42,
    frame_seeds: np.ndarray | None = None,
    return_energies: bool = False,
    simulation: app.Simulation | None = None,
    logger: logging.Logger | None = None,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Equilibrate the mobile atoms of each frame independently, at fixed frozen atoms.

    One :class:`openmm.app.Simulation` is built and reused across frames -- the context is the
    expensive object, and nothing about the system changes between frames. Both the integrator and
    the per-frame velocity draw are seeded, so a given ``seed`` reproduces the output exactly; the
    velocity seed is offset per frame so that two frames do not share a draw.

    :param positions: Input coordinates, ``(F, N, 3)`` in nanometre.
    :param system: The OpenMM system to integrate in; must carry no constraints, and must already
        have its frozen atoms at zero mass.
    :param topology: The matching topology.
    :param mobile: Indices of the atoms left free, i.e. the ones that may change.
    :param temperature: Temperature in Kelvin, for both the bath and the initial velocities.
    :param timestep: Integration timestep in picoseconds.
    :param equilibration_time: Time to integrate each frame for, in picoseconds.
    :param friction: Langevin friction coefficient in ps^-1; needed only when *simulation* is
        ``None`` and one has to be built here.
    :param platform: OpenMM platform name, or ``None`` for the default.
    :param seed: Seed for the integrator and, unless *frame_seeds* is given, the velocity draws.
    :param frame_seeds: One velocity seed per frame, overriding the default ``seed + 1 + i``. A
        sharded run passes the *absolute* frame index here, so that two shards -- which both start
        counting at zero -- cannot draw the same velocities for different frames.
    :param return_energies: Also return the potential energy of every frame before and after,
        which costs one extra energy evaluation per frame and nothing else.
    :param simulation: A simulation to reuse across calls; built here when ``None``.
    :param logger: Logger for progress messages.
    :return: The equilibrated coordinates, ``(F, N, 3)`` in nanometre -- and, with
        *return_energies*, the ``(F, 2)`` potential energies in kJ/mol, input then output. Frozen
        atoms are copied from the input rather than read back, so they are bit-identical to it."""
    if system.getNumConstraints() != 0:
        raise ValueError(
            f"the system carries {system.getNumConstraints()} constraints; equilibrating under "
            "them leaves the constrained bond lengths exactly where they were. Build the "
            "potential with `constraints: none`."
        )

    n_steps = int(round(equilibration_time / timestep))
    if n_steps < 1:
        raise ValueError(
            f"equilibration time {equilibration_time} ps is shorter than one {timestep} ps step"
        )

    if simulation is None:
        if friction is None:
            raise ValueError("give either a `simulation` to reuse or a `friction` to build one")
        simulation = build_simulation(
            system, topology, temperature, friction, timestep, platform, seed
        )
    if logger is not None:
        logger.info(
            f"Equilibrating {len(positions)} frames for {equilibration_time} ps each "
            f"({n_steps} steps of {timestep * 1000:.2f} fs) at {temperature} K on "
            f"{simulation.context.getPlatform().getName()}."
        )

    # The frozen atoms never move, so the output starts as a copy of the input and only the mobile
    # rows are overwritten. Reading them back would be equivalent but for float32 round-tripping.
    if frame_seeds is None:
        frame_seeds = seed + 1 + np.arange(len(positions))
    elif len(frame_seeds) != len(positions):
        raise ValueError(f"got {len(frame_seeds)} frame seeds for {len(positions)} frames")

    out = positions.copy()
    energies = np.empty((len(positions), 2))
    for i, x in enumerate(tqdm(positions, desc="Equilibrating", unit="frame")):
        simulation.context.setPositions(x * unit.nanometer)
        # One extra energy evaluation per frame, against the thousands of steps that follow, for
        # the one number that says what the equilibration bought: how far up the potential the
        # input's hydrogens sat.
        energies[i, 0] = (
            simulation.context.getState(getEnergy=True)
            .getPotentialEnergy()
            .value_in_unit(unit.kilojoule_per_mole)
        )
        simulation.context.setVelocitiesToTemperature(
            temperature * unit.kelvin, int(frame_seeds[i])
        )
        simulation.integrator.step(n_steps)
        state = simulation.context.getState(getPositions=True, getEnergy=True)
        out[i, mobile] = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)[mobile]
        energies[i, 1] = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)

    return (out, energies) if return_energies else out


def build_simulation(
    system: openmm.System,
    topology: app.Topology,
    temperature: float,
    friction: float,
    timestep: float,
    platform: str | None = None,
    seed: int = 42,
) -> app.Simulation:
    """Build the reusable simulation the frames are equilibrated in.

    :param system: The OpenMM system, frozen atoms already at zero mass.
    :param topology: The matching topology.
    :param temperature: Temperature in Kelvin.
    :param friction: Langevin friction coefficient in ps^-1.
    :param timestep: Integration timestep in picoseconds.
    :param platform: OpenMM platform name, or ``None`` for the default.
    :param seed: Seed for the integrator.
    :return: The simulation."""
    integrator = create_integrator(temperature, friction, timestep, kind="langevin_middle")
    integrator.setRandomNumberSeed(seed)
    if platform is not None:
        return app.Simulation(
            topology, system, integrator, openmm.Platform.getPlatformByName(platform)
        )
    return app.Simulation(topology, system, integrator)


def bond_groups(
    topology: app.Topology, movers: np.ndarray, anchors: np.ndarray
) -> dict[str, np.ndarray]:
    """Group the constrained bonds by element pair, e.g. ``N-H``, ``C-H``, ``O-H``.

    The mean over all 61 of chignolin's X-H bonds hides the part that matters: a C-H stretch sees
    almost nothing but its own bond, while an O-H or N-H also sees the hydrogen bond it donates,
    and those are the bonds whose width the independent-harmonic draw gets wrong. Reporting them
    apart makes that visible while the job runs.

    :param topology: The built topology, whose atom order the indices refer to.
    :param movers: Index of the free end, per bond.
    :param anchors: Index of the atom it is measured from, per bond.
    :return: Bond indices per ``<anchor element>-<mover element>`` label, label-sorted."""
    atoms = list(topology.atoms())
    groups: dict[str, list[int]] = {}
    for i, (mover, anchor) in enumerate(zip(movers, anchors)):
        label = f"{atoms[anchor].element.symbol}-{atoms[mover].element.symbol}"
        groups.setdefault(label, []).append(i)
    return {label: np.array(idx) for label, idx in sorted(groups.items())}


def diagnostics(
    moments: np.ndarray,
    n: int,
    energies: np.ndarray,
    sigma: np.ndarray | None = None,
    groups: dict[str, np.ndarray] | None = None,
) -> dict[str, float]:
    """Turn the accumulated moments into the metrics a run logs.

    :param moments: Running sums of ``d - r0`` and its square, input then output, per bond.
    :param n: Number of frames they were accumulated over.
    :param energies: Running sums of the potential energy, input then output, in kJ/mol.
    :param sigma: Analytic width ``sqrt(kT / k)`` per bond, for the ratios.
    :param groups: Bond indices per element-pair label, for the per-type breakdown.
    :return: The metrics, widths in pm and energies in kJ/mol."""
    mean = moments / n
    width_in = np.sqrt(np.maximum(mean[1] - mean[0] ** 2, 0.0))
    width_out = np.sqrt(np.maximum(mean[3] - mean[2] ** 2, 0.0))
    e_in, e_out = energies / n

    values = {
        "width/in_pm": float(width_in.mean() * 1000),
        "width/out_pm": float(width_out.mean() * 1000),
        "width/gain": float((width_out.mean() / width_in.mean()) if width_in.mean() else 0.0),
        "shift/out_pm": float(mean[2].mean() * 1000),
        "energy/in_kJ_mol": float(e_in),
        "energy/out_kJ_mol": float(e_out),
        "energy/drop_kJ_mol": float(e_in - e_out),
    }
    if sigma is not None:
        ratio = width_out / sigma
        values |= {
            "width/analytic_pm": float(sigma.mean() * 1000),
            "width/out_over_analytic": float(ratio.mean()),
            "width/out_over_analytic_min": float(ratio.min()),
            "width/out_over_analytic_max": float(ratio.max()),
        }
    for label, idx in (groups or {}).items():
        values[f"width/{label}_out_pm"] = float(width_out[idx].mean() * 1000)
        if sigma is not None:
            values[f"width/{label}_out_over_analytic"] = float((width_out[idx] / sigma[idx]).mean())
    return values


def shard_bounds(
    n_frames: int, shard: int, n_shards: int, start: int = 0, stop: int | None = None
) -> tuple[int, int]:
    """Split a frame selection into contiguous blocks and return this shard's bounds.

    Contiguous, not strided: the shards of this tool are concatenated back into one trajectory,
    and only contiguous blocks concatenate in shard order into the *input's* frame order. That
    order is what every per-frame array derived from the same trajectory -- energies, scores,
    held-out frame indices -- is indexed by, so a strided split would silently permute the dataset
    against all of them. (The lab repo's ``slurm/resample-h-bonds.sh`` has a sibling for
    *relaxation* that sharded by stride, which was safe only because its output was never
    re-indexed against the input.)

    The blocks differ by at most one frame, and the last one absorbs the remainder.

    :param n_frames: Number of frames in the trajectory.
    :param shard: Zero-based index of this shard.
    :param n_shards: Total number of shards.
    :param start: First frame of the overall selection.
    :param stop: Stop before this frame, or ``None`` for the end of the trajectory.
    :return: This shard's ``(start, stop)`` as absolute frame indices.
    :raises ValueError: If the shard index is out of range or the selection is empty."""
    if not 0 <= shard < n_shards:
        raise ValueError(f"shard {shard} is out of range for {n_shards} shards")
    end = n_frames if stop is None else min(stop, n_frames)
    if end <= start:
        raise ValueError(f"empty selection: frames [{start}, {end}) of {n_frames}")

    edges = np.linspace(start, end, n_shards + 1).round().astype(int)
    return int(edges[shard]), int(edges[shard + 1])


def count_trajectory_frames(trajectory: str, topology: str) -> int:
    """Count a trajectory's frames without holding it in memory.

    :param trajectory: Trajectory path.
    :param topology: Topology path, needed by the formats that carry no atom count.
    :return: The number of frames."""
    import mdtraj as md

    try:
        with md.open(trajectory) as f:
            return len(f)
    except (TypeError, NotImplementedError):  # formats whose reader has no length
        return sum(len(chunk) for chunk in md.iterload(trajectory, chunk=10_000, top=topology))
