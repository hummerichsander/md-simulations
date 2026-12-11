"""Per-frame equilibration of constrained bonds, in the unconstrained potential at fixed heavy atoms.

A trajectory run with ``constraints: hbonds`` has every X-H bond frozen at its equilibrium length,
so those coordinates carry no thermal variance, while the all-atom potential a generative model is
reweighted against does score them. ``sampling/resample_h_bonds.py`` repairs this with an
independent-harmonic draw per bond; the measured residual coupling means that draw is ~3 % too
narrow (chignolin pilot). This module samples the conditional ``p(x_H | x_heavy) ~ exp(-U/kT)``
directly: every atom except the constrained bonds' free ends gets zero mass, and the free ends are
integrated in the *unconstrained* potential until converged. The heavy atoms come back
bit-identical, so the output frame is the input frame with its hydrogens repaired.

The free atoms are the free end of every bond the constrained twin config froze, so the set is
exactly the broken one under ``allbonds`` as much as ``hbonds``. Three things decide whether the
output is usable, and must be checked rather than assumed:

- **Long enough.** A harmonic mode started at its minimum has width ``sigma * |sin(omega t)|``,
  so a short burst averages ``sigma / sqrt(2)``. With the heavy atoms frozen, thermalisation runs
  only off the Langevin bath (~1 ps at ``friction = 1.0``). Scan ``--time`` until the per-bond
  width plateaus; do not compare to ``sqrt(kT / k)``, which is the thing being corrected.
- **Friction.** The stationary distribution does not depend on it, so raising ``--friction`` buys
  convergence per step unbiased; too high overdamps hydroxyl and methyl rotations, so scan it too.
- **Timestep.** 2 fs cannot resolve the unconstrained stretch; use ~0.5 fs.

The energy is never minimised, which would collapse the hydrogens back to a delta distribution.
Freezing the heavy atoms replaces a fully flexible variant whose output drifted from the input
frame (trp-cage heavy-atom RMSD 120 pm after 2 ps), breaking frame-level correspondence."""

import argparse
import logging
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
from openmm import app

from md_simulations.config import (
    SimulationConfig,
    load_config,
    resolve_data_root,
)
from md_simulations.core.logging import setup_logger
from md_simulations.sampling.h_bond_system import (
    bond_groups,
    build_frozen_system,
    build_simulation,
    count_trajectory_frames,
    diagnostics,
    equilibrate_frames,
    shard_bounds,
)
from md_simulations.sampling.resample_h_bonds import constrained_bond_parameters
from md_simulations.tracking import TrackedRun, Tracker, load_tracker, record_outputs
from md_simulations.workspace import WorkspaceError, WorkspaceNotFound, load_workspace


def equilibrate_trajectory(
    trajectory: str,
    topology: str,
    out: Path,
    simulation: app.Simulation,
    movers: np.ndarray,
    anchors: np.ndarray,
    r0: np.ndarray,
    temperature: float,
    timestep: float,
    equilibration_time: float,
    seed: int = 42,
    start: int = 0,
    stop: int | None = None,
    stride: int = 1,
    chunk: int = 2_000,
    sigma: np.ndarray | None = None,
    groups: dict[str, np.ndarray] | None = None,
    progress: Callable[[int, dict[str, float]], None] | None = None,
    logger: logging.Logger | None = None,
) -> tuple[int, np.ndarray, np.ndarray, dict[str, float]]:
    """Equilibrate a trajectory file chunk by chunk, so memory stays flat in its length.

    :param movers: Index of the free end, per constrained bond; these are the mobile atoms.
    :param anchors: Index of the atom it is measured from, per constrained bond.
    :param r0: Equilibrium length per bond, in nanometre; the widths are accumulated around it.
    :param seed: Base for the velocity draws; each frame uses ``seed + 1 + <absolute frame
        index>``, so neither the chunking nor a split into shards changes a frame's draw.
    :param stop: Stop before this input frame, or ``None`` for the end.
    :param sigma: Analytic width ``sqrt(kT / k)`` per bond, for the logged ratios.
    :param progress: Called after each chunk with the frames done so far and the running
        diagnostics, for a tracker to log.
    :return: The number of frames written, the per-bond length std before and after in nm, and
        the final diagnostics."""
    import mdtraj as md
    from mdtraj.formats import TRRTrajectoryFile, XTCTrajectoryFile
    from mdtraj.utils import in_units_of

    top = md.load_topology(topology)
    if (highest := max(movers.max(), anchors.max())) >= top.n_atoms:
        raise ValueError(
            f"the config indexes atom {highest} but the trajectory has only {top.n_atoms}; the "
            "config and the trajectory are not the same system"
        )

    out.parent.mkdir(parents=True, exist_ok=True)
    chunk_started = time.monotonic()
    energies = np.zeros(2)
    remaining = None if stop is None else len(range(start, stop, stride))
    n = 0
    # moments of d - r0 rather than d, so the frozen input's ~1e-6 nm width survives float64
    moments = np.zeros((4, len(movers)))
    with md.open(str(out), "w") as f:
        for traj in md.iterload(trajectory, chunk=chunk, top=top, skip=start, stride=stride):
            if remaining is not None:
                traj = traj[:remaining]
                remaining -= len(traj)
            if not len(traj):
                break

            positions = traj.xyz.astype(np.float64)
            equilibrated, frame_energies = equilibrate_frames(
                positions,
                simulation.system,
                simulation.topology,
                movers,
                temperature=temperature,
                timestep=timestep,
                equilibration_time=equilibration_time,
                frame_seeds=seed + 1 + start + (n + np.arange(len(positions))) * stride,
                return_energies=True,
                simulation=simulation,
                logger=None,
            )

            before = np.linalg.norm(positions[:, movers] - positions[:, anchors], axis=-1) - r0
            after = np.linalg.norm(equilibrated[:, movers] - equilibrated[:, anchors], axis=-1) - r0
            moments += [before.sum(0), (before**2).sum(0), after.sum(0), (after**2).sum(0)]
            energies += frame_energies.sum(0)
            n += len(traj)

            now = time.monotonic()
            values = diagnostics(moments, n, energies, sigma, groups) | {
                "speed/frames_per_s": len(traj) / max(now - chunk_started, 1e-9)
            }
            chunk_started = now
            if logger is not None:
                logger.info(
                    f"Equilibrated {n} frames: X-H width {values['width/in_pm']:.3f} -> "
                    f"{values['width/out_pm']:.3f} pm, potential "
                    f"{values['energy/drop_kJ_mol']:+.2f} kJ/mol."
                )
            if progress is not None:
                progress(n, values)

            xyz = in_units_of(equilibrated.astype(np.float32), "nanometers", f.distance_unit)
            if isinstance(f, XTCTrajectoryFile | TRRTrajectoryFile):
                f.write(xyz, time=traj.time)
            else:
                f.write(xyz)

            if remaining == 0:
                break

    if n == 0:
        raise ValueError(f"no frames selected from {trajectory}")
    mean = moments / n
    return (
        n,
        np.sqrt(np.maximum(mean[1] - mean[0] ** 2, 0.0)),
        np.sqrt(np.maximum(mean[3] - mean[2] ** 2, 0.0)),
        diagnostics(moments, n, energies, sigma, groups),
    )


def select_tracker(name: str | None) -> Tracker:
    """Load the tracker: ``name``, else the workspace's ``tracker``, else ``csv``.

    :raises WorkspaceError: If a workspace is found but invalid.
    :raises ValueError: If no tracker has that name."""
    if name is None:
        try:
            name = load_workspace().tracker
        except WorkspaceNotFound:
            name = "csv"
    return load_tracker(name)


def start_equilibration_run(
    tracker: Tracker,
    args: argparse.Namespace,
    config: SimulationConfig,
    friction: float,
    sigma: np.ndarray,
) -> TrackedRun:
    """Open the run this job logs to, one per shard, rooted beside the output.

    :param sigma: The analytic per-bond widths, recorded as the reference the ratios are against."""
    return tracker.start(
        root=args.out.parent,
        group=args.tracking_group or config.tracking_group,
        name=args.tracking_name or args.out.stem,
        tags=[config.engine, "equilibrate-h-bonds"],
        config={
            "tool": "equilibrate_h_bonds",
            "potential_config": str(Path(args.config).resolve()),
            "trajectory": str(Path(args.trajectory).resolve()),
            "topology": str(Path(args.topology).resolve()),
            "out": str(args.out.resolve()),
            "constrained_as": args.constrained_as,
            "equilibration_time_ps": args.time,
            "timestep_ps": args.timestep,
            "friction_per_ps": friction,
            "temperature": config.temperature,
            "platform": args.platform,
            "seed": args.seed,
            "shard": args.shard,
            "n_shards": args.n_shards,
            "frames": {"start": args.start, "stop": args.stop, "stride": args.stride},
            "n_bonds": int(len(sigma)),
            "analytic_width_pm": float(sigma.mean() * 1000),
        },
    )


def main() -> None:
    """Entry point for the ``md-sim-equilibrate-hbonds`` command."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("config", help="Simulation config defining the unconstrained potential.")
    parser.add_argument("--trajectory", required=True, help="Input trajectory to equilibrate.")
    parser.add_argument("--topology", required=True, help="Topology of the input trajectory.")
    parser.add_argument("-o", "--out", required=True, type=Path, help="Output trajectory path.")
    parser.add_argument(
        "--constrained-as",
        default="hbonds",
        help="Constraint scheme the input trajectory was produced with; names the bonds to free.",
    )
    parser.add_argument(
        "--time", type=float, default=2.0, help="Equilibration time per frame (ps)."
    )
    parser.add_argument(
        "--timestep",
        type=float,
        default=0.0005,
        help="Integration timestep (ps); must resolve the unconstrained X-H stretch.",
    )
    parser.add_argument(
        "--friction",
        type=float,
        default=None,
        help="Langevin friction (1/ps); defaults to the config's. Higher converges faster and "
        "biases nothing, since the stationary distribution does not depend on it.",
    )
    parser.add_argument("--stride", type=int, default=1, help="Take every stride-th input frame.")
    parser.add_argument("--start", type=int, default=0, help="First input frame to take.")
    parser.add_argument("--stop", type=int, default=None, help="Stop before this input frame.")
    parser.add_argument("--chunk", type=int, default=2000, help="Frames held in memory at once.")
    parser.add_argument(
        "--shard",
        type=int,
        default=None,
        help="Zero-based index of this shard; narrows --start/--stop to a contiguous block so "
        "that the shards concatenate, in shard order, back into the input's frame order.",
    )
    parser.add_argument("--n-shards", type=int, default=1, help="Total number of shards.")
    parser.add_argument("--platform", default=None, help="OpenMM platform (CPU, CUDA, ...).")
    parser.add_argument("--seed", type=int, default=42, help="Seed for the velocity draws.")
    parser.add_argument(
        "--data-root", default=None, help="Root for the config's paths (overrides MD_DATA_ROOT)."
    )
    parser.add_argument(
        "--tracking-group",
        default=None,
        help="Tracking group for this job; defaults to the config's (i.e. the system).",
    )
    parser.add_argument(
        "--tracking-name",
        default=None,
        help="Tracking run name; defaults to the output file's stem, so a sharded array lands as "
        "one run per shard in the group.",
    )
    parser.add_argument(
        "--tracker",
        default=None,
        help="Tracker logging the job (overrides the workspace's tracker; default: csv).",
    )
    parser.add_argument(
        "--no-tracking", action="store_true", help="Do not log this job to a tracker."
    )
    args = parser.parse_args()

    # Checked here rather than left to mdtraj, whose complaint about an unsupported "" topology
    # format names neither the offending argument nor the empty string that produced it.
    for name, label in (
        ("config", "config"),
        ("trajectory", "--trajectory"),
        ("topology", "--topology"),
    ):
        path = getattr(args, name)
        if not path:
            parser.error(f"{label} is empty; check for an unset variable in the command line")
        if not Path(path).is_file():
            parser.error(f"{label} does not exist: {path}")

    tracker = None
    if not args.no_tracking:
        try:
            tracker = select_tracker(args.tracker)
        except (WorkspaceError, ValueError, TypeError) as err:
            parser.error(f"tracker: {err}")

    config = load_config(args.config)
    data_root = resolve_data_root(config, args.data_root)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    logger = setup_logger("md_simulations", args.out.parent, getattr(logging, config.log_level))
    logger.info(f"Config:     {args.config} (constraints={getattr(config, 'constraints', 'n/a')})")
    logger.info(f"Trajectory: {args.trajectory} (constrained as {args.constrained_as})")
    logger.info(f"Output:     {args.out}")

    if args.shard is not None:
        n_frames = count_trajectory_frames(args.trajectory, args.topology)
        args.start, args.stop = shard_bounds(
            n_frames, args.shard, args.n_shards, args.start, args.stop
        )
        logger.info(
            f"Shard {args.shard} of {args.n_shards}: frames [{args.start}, {args.stop}) "
            f"of {n_frames}."
        )

    movers, anchors, r0, sigma = constrained_bond_parameters(
        config, data_root, args.constrained_as, logger
    )
    logger.info(
        f"{len(movers)} constrained bonds; their free ends are the only mobile atoms, "
        f"analytic width {sigma.mean() * 1000:.3f} pm on average."
    )

    built = build_frozen_system(config, data_root, movers, logger)
    friction = config.friction if args.friction is None else args.friction
    simulation = build_simulation(
        built.system,
        built.topology,
        config.temperature,
        friction,
        args.timestep,
        args.platform,
        args.seed,
    )
    logger.info(
        f"Equilibrating for {args.time} ps per frame "
        f"({int(round(args.time / args.timestep))} steps of {args.timestep * 1000:.2f} fs) at "
        f"{config.temperature} K, friction {friction} /ps, on "
        f"{simulation.context.getPlatform().getName()}."
    )

    groups = bond_groups(built.topology, movers, anchors)
    logger.info(
        "Constrained bonds by type: "
        + ", ".join(f"{label} x{len(idx)}" for label, idx in groups.items())
    )

    run = (
        None if tracker is None else start_equilibration_run(tracker, args, config, friction, sigma)
    )
    if run is not None:
        logger.info(f"Tracking run: {run.name} ({run.id})")
    try:
        n, before, after, final = equilibrate_trajectory(
            args.trajectory,
            args.topology,
            args.out,
            simulation,
            movers,
            anchors,
            r0,
            temperature=config.temperature,
            timestep=args.timestep,
            equilibration_time=args.time,
            seed=args.seed,
            start=args.start,
            stop=args.stop,
            stride=args.stride,
            chunk=args.chunk,
            sigma=sigma,
            groups=groups,
            progress=None if run is None else (lambda step, values: run.log(values, step=step)),
            logger=logger,
        )
    except BaseException:
        if run is not None:
            run.finish(status="failed")
        raise

    logger.info(f"Wrote {n} equilibrated frames to {args.out}.")
    logger.info(
        "Per-bond length std, averaged over bonds: "
        f"{before.mean() * 1000:.3f} pm in -> {after.mean() * 1000:.3f} pm out "
        f"(independent-harmonic sqrt(kT/k): {sigma.mean() * 1000:.3f} pm). "
        "The output is the conditional, not the analytic draw; a residual difference from "
        "sqrt(kT/k) is the coupling this tool exists to capture, but check it against a longer "
        "--time before believing it."
    )
    for label, idx in groups.items():
        logger.info(
            f"  {label:>4} x{len(idx):<3} {after[idx].mean() * 1000:6.3f} pm out, "
            f"{(after[idx] / sigma[idx]).mean():.3f} of analytic"
        )

    if run is not None:
        # Logged as an event as well as a final metric row: the per-bond extremes say whether a
        # single bond failed to converge, which the mean over 61 of them hides.
        run.log(final | {"frames": n}, step=n)
        run.event("equilibration finished", frames=n, **final)
        record_outputs(run, [args.out])
        run.finish()


if __name__ == "__main__":
    main()
