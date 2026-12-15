"""Give an existing trajectory's constrained bond lengths their thermal width, analytically.

Under ``constraints: hbonds`` every X-H bond sits at exactly its equilibrium length, which breaks
reweighting a generative model against the all-atom potential (the model generates them, the
constrained Hamiltonian scores them not at all; 8.1 nats of log-weight variance for trp-cage).
Each bond length is drawn independently from ``N(r0, sqrt(kT / k))``, exact to ~0.2%, by sliding
the hydrogen along its bond axis, so angles and torsions are preserved.
``sampling/equilibrate_h_bonds.py`` samples the conditional by dynamics instead.

``r0`` and ``k`` come from the ``constraints: none`` build; the bonds to resample come from the
*constrained* twin of the same config, so the set is what the reference simulation froze."""

import argparse
import logging
from pathlib import Path

import numpy as np

from md_simulations.config import load_config, resolve_data_root
from md_simulations.core.logging import setup_logger

# Re-exported for one release: the function now lives in md_simulations.engines.constraints.
from md_simulations.engines.constraints import constrained_bond_parameters


def resample_bond_lengths(
    positions: np.ndarray,
    movers: np.ndarray,
    anchors: np.ndarray,
    r0: np.ndarray,
    sigma: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Redraw each named bond length from its Boltzmann distribution, keeping its direction.

    :param positions: Input coordinates, ``(F, N, 3)`` in nanometre.
    :param movers: Index of the atom to move, per bond.
    :param anchors: Index of the atom it is measured from, per bond.
    :param r0: Equilibrium length per bond, in nanometre.
    :param sigma: Gaussian width per bond, in nanometre.
    :return: The resampled coordinates, ``(F, N, 3)`` in nanometre."""
    out = positions.copy()

    axis = positions[:, movers] - positions[:, anchors]
    axis /= np.linalg.norm(axis, axis=-1, keepdims=True)
    lengths = r0 + rng.normal(0.0, sigma, size=(len(positions), len(movers)))
    out[:, movers] = positions[:, anchors] + lengths[..., None] * axis

    return out


def resample_trajectory(
    trajectory: str,
    topology: str,
    out: Path,
    movers: np.ndarray,
    anchors: np.ndarray,
    r0: np.ndarray,
    sigma: np.ndarray,
    rng: np.random.Generator,
    start: int = 0,
    stop: int | None = None,
    stride: int = 1,
    chunk: int = 100_000,
) -> tuple[int, np.ndarray, np.ndarray]:
    """Resample a trajectory file chunk by chunk, so memory stays flat in the trajectory length.

    :param stop: Stop before this input frame, or ``None`` for the end.
    :param stride: Take every ``stride``-th input frame.
    :return: The number of frames written, and the per-bond length std before and after, in nm."""
    import mdtraj as md
    from mdtraj.formats import TRRTrajectoryFile, XTCTrajectoryFile
    from mdtraj.utils import in_units_of

    top = md.load_topology(topology)
    if (highest := max(movers.max(), anchors.max())) >= top.n_atoms:
        raise ValueError(
            f"the config indexes atom {highest} but the trajectory has only {top.n_atoms}; the "
            "config and the trajectory are not the same system"
        )

    remaining = None if stop is None else len(range(start, stop, stride))
    n = 0
    # moments of d - r0 rather than d, so the frozen input's ~1e-6 nm width survives float64
    moments = np.zeros((4, len(movers)))
    with md.open(str(out), "w") as f:
        for traj in md.iterload(trajectory, chunk=chunk, top=top, skip=start, stride=stride):
            if remaining is not None:
                traj = traj[:remaining]
                remaining -= len(traj)

            positions = traj.xyz.astype(np.float64)
            resampled = resample_bond_lengths(positions, movers, anchors, r0, sigma, rng)

            before = np.linalg.norm(positions[:, movers] - positions[:, anchors], axis=-1) - r0
            after = np.linalg.norm(resampled[:, movers] - resampled[:, anchors], axis=-1) - r0
            moments += [before.sum(0), (before**2).sum(0), after.sum(0), (after**2).sum(0)]
            n += len(traj)

            xyz = in_units_of(resampled.astype(np.float32), "nanometers", f.distance_unit)
            if isinstance(f, XTCTrajectoryFile | TRRTrajectoryFile):
                f.write(xyz, time=traj.time)
            else:
                f.write(xyz)

            if remaining == 0:
                break

    if n == 0:
        raise ValueError(f"no frames selected from {trajectory}")
    mean = moments / n
    return n, np.sqrt(mean[1] - mean[0] ** 2), np.sqrt(mean[3] - mean[2] ** 2)


def main() -> None:
    """Entry point for the ``md-sim-resample-hbonds`` command."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("config", help="Unconstrained config defining the potential to draw from.")
    parser.add_argument("--trajectory", required=True, help="Input trajectory to resample.")
    parser.add_argument("--topology", required=True, help="Topology of the input trajectory.")
    parser.add_argument("-o", "--out", required=True, type=Path, help="Output trajectory path.")
    parser.add_argument(
        "--constrained-as",
        default="hbonds",
        choices=("hbonds", "allbonds"),
        help="The constraint scheme the input trajectory was produced with.",
    )
    parser.add_argument("--stride", type=int, default=1, help="Take every stride-th input frame.")
    parser.add_argument("--start", type=int, default=0, help="First input frame to take.")
    parser.add_argument("--stop", type=int, default=None, help="Stop before this input frame.")
    parser.add_argument("--seed", type=int, default=42, help="Seed for the bond-length draws.")
    parser.add_argument("--chunk", type=int, default=100_000, help="Frames held in memory at once.")
    parser.add_argument(
        "--data-root", default=None, help="Root for the config's paths (overrides MD_DATA_ROOT)."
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

    config = load_config(args.config)
    data_root = resolve_data_root(config, args.data_root)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    logger = setup_logger("md_simulations", args.out.parent, getattr(logging, config.log_level))
    logger.info(f"Config:     {args.config} (constraints={getattr(config, 'constraints', 'n/a')})")
    logger.info(f"Trajectory: {args.trajectory}")
    logger.info(f"Output:     {args.out}")

    movers, anchors, r0, sigma = constrained_bond_parameters(
        config, data_root, args.constrained_as, logger
    )
    logger.info(
        f"Resampling {len(movers)} bonds constrained as {args.constrained_as!r} at "
        f"{config.temperature} K: width {sigma.min() * 1000:.2f}-{sigma.max() * 1000:.2f} pm."
    )

    n, before, achieved = resample_trajectory(
        args.trajectory,
        args.topology,
        args.out,
        movers,
        anchors,
        r0,
        sigma,
        np.random.default_rng(args.seed),
        start=args.start,
        stop=args.stop,
        stride=args.stride,
        chunk=args.chunk,
    )

    # Exact by construction, so a ratio away from 1 means a bug -- the wrong atom moved, or the
    # wrong width -- rather than a run that needs to be longer.
    logger.info(
        f"Bond width {before.mean() * 1000:.3f} -> {achieved.mean() * 1000:.3f} pm "
        f"(target {sigma.mean() * 1000:.3f}, ratio {(achieved / sigma).mean():.3f})."
    )
    logger.info(f"Wrote {n} resampled frames to {args.out}.")


if __name__ == "__main__":
    main()
