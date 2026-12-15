#!/usr/bin/env python3
"""Build a CGSchNet force-matching dataset from an all-atom OpenMM run.

Projects the trajectory and forces onto the CG bead set and writes the ``.npy`` arrays (and
optionally an mlcg ``.h5``) that ``mlcg``'s training scripts consume. Everything here is in
Angstrom and ``<model unit>/Angstrom`` (kcal/mol, or the unit of the ``--cgschnet-config`` model),
as ``aggforce``/``mlcg`` expect; OpenMM is nm and kJ/mol/nm.
``guess_pairwise_constraints`` thresholds a distance variance, so feeding it nm over-detects
(602 instead of 136 constraints on trp-cage); the detected count is always logged as a check.

Usage: ``md-sim-cgschnet-dataset --run RUN --bead-pdb CG.pdb --out DIR [--cgschnet-config CFG]``."""

import argparse
import json
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Literal

import mdtraj as md
import numpy as np

from md_simulations.cgschnet.dataset_io import (
    NM_TO_ANGSTROM,
    cg_embeddings,
    force_scale,
    prior_forces_from_config,
    write_h5,
)
from md_simulations.config import load_config, resolve_data_root
from md_simulations.core.forces import count_frames, read_forces
from md_simulations.run_layout import RunLayout

logger = logging.getLogger("md_simulations.cgschnet.dataset")

ForceMap = Literal["slice_optimize", "slice_aggregate"]

CONSTRAINT_THRESHOLD = 5e-3


def bead_indices(aa_topology: md.Topology, cg_topology: md.Topology) -> np.ndarray:
    """Map each CG bead to its all-atom index, in the CG topology's own order.

    The topology fixes the order (mlcg's ``N, CA, CB, C, O`` vs AMBER's ``N, CA, C, O, CB``); a
    mismatch is silent, with permuted coordinates.

    :raises ValueError: If a bead has no matching all-atom atom."""

    indices = []
    for atom in cg_topology.atoms:
        hits = aa_topology.select(f"resSeq {atom.residue.resSeq} and name {atom.name}")
        if len(hits) != 1:
            raise ValueError(
                f"bead {atom.residue.name}{atom.residue.resSeq}-{atom.name} matched "
                f"{len(hits)} all-atom atoms, expected exactly 1."
            )
        indices.append(int(hits[0]))

    return np.asarray(indices, dtype=np.int64)


def iter_force_frames(path: Path, n_atoms: int, chunk: int) -> Iterator[np.ndarray]:
    """Stream ``forces.npy`` in chunks of frames, memory-mapped, as float64 copies.

    :return: Iterator over arrays of shape (frames, n_atoms, 3) in kJ/mol/nm.
    :raises ValueError: If the file does not hold *n_atoms* sites per frame."""

    forces = read_forces(path)
    if forces.shape[1:] != (n_atoms, 3):
        raise ValueError(f"{path} holds {forces.shape[1:]} per frame, expected ({n_atoms}, 3)")
    for start in range(0, len(forces), chunk):
        yield np.asarray(forces[start : start + chunk], dtype=np.float64)


def frame_selection(
    n_frames: int,
    stride: int = 1,
    start: int = 0,
    stop: int | None = None,
    frame_indices: Path | None = None,
) -> np.ndarray:
    """Resolve which frames to keep, as absolute indices into the source trajectory.

    Selection is applied by masking inside each paired block, never by striding the readers:
    ``mdtraj.iterload(chunk=c, stride=s)`` spans ``c * s`` file frames per block, so striding one
    reader and not ``forces.npy`` misaligns coordinates and forces. Selecting by collective-variable
    value would reshape the sampling distribution; only ``--start`` (equilibration) is legitimate.

    :param stop: One past the last frame to consider; ``None`` means to the end.
    :param frame_indices: ``.npy`` file of explicit indices; excludes the other options.
    :return: Sorted array of unique frame indices.
    :raises ValueError: On an empty selection, or invalid or conflicting arguments."""

    if frame_indices is not None:
        if stride != 1 or start != 0 or stop is not None:
            raise ValueError("--frame-indices cannot be combined with --stride/--start/--stop.")
        selection = np.asarray(np.load(frame_indices)).ravel()
        if not np.issubdtype(selection.dtype, np.integer):
            raise ValueError(f"{frame_indices} must hold integers, got {selection.dtype}.")
        if len(np.unique(selection)) != len(selection):
            raise ValueError(f"{frame_indices} contains duplicate indices.")
        if len(selection) and (selection.min() < 0 or selection.max() >= n_frames):
            raise ValueError(
                f"{frame_indices} has indices outside [0, {n_frames}): "
                f"[{selection.min()}, {selection.max()}]."
            )
        selection = np.sort(selection)
    else:
        if stride < 1:
            raise ValueError(f"--stride must be at least 1, got {stride}.")
        if start < 0:
            raise ValueError(f"--start must be non-negative, got {start}.")
        selection = np.arange(start, min(stop or n_frames, n_frames), stride)

    if len(selection) == 0:
        raise ValueError("The frame selection is empty; nothing to project.")
    return selection.astype(np.int64)


def cg_trajectory(cg_coords_angstrom: np.ndarray, bead_pdb: Path) -> md.Trajectory:
    """Wrap CG coordinates (Angstrom) as an ``mdtraj.Trajectory`` in nm.

    Skipping the Angstrom-to-nm division inflates every distance tenfold, with nothing raising."""

    topology = md.load(str(bead_pdb)).topology
    return md.Trajectory(
        np.asarray(cg_coords_angstrom, dtype=np.float32) / NM_TO_ANGSTROM, topology
    )


def cg_native(aa_native_pdb: Path, indices: np.ndarray, bead_pdb: Path) -> md.Trajectory:
    """Project an all-atom reference structure onto the bead set, as a single-frame CG trajectory in nm.

    All-atom contact sets mean nothing on the bead topology, so they must be rebuilt here."""

    native = md.load(str(aa_native_pdb))[0]
    topology = md.load(str(bead_pdb)).topology
    return md.Trajectory(native.xyz[:, indices, :], topology)


def build_force_map(
    coords: np.ndarray,
    forces: np.ndarray,
    cg_matrix: np.ndarray,
    kind: ForceMap,
    expected_constraints: int | None = None,
) -> tuple[np.ndarray, int]:
    """Fit the all-atom -> CG force projection matrix.

    :param coords: All-atom coordinates (frames, n_atoms, 3) in Angstrom.
    :param forces: All-atom forces (frames, n_atoms, 3) in ``<model unit>/Angstrom``.
    :param kind: ``slice_optimize`` (lower variance) or ``slice_aggregate``.
    :return: The force map (n_beads, n_atoms) and the detected constraint count."""

    from aggforce import (
        LinearMap,
        constraint_aware_uni_map,
        guess_pairwise_constraints,
        project_forces,
        qp_linear_map,
    )

    constraints = guess_pairwise_constraints(coords, threshold=CONSTRAINT_THRESHOLD)
    logger.info(f"detected {len(constraints)} pairwise constraints")
    if expected_constraints is not None and len(constraints) != expected_constraints:
        logger.warning(
            f"detected {len(constraints)} constraints but the run applied "
            f"{expected_constraints} — check that coordinates are in Angstrom."
        )

    # Measured on trp-cage: slice_optimize carries ~32% less variance than slice_aggregate
    # (residual std 6.40 vs 7.75 kcal/mol/A, both unbiased).
    method, kwargs = (
        (qp_linear_map, {"l2_regularization": 1e3})
        if kind == "slice_optimize"
        else (constraint_aware_uni_map, {})
    )
    result = project_forces(
        coords=coords,
        forces=forces,
        coord_map=LinearMap(cg_matrix),
        constrained_inds=constraints,
        method=method,
        **kwargs,
    )

    return result["tmap"].force_map.standard_matrix, len(constraints)


def iter_paired_blocks(
    run_dir: Path,
    aa_pdb: Path,
    n_atoms: int,
    chunk: int,
    selection: np.ndarray,
    energy_unit: str = "kcal/mol",
):
    """Yield selected all-atom coordinate/force blocks, in Angstrom and ``<energy_unit>/Angstrom``.

    Both readers advance unstrided in lockstep; the selection masks each paired block."""

    scale = force_scale(energy_unit)
    layout = RunLayout(run_dir)
    dcd = layout.trajectory
    force_blocks = iter_force_frames(layout.forces, n_atoms, chunk)
    offset = 0
    for block in md.iterload(str(dcd), top=str(aa_pdb), chunk=chunk):
        try:
            f_block = next(force_blocks)
        except StopIteration:
            logger.warning(f"{run_dir}: force file ended before the trajectory; truncating.")
            return
        take = min(len(block), len(f_block))
        local = selection[(selection >= offset) & (selection < offset + take)] - offset
        offset += take
        if len(local) == 0:
            continue
        yield (
            (block.xyz[local] * NM_TO_ANGSTROM).astype(np.float64),
            (f_block[local] * scale).astype(np.float64),
        )


def read_all_atom(
    run_dir: Path,
    aa_pdb: Path,
    n_atoms: int,
    chunk: int,
    selection: np.ndarray,
    energy_unit: str = "kcal/mol",
) -> tuple[np.ndarray, np.ndarray]:
    """Read selected all-atom coordinates and forces, unprojected, in float64.

    The forces are in ``<energy_unit>/Angstrom``.

    :raises ValueError: If no frame survived the selection."""

    coords, forces = [], []
    blocks = iter_paired_blocks(run_dir, aa_pdb, n_atoms, chunk, selection, energy_unit)
    for positions, f_atoms in blocks:
        coords.append(positions)
        forces.append(f_atoms)
    if not coords:
        raise ValueError(f"{run_dir}: no frames survived the selection.")
    return np.concatenate(coords), np.concatenate(forces)


def project_run(
    run_dir: Path,
    aa_pdb: Path,
    cg_matrix: np.ndarray,
    projection: np.ndarray,
    n_atoms: int,
    chunk: int,
    selection: np.ndarray,
    energy_unit: str = "kcal/mol",
) -> tuple[np.ndarray, np.ndarray]:
    """Project one run's selected frames onto the CG beads.

    :return: ``(cg_coords, cg_forces)`` in Angstrom and ``<energy_unit>/Angstrom``.
    :raises ValueError: If no frame survived the selection."""

    coords, forces = [], []
    blocks = iter_paired_blocks(run_dir, aa_pdb, n_atoms, chunk, selection, energy_unit)
    for positions, f_atoms in blocks:
        coords.append(np.einsum("mn,ind->imd", cg_matrix, positions).astype(np.float32))
        forces.append(np.einsum("mn,ind->imd", projection, f_atoms).astype(np.float32))

    if not coords:
        raise ValueError(f"{run_dir}: no frames survived the selection.")
    return np.concatenate(coords), np.concatenate(forces)


def build_dataset(
    run_dirs: Path | list[Path],
    bead_pdb: Path,
    out_dir: Path,
    force_map: ForceMap = "slice_optimize",
    fit_frames: int = 500,
    chunk: int = 500,
    topology: Path | None = None,
    cgschnet_config: Path | None = None,
    data_root: Path | None = None,
    name: str | None = None,
    stride: int = 1,
    start: int = 0,
    stop: int | None = None,
    frame_indices: Path | None = None,
    prior_device: str = "cpu",
    write_cg_dcd: bool = False,
    native_pdb: Path | None = None,
) -> dict[str, object]:
    """Project one or more all-atom runs onto their CG beads and write the training arrays.

    Pooled runs must share a temperature: the conditional mean force is temperature-dependent.

    :param topology: All-atom topology; defaults to the first run's ``initial_structure.pdb``.
    :param cgschnet_config: cgschnet config; when given, prior forces are subtracted and an
        mlcg-ready ``.h5`` is written alongside the arrays. The forces, the prior and the delta are
        then in the model's ``model_energy_unit`` per Angstrom (the ``.h5`` records it as the
        ``energy_unit`` attribute); without it they stay in kcal/mol/Angstrom.
    :param data_root: Root the config's relative paths resolve against; required with ``cgschnet_config``.
    :param name: Molecule name for the h5 groups; defaults to the first run's name.
    :param frame_indices: ``.npy`` of explicit indices, applied to every run.
    :param prior_device: Device for prior-force evaluation (``"cpu"`` or ``"cuda"``)."""

    if cgschnet_config is not None and data_root is None:
        raise ValueError("cgschnet_config needs a data_root")
    energy_unit = (
        "kcal/mol"
        if cgschnet_config is None
        else load_config(str(cgschnet_config)).model_energy_unit
    )
    runs = [run_dirs] if isinstance(run_dirs, Path) else list(run_dirs)
    if not runs:
        raise ValueError("At least one run directory is required.")
    name = name or runs[0].name

    aa_pdb = topology or RunLayout(runs[0]).initial
    aa_topology = md.load(str(aa_pdb)).topology
    cg_topology = md.load(str(bead_pdb)).topology
    indices = bead_indices(aa_topology, cg_topology)
    logger.info(f"{len(indices)} beads from {aa_topology.n_atoms} atoms, {len(runs)} run(s)")

    cg_matrix = np.zeros((len(indices), aa_topology.n_atoms))
    cg_matrix[np.arange(len(indices)), indices] = 1.0

    # Pairing is positional: frame i of forces.npy is frame i of the DCD. Check it rather
    # than discovering a truncated force file as a quietly shorter dataset.
    selections, source_frames = [], []
    for run in runs:
        layout = RunLayout(run)
        with md.open(str(layout.trajectory)) as handle:
            n_dcd = len(handle)
        n_force = count_frames(layout.forces)
        if n_force != n_dcd:
            raise ValueError(
                f"{run}: forces.npy has {n_force} frames but the DCD has {n_dcd}. "
                "Frame pairing is positional, so a mismatch means the run is incomplete."
            )
        source_frames.append(n_dcd)
        selections.append(frame_selection(n_dcd, stride, start, stop, frame_indices))

    # The map depends on the topology and constraints, not on the frames, so it is fit
    # once on the first run's selected prefix and reused everywhere. Reusing it is also
    # required: a per-run map would make the pooled forces inconsistent.
    first = selections[0][:fit_frames]
    fit_coords, fit_forces = read_all_atom(
        runs[0], aa_pdb, aa_topology.n_atoms, chunk, first, energy_unit
    )
    projection, n_constraints = build_force_map(
        fit_coords,
        fit_forces,
        cg_matrix,
        force_map,
        expected_constraints=_run_constraints(runs[0]),
    )

    coords_blocks, forces_blocks, per_run = [], [], []
    for run, selection in zip(runs, selections):
        c, f = project_run(
            run, aa_pdb, cg_matrix, projection, aa_topology.n_atoms, chunk, selection, energy_unit
        )
        coords_blocks.append(c)
        forces_blocks.append(f)
        per_run.append(
            {"run_dir": str(run), "n_frames": int(len(c)), "temperature": _run_temperature(run)}
        )
        logger.info(f"{run.name}: projected {len(c)} frames")

    out_dir.mkdir(parents=True, exist_ok=True)
    coords_out = np.concatenate(coords_blocks)
    forces_out = np.concatenate(forces_blocks)
    # Release the per-run blocks: they double peak memory once concatenated, which at
    # ~half a million frames is the difference between 2 GB and 4 GB.
    coords_blocks.clear()
    forces_blocks.clear()
    n_frames = int(len(coords_out))
    np.save(out_dir / "cg_coords.npy", coords_out)
    np.save(out_dir / "cg_forces.npy", forces_out)
    np.save(out_dir / "force_map.npy", projection)
    np.save(out_dir / "bead_indices.npy", indices)
    np.save(
        out_dir / "segment_lengths.npy", np.array([r["n_frames"] for r in per_run], dtype=np.int64)
    )

    temperatures = {r["temperature"] for r in per_run if r["temperature"] is not None}
    if len(temperatures) > 1:
        logger.warning(
            f"pooling runs at different temperatures {sorted(temperatures)}: the mean "
            "force is temperature-dependent, so the fitted potential targets neither."
        )

    delta_written = False
    embeds = None
    if cgschnet_config is not None:
        priors = prior_forces_from_config(
            coords_out,
            cgschnet_config,
            data_root,
            bead_pdb,
            device=prior_device,
        )
        delta = forces_out - priors
        np.save(out_dir / "cg_delta_forces.npy", delta)
        embeds = cg_embeddings(cgschnet_config, data_root, bead_pdb)
        write_h5(out_dir / f"{name}.h5", name, coords_out, delta, embeds, energy_unit)
        delta_written = True
        logger.info(
            f"delta forces: RMS {np.sqrt((delta**2).mean()):.2f} vs total "
            f"{np.sqrt((forces_out**2).mean()):.2f} {energy_unit}/A "
            f"(prior explains {100 * (1 - (delta**2).mean() / (forces_out**2).mean()):.1f}%)"
        )

    coverage = None
    if write_cg_dcd or native_pdb is not None:
        cg_traj = cg_trajectory(coords_out, bead_pdb)
        if write_cg_dcd:
            cg_traj.save_dcd(str(out_dir / "cg_trajectory.dcd"))
        if native_pdb is not None:
            coverage = cg_coverage(cg_traj, native_pdb, indices, bead_pdb)
            logger.info(
                f"CG-space coverage: Q {coverage['q_mean']:.3f} "
                f"[{coverage['q_min']:.3f}, {coverage['q_max']:.3f}], "
                f"Rg {coverage['rg_mean']:.3f} nm, "
                f"frames below Q=0.45: {100 * coverage['fraction_low_q']:.1f}%"
            )

    meta = {
        "run_dirs": [str(r) for r in runs],
        "runs": per_run,
        "bead_pdb": str(bead_pdb),
        "aa_topology": str(aa_pdb),
        "n_source_frames": [int(n) for n in source_frames],
        "n_frames": n_frames,
        "stride": int(stride),
        "start": int(start),
        "stop": None if stop is None else int(stop),
        "frame_indices": None if frame_indices is None else str(frame_indices),
        "n_beads": int(len(indices)),
        "n_atoms": int(aa_topology.n_atoms),
        "force_map": force_map,
        "fit_frames": int(len(first)),
        "n_constraints": int(n_constraints),
        "name": name,
        "delta_forces": delta_written,
        "cg_embeds": None if embeds is None else embeds.tolist(),
        "temperature": sorted(temperatures)[0] if len(temperatures) == 1 else sorted(temperatures),
        "cg_coverage": coverage,
        "units": {"positions": "angstrom", "forces": f"{energy_unit}/angstrom"},
    }
    (out_dir / "dataset.json").write_text(json.dumps(meta, indent=2))
    logger.info(f"wrote {n_frames} frames to {out_dir}")

    return meta


def cg_coverage(
    cg_traj: md.Trajectory, native_pdb: Path, indices: np.ndarray, bead_pdb: Path
) -> dict[str, float]:
    """Basin coverage of a CG dataset, measured in CG space and recorded in ``dataset.json``.

    ``Q`` is recomputed against a bead-projected reference, and CG ``Rg`` is mass-weighted over bead
    masses, so it is a bimodality probe rather than comparable to the all-atom value.

    :param cg_traj: CG trajectory in nm.
    :return: Summary statistics of ``Q`` and the radius of gyration."""

    from md_simulations.analysis.cvs import fraction_native_contacts, radius_of_gyration

    native = cg_native(native_pdb, indices, bead_pdb)
    q = fraction_native_contacts(cg_traj, native, min_seq_sep=6)
    rg = radius_of_gyration(cg_traj)
    return {
        "q_mean": float(q.mean()),
        "q_std": float(q.std()),
        "q_min": float(q.min()),
        "q_max": float(q.max()),
        "fraction_low_q": float(np.mean(q < 0.45)),
        "rg_mean": float(rg.mean()),
        "rg_std": float(rg.std()),
        "q_min_seq_sep": 6,
    }


def _run_temperature(run_dir: Path) -> float | None:
    """The run's temperature (K) from ``run_facts.json``, else from its summary text, else None."""

    facts = RunLayout(run_dir).read_facts()
    if facts is not None:
        return facts.get("temperature")
    return _summary_temperature(run_dir)


def _run_constraints(run_dir: Path) -> int | None:
    """The run's applied constraint count from ``run_facts.json``, else from its summary text, else None."""

    facts = RunLayout(run_dir).read_facts()
    if facts is not None:
        return facts.get("n_constraints")
    return _summary_constraints(run_dir)


def _summary_temperature(run_dir: Path) -> float | None:
    """Read the temperature (K) out of ``simulation_summary.txt``, or None if unavailable."""

    summary = RunLayout(run_dir).summary
    if not summary.exists():
        return None
    for line in summary.read_text().splitlines():
        if line.strip().startswith("Temperature:"):
            try:
                return float(line.split(":", 1)[1].strip().split()[0])
            except (ValueError, IndexError):
                return None
    return None


def _summary_constraints(run_dir: Path) -> int | None:
    """Read the applied constraint count out of ``simulation_summary.txt``, or None if unavailable."""

    summary = RunLayout(run_dir).summary
    if not summary.exists():
        return None
    for line in summary.read_text().splitlines():
        if line.strip().startswith("Constraints:"):
            try:
                # The summary writes this with a thousands separator.
                return int(line.split(":", 1)[1].strip().replace(",", ""))
            except ValueError:
                return None

    return None


def main() -> None:
    """CLI entry point."""

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--run",
        required=True,
        nargs="+",
        type=Path,
        help="One or more simulation output directories, pooled into one dataset. "
        "They must share a temperature.",
    )
    parser.add_argument(
        "--bead-pdb", required=True, type=Path, help="CG topology (bead set and order)."
    )
    parser.add_argument("--out", required=True, type=Path, help="Output directory.")
    parser.add_argument("--topology", type=Path, default=None, help="All-atom topology PDB.")
    parser.add_argument(
        "--force-map",
        default="slice_optimize",
        choices=["slice_optimize", "slice_aggregate"],
        help="aggforce map; slice_optimize carries ~32%% less variance.",
    )
    parser.add_argument("--fit-frames", type=int, default=500, help="Frames used to fit the map.")
    parser.add_argument("--chunk", type=int, default=500, help="Frames per in-memory block.")
    parser.add_argument(
        "--cgschnet-config",
        type=Path,
        default=None,
        help="cgschnet config; subtracts prior forces and writes an mlcg-ready .h5.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="Root for the cgschnet config's paths; needed with --cgschnet-config "
        "(else MD_DATA_ROOT, the workspace or the config's data_root).",
    )
    parser.add_argument("--name", default=None, help="Molecule name for the h5 groups.")
    parser.add_argument(
        "--stride", type=int, default=1, help="Keep every Nth frame (default 1: all frames)."
    )
    parser.add_argument(
        "--start", type=int, default=0, help="First frame to keep, to drop an equilibration."
    )
    parser.add_argument("--stop", type=int, default=None, help="One past the last frame to keep.")
    parser.add_argument(
        "--frame-indices",
        type=Path,
        default=None,
        help=".npy of explicit frame indices; excludes --stride/--start/--stop.",
    )
    parser.add_argument(
        "--prior-device",
        default="cpu",
        choices=["cpu", "cuda"],
        help="Device for prior-force evaluation (default cpu; use cuda for large sets).",
    )
    parser.add_argument(
        "--write-cg-dcd",
        action="store_true",
        help="Also write cg_trajectory.dcd so md-sim-cvs/-tica/-basins can read the CG set.",
    )
    parser.add_argument(
        "--native",
        type=Path,
        default=None,
        help="All-atom reference for the CG-space basin-coverage check in dataset.json.",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    data_root = None
    if args.cgschnet_config is not None:
        data_root = resolve_data_root(load_config(args.cgschnet_config), args.data_root)
    build_dataset(
        args.run,
        args.bead_pdb,
        args.out,
        force_map=args.force_map,
        fit_frames=args.fit_frames,
        chunk=args.chunk,
        topology=args.topology,
        cgschnet_config=args.cgschnet_config,
        data_root=data_root,
        name=args.name,
        stride=args.stride,
        start=args.start,
        stop=args.stop,
        frame_indices=args.frame_indices,
        prior_device=args.prior_device,
        write_cg_dcd=args.write_cg_dcd,
        native_pdb=args.native,
    )


if __name__ == "__main__":
    main()
