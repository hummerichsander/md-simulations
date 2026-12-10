#!/usr/bin/env python3
"""Build a CGSchNet force-matching dataset from an all-atom OpenMM run.

Projects the trajectory and forces onto the CG bead set and writes the ``.npy`` arrays (and
optionally an mlcg ``.h5``) that ``mlcg``'s training scripts consume. Everything here is in
Angstrom and kcal/mol, as ``aggforce``/``mlcg`` expect; OpenMM is nm and kJ/mol/nm.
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

from md_simulations.core.forces import FORCES_FILE, count_frames, read_forces

logger = logging.getLogger("md_simulations.prep.cgschnet_dataset")

ForceMap = Literal["slice_optimize", "slice_aggregate"]

# OpenMM nm / kJ mol^-1 nm^-1  ->  aggforce Angstrom / kcal mol^-1 A^-1
NM_TO_ANGSTROM = 10.0
KJNM_TO_KCALA = 1.0 / 4.184 / 10.0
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
    :param forces: All-atom forces (frames, n_atoms, 3) in kcal/mol/Angstrom.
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
    run_dir: Path, aa_pdb: Path, n_atoms: int, chunk: int, selection: np.ndarray
):
    """Yield selected all-atom coordinate/force blocks, in Angstrom and kcal/mol/Angstrom.

    Both readers advance unstrided in lockstep; the selection masks each paired block."""

    dcd = run_dir / "trajectory.dcd"
    force_blocks = iter_force_frames(run_dir / FORCES_FILE, n_atoms, chunk)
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
            (f_block[local] * KJNM_TO_KCALA).astype(np.float64),
        )


def read_all_atom(
    run_dir: Path, aa_pdb: Path, n_atoms: int, chunk: int, selection: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Read selected all-atom coordinates and forces, unprojected, in float64.

    :raises ValueError: If no frame survived the selection."""

    coords, forces = [], []
    for positions, f_atoms in iter_paired_blocks(run_dir, aa_pdb, n_atoms, chunk, selection):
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
) -> tuple[np.ndarray, np.ndarray]:
    """Project one run's selected frames onto the CG beads.

    :return: ``(cg_coords, cg_forces)`` in Angstrom and kcal/mol/Angstrom.
    :raises ValueError: If no frame survived the selection."""

    coords, forces = [], []
    for positions, f_atoms in iter_paired_blocks(run_dir, aa_pdb, n_atoms, chunk, selection):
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
        mlcg-ready ``.h5`` is written alongside the arrays.
    :param name: Molecule name for the h5 groups; defaults to the first run's name.
    :param frame_indices: ``.npy`` of explicit indices, applied to every run.
    :param prior_device: Device for prior-force evaluation (``"cpu"`` or ``"cuda"``)."""

    runs = [run_dirs] if isinstance(run_dirs, Path) else list(run_dirs)
    if not runs:
        raise ValueError("At least one run directory is required.")
    name = name or runs[0].name

    aa_pdb = topology or runs[0] / "initial_structure.pdb"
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
        with md.open(str(run / "trajectory.dcd")) as handle:
            n_dcd = len(handle)
        n_force = count_frames(run / FORCES_FILE)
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
    fit_coords, fit_forces = read_all_atom(runs[0], aa_pdb, aa_topology.n_atoms, chunk, first)
    projection, n_constraints = build_force_map(
        fit_coords,
        fit_forces,
        cg_matrix,
        force_map,
        expected_constraints=_summary_constraints(runs[0]),
    )

    coords_blocks, forces_blocks, per_run = [], [], []
    for run, selection in zip(runs, selections):
        c, f = project_run(
            run, aa_pdb, cg_matrix, projection, aa_topology.n_atoms, chunk, selection
        )
        coords_blocks.append(c)
        forces_blocks.append(f)
        per_run.append(
            {"run_dir": str(run), "n_frames": int(len(c)), "temperature": _summary_temperature(run)}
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
        priors = prior_forces(
            coords_out,
            cgschnet_config,
            data_root or Path("data"),
            bead_pdb,
            device=prior_device,
        )
        delta = forces_out - priors
        np.save(out_dir / "cg_delta_forces.npy", delta)
        embeds = cg_embeddings(cgschnet_config, data_root or Path("data"), bead_pdb)
        write_h5(out_dir / f"{name}.h5", name, coords_out, delta, embeds)
        delta_written = True
        logger.info(
            f"delta forces: RMS {np.sqrt((delta**2).mean()):.2f} vs total "
            f"{np.sqrt((forces_out**2).mean()):.2f} kcal/mol/A "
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
        "units": {"positions": "angstrom", "forces": "kcal/mol/angstrom"},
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


def _summary_temperature(run_dir: Path) -> float | None:
    """Read the temperature (K) out of ``simulation_summary.txt``, or None if unavailable."""

    summary = run_dir / "simulation_summary.txt"
    if not summary.exists():
        return None
    for line in summary.read_text().splitlines():
        if line.strip().startswith("Temperature:"):
            try:
                return float(line.split(":", 1)[1].strip().split()[0])
            except (ValueError, IndexError):
                return None
    return None


def prior_forces(
    cg_coords_angstrom: np.ndarray,
    cgschnet_config: Path,
    data_root: Path,
    bead_pdb: Path,
    device: str = "cpu",
    chunk: int = 200,
) -> np.ndarray:
    """Evaluate the fixed prior's forces on CG coordinates.

    SchNet trains on *delta* forces (CG force minus prior), as the prior is added back at
    simulation time. The prior-only potential is the shipped model without its trainable ``SchNet``.

    :param cg_coords_angstrom: CG coordinates (frames, n_beads, 3) in Angstrom.
    :param data_root: Data root the config's relative paths resolve against.
    :return: Prior forces (frames, n_beads, 3) in kcal/mol/Angstrom."""

    import torch

    from md_simulations.config.load import load_config
    from md_simulations.torch_potentials.cgschnet import (
        CGSchNetPotential,
        bead_permutation,
        prune_empty_terms,
        unwrap_energy_models,
    )

    config = load_config(str(cgschnet_config))
    topology = md.load(str(bead_pdb)).topology
    model = torch.load(
        str(config.resolve(data_root, config.model_file)), map_location=device, weights_only=False
    )
    configurations = torch.load(
        str(config.resolve(data_root, config.configurations_file)),
        map_location="cpu",
        weights_only=False,
    )
    template = configurations[0] if isinstance(configurations, (list, tuple)) else configurations

    terms = unwrap_energy_models(model)
    dropped = terms.pop("SchNet", None)
    if dropped is None:
        raise ValueError("model has no 'SchNet' term; cannot separate prior from learned part.")
    logger.info(f"prior-only potential keeps {len(terms)} terms, dropped SchNet")

    import copy

    template = copy.deepcopy(template)
    kept_models, kept_neighbor_list, _ = prune_empty_terms(terms, template.neighbor_list)
    template.neighbor_list = kept_neighbor_list

    model_top = md.load(str(config.resolve(data_root, config.input_pdb))).topology
    potential = CGSchNetPotential(
        kept_models,
        template,
        topology,
        permutation=bead_permutation(model_top, topology),
        device=device,
    )

    out = []
    for start in range(0, len(cg_coords_angstrom), chunk):
        block = cg_coords_angstrom[start : start + chunk] / NM_TO_ANGSTROM
        positions = torch.tensor(block, dtype=torch.float32, device=device).requires_grad_(True)
        potential(positions).sum().backward()
        out.append((-positions.grad).detach().cpu().numpy())

    return (np.concatenate(out) * KJNM_TO_KCALA).astype(np.float32)


def write_h5(
    path: Path,
    name: str,
    cg_coords: np.ndarray,
    cg_delta_forces: np.ndarray,
    cg_embeds: np.ndarray,
) -> None:
    """Write a single-molecule H5 dataset in the layout mlcg's training scripts expect.

    Layout is ``<name>/<name>/``. The attributes ``N_frames`` and ``cg_embeds`` are mandatory:
    ``mlcg.datasets.h5_dataset`` reads both unconditionally, and a file without them raises on load.

    :param cg_coords: CG coordinates (frames, n_beads, 3) in Angstrom.
    :param cg_delta_forces: Delta forces (frames, n_beads, 3) in kcal/mol/Angstrom.
    :raises ValueError: If the embedding length does not match the bead count."""

    import h5py

    if len(cg_embeds) != cg_coords.shape[1]:
        raise ValueError(
            f"cg_embeds has {len(cg_embeds)} entries but the coordinates have "
            f"{cg_coords.shape[1]} beads."
        )

    with h5py.File(path, "w") as handle:
        group = handle.create_group(f"{name}/{name}")
        group.create_dataset("cg_coords", data=cg_coords.astype(np.float32))
        group.create_dataset("cg_delta_forces", data=cg_delta_forces.astype(np.float32))
        group.attrs["cg_embeds"] = np.asarray(cg_embeds, dtype=np.int64)
        group.attrs["N_frames"] = int(cg_coords.shape[0])


def cg_embeddings(cgschnet_config: Path, data_root: Path, bead_pdb: Path) -> np.ndarray:
    """Per-bead embedding types for a CG topology, taken from the model's configurations.

    ``bead_permutation`` gives ``perm`` with ``perm[j]`` the caller-bead index at model slot ``j``,
    so recovering caller order is a scatter (``embeds[perm] = types``), not a gather.

    :param data_root: Data root the config's relative paths resolve against.
    :return: 1-D ``np.int64`` array of length ``n_beads``."""

    import torch

    from md_simulations.config.load import load_config
    from md_simulations.prep.cgschnet_embeddings import extract_atom_types
    from md_simulations.torch_potentials.cgschnet import bead_permutation

    config = load_config(str(cgschnet_config))
    configurations = torch.load(
        str(config.resolve(data_root, config.configurations_file)),
        map_location="cpu",
        weights_only=False,
    )
    types = extract_atom_types(configurations)

    model_top = md.load(str(config.resolve(data_root, config.input_pdb))).topology
    bead_top = md.load(str(bead_pdb)).topology
    permutation = bead_permutation(model_top, bead_top)
    if len(types) != len(permutation):
        raise ValueError(
            f"configurations carry {len(types)} bead types but the topology has "
            f"{len(permutation)} beads."
        )

    embeds = np.empty(len(permutation), dtype=np.int64)
    embeds[np.asarray(permutation, dtype=np.int64)] = types
    return embeds


def _summary_constraints(run_dir: Path) -> int | None:
    """Read the applied constraint count out of ``simulation_summary.txt``, or None if unavailable."""

    summary = run_dir / "simulation_summary.txt"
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
    parser.add_argument("--data-root", type=Path, default=Path("data"), help="cgschnet data root.")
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
    build_dataset(
        args.run,
        args.bead_pdb,
        args.out,
        force_map=args.force_map,
        fit_frames=args.fit_frames,
        chunk=args.chunk,
        topology=args.topology,
        cgschnet_config=args.cgschnet_config,
        data_root=args.data_root,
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
