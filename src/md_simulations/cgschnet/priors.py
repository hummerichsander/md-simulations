"""Fit the fixed priors of a CGSchNet and write its mlcg inputs.

Takes a force-matching dataset from :mod:`.dataset` (built *without*
``--cgschnet-config``) and writes ``priors.pt``, ``<name>_bysegment.h5`` (delta forces in
contiguous blocks per run) and ``configurations.pt`` (a few ``AtomicData`` frames).

``--scheme graph`` reads the CG topology off the all-atom bond graph, which suits any bead set;
``--scheme protein`` reproduces mlcg's transferable protein terms and avoids the stiff dihedrals of
the generic scheme on N CA CB C O. The topology helpers are in :mod:`.topology`, the reference
merge in :mod:`.priors_merge`, the command lines in :mod:`md_simulations.cgschnet.priors_cli`."""

import fnmatch
import glob
import json
import logging
from collections.abc import Iterable, Sequence
from itertools import zip_longest
from pathlib import Path
from typing import Literal

import mdtraj as md
import numpy as np
import torch
from torch import Tensor

from md_simulations.cgschnet.finetune import write_multi_h5
from md_simulations.cgschnet.priors_merge import (
    drop_unfit_keys,
    merge_priors,
    prior_coverage,
    prior_modules,
)
from md_simulations.cgschnet.topology import (
    CGMolecule,
    atomic_data,
    bead_types,
    cg_topology,
    collated_molecules,
    pad_neighbor_lists,
    peptide_molecule,
    prior_neighbor_lists,
    protein_neighbor_lists,
    term_order,
    union_terms,
)
from md_simulations.units import R_KCALMOL

logger = logging.getLogger("md_simulations.cgschnet.priors")

KB_KCAL = R_KCALMOL


# Omega is a ~6 deg wide peak at 180 deg; the 6-degree fit gave it |k| ~ 3e5 on ala5.
GRAPH_DIHEDRAL_DEGREES = {"dihedrals": 3, "omega": 1}


def fit_priors(
    coords: np.ndarray, types: Tensor, masses: Tensor, neighbor_lists: dict, temperature: float
) -> torch.nn.ModuleDict:
    """Boltzmann-invert every prior term from the frames' feature histograms.

    :param temperature: Temperature of the source ensemble in K."""
    from mlcg.geometry.statistics import compute_statistics, fit_baseline_models
    from mlcg.nn import Dihedral, GradientsOut, HarmonicAngles, HarmonicBonds, Repulsion

    data = collated(coords, types, masses, neighbor_lists)
    beta = 1.0 / (KB_KCAL * temperature)
    classes = [HarmonicBonds, HarmonicAngles, Repulsion]
    priors, _ = fit_baseline_models(data, beta, [c for c in classes if c.name in neighbor_lists])

    for name, n_degs in GRAPH_DIHEDRAL_DEGREES.items():
        if name in neighbor_lists:
            statistics = compute_statistics(
                data, name, beta, TargetPrior=Dihedral, target_fit_kwargs={"n_degs": n_degs}
            )
            priors[name] = Dihedral(statistics, n_degs=n_degs, name=name)

    return torch.nn.ModuleDict({k: GradientsOut(v, targets="forces") for k, v in priors.items()})


# Fourier degrees of the transferable checkpoint's dihedral terms; every other phi / psi has 3.
# Stiff terms get few degrees: a 4-11 deg wide peak fills too few histogram bins for more.
PROTEIN_DIHEDRAL_DEGREES = {
    "PRO_phi": 1,
    "pro_omega": 2,
    "non_pro_omega": 1,
    "gamma_1": 1,
    "gamma_2": 1,
}


def fit_protein_priors(
    coords: np.ndarray, types: Tensor, masses: Tensor, neighbor_lists: dict, temperature: float
) -> torch.nn.ModuleDict:
    """Boltzmann-invert the terms of :func:`protein_neighbor_lists` with mlcg's protein classes.

    :param temperature: Temperature of the source ensemble in K."""
    molecule = CGMolecule(coords, types, masses, neighbor_lists)
    return fit_transferable_priors([molecule], temperature, list(neighbor_lists))


def collated(coords: np.ndarray, types: Tensor, masses: Tensor, neighbor_lists: dict):
    """Collate one molecule's CG frames into one batched mlcg ``AtomicData``."""
    molecule = CGMolecule(coords, types, masses, neighbor_lists)
    return collated_molecules([molecule], list(neighbor_lists))


# ---------------------------------------------------------------------------
# Many topologies at once: the transferable priors pooled over whole peptide sets
# ---------------------------------------------------------------------------


def fit_transferable_priors(
    molecules: Sequence[CGMolecule],
    temperature: float,
    terms: Iterable[str] | None = None,
) -> torch.nn.ModuleDict:
    """Fit the transferable protein priors from many topologies at once.

    Each parameter is Boltzmann inverted from the pooled histogram of its bead-type tuple.

    :param temperature: Temperature of the source ensembles in K (they must share one).
    :param terms: Terms to fit; the molecules' union when omitted. A term no molecule has an
        interaction for is skipped with a warning rather than fitted from nothing."""
    terms = list(terms) if terms is not None else union_terms(molecules)
    data = collated_molecules(molecules, terms)
    return fit_collated_protein_priors(data, terms, 1.0 / (KB_KCAL * temperature))


def fit_collated_protein_priors(data, terms: Iterable[str], beta: float) -> torch.nn.ModuleDict:
    """Boltzmann-invert the named protein terms of an already collated ``AtomicData``.

    :param beta: Inverse temperature in 1/(kcal/mol).
    :raises ValueError: On a term with no protein prior class."""
    from mlcg.geometry.statistics import compute_statistics
    from mlcg.nn import Dihedral, GradientsOut, Repulsion
    from mlcg.nn.prior.harmonic import GeneralAngles, GeneralBonds

    priors = torch.nn.ModuleDict()
    for name in terms:
        n_interactions = data.neighbor_list[name]["index_mapping"].shape[1]
        if n_interactions == 0:
            logger.warning(f"{name}: no interaction in the pooled set; term not fit.")
            continue
        logger.info(f"{name}: fitting {n_interactions} interactions")
        match name:
            case "non_bonded":
                prior = Repulsion(compute_statistics(data, name, beta, TargetPrior=Repulsion))
                prior.name = name
            case _ if name.endswith("_bonds"):
                statistics = compute_statistics(data, name, beta, TargetPrior=GeneralBonds)
                prior = GeneralBonds(statistics, name)
            case _ if name.endswith("_angles"):
                statistics = compute_statistics(data, name, beta, TargetPrior=GeneralAngles)
                prior = GeneralAngles(statistics, name)
            case _ if term_order(name) == 4:
                n_degs = PROTEIN_DIHEDRAL_DEGREES.get(name, 3)
                statistics = compute_statistics(
                    data, name, beta, TargetPrior=Dihedral, target_fit_kwargs={"n_degs": n_degs}
                )
                prior = Dihedral(statistics, n_degs=n_degs, name=name)
            case _:  # unreachable: term_order rejects anything else first.
                raise ValueError(f"no protein prior class for term {name!r}.")
        dropped = drop_unfit_keys(prior)
        if dropped:
            logger.warning(f"{name}: dropped {dropped} type tuple(s) whose fit did not converge.")
        priors[name] = GradientsOut(prior, targets="forces")

    return priors


def load_prior_modules(path: Path) -> dict[str, torch.nn.Module]:
    """Read a reference prior set off disk (``priors.pt``, or a combined model-and-prior checkpoint)."""
    return prior_modules(torch.load(str(path), map_location="cpu", weights_only=False))


# ---------------------------------------------------------------------------
# The driver: fit the transferable priors from a directory of peptide trajectories
# ---------------------------------------------------------------------------


def discover_pairs(
    trajectories: Sequence[str], pdb_dir: Path, n_molecules: int | None, seed: int = 0
) -> list[tuple[Path, Path]]:
    """Sample (pdb, trajectory) pairs, taking from each pattern in turn.

    Round robin over the patterns, so one glob per peptide length samples the lengths evenly.

    :param n_molecules: How many pairs to keep; all of them when None.
    :raises ValueError: If no pattern matched a trajectory with a topology beside it."""
    rng = np.random.default_rng(seed)
    pools = []
    for pattern in trajectories:
        path = Path(pattern)
        if path.is_dir():
            matches = sorted(path.rglob("*.npz"))
        elif path.exists():
            matches = [path]
        else:
            matches = sorted(Path(p) for p in glob.glob(pattern, recursive=True))
        pairs = []
        for trajectory in matches:
            pdb = pdb_dir / f"{trajectory.stem}.pdb"
            if pdb.exists():
                pairs.append((pdb, trajectory))
            else:
                logger.warning(f"no topology {pdb} for {trajectory}; skipped.")
        rng.shuffle(pairs)
        pools.append(pairs)

    picked: list[tuple[Path, Path]] = []
    for taken in zip_longest(*pools):
        for pair in taken:
            if pair is not None and (n_molecules is None or len(picked) < n_molecules):
                picked.append(pair)
    if not picked:
        raise ValueError(
            f"no trajectory with a topology in {pdb_dir} matched {list(trajectories)}."
        )
    return picked


def selected_terms(terms: Iterable[str], patterns: Sequence[str] | None) -> list[str]:
    """The terms whose name matches one of the glob patterns.

    :param patterns: ``fnmatch`` patterns, e.g. ``["n_term_*", "*_phi"]``; None keeps every term.
    :raises ValueError: If a pattern matches nothing, which is always a typo."""
    terms = sorted(terms)
    if patterns is None:
        return terms
    kept: set[str] = set()
    for pattern in patterns:
        matches = fnmatch.filter(terms, pattern)
        if not matches:
            raise ValueError(f"term pattern {pattern!r} matches none of {terms}.")
        kept.update(matches)
    return sorted(kept)


def build_transferable_priors(
    trajectories: Sequence[str],
    pdb_dir: Path,
    out_dir: Path,
    temperature: float = 310.0,
    n_molecules: int | None = 300,
    n_frames: int = 50,
    n_configurations: int = 32,
    reference: Path | None = None,
    merge: bool = False,
    only_terms: Sequence[str] | None = None,
    seed: int = 0,
    positions_key: str = "positions",
) -> dict[str, object]:
    """Fit the transferable protein priors across many peptides and write the mlcg inputs.

    Takes trajectories directly, never a force-matching dataset. Writes ``priors.pt`` and
    ``configurations.pt`` as the single-molecule path does, plus a ``priors.json`` coverage report.

    :param temperature: Temperature of the source ensembles in K.
    :param only_terms: ``fnmatch`` patterns limiting which terms are refit (a hybrid refit keeps
        the rest of ``reference``); every term of the sampled molecules when None.
    :return: Summary of what was fit and written, with the coverage report before (``coverage``)
        and, when merging, after the merge (``coverage_merged``).
    :raises ValueError: If ``merge`` or ``only_terms`` is asked for without a ``reference``."""
    if reference is None and (merge or only_terms):
        raise ValueError("--merge-reference and --only-terms need a --reference prior set.")

    pairs = discover_pairs(trajectories, pdb_dir, n_molecules, seed)
    logger.info(f"pooling {len(pairs)} sequences x {n_frames} frames at {temperature} K")
    molecules = [
        peptide_molecule(pdb, trajectory, n_frames, positions_key) for pdb, trajectory in pairs
    ]

    reference_modules = load_prior_modules(reference) if reference is not None else {}
    sampled = set(union_terms(molecules))
    # A pattern may name a term only the reference has; those are merged in, not fit from nothing.
    available = sorted(sampled | set(reference_modules))
    fit_terms = [name for name in selected_terms(available, only_terms) if name in sampled]
    logger.info(
        f"fitting {len(fit_terms)} terms over {sum(len(m.coords) for m in molecules)} frames"
    )

    priors = fit_transferable_priors(molecules, temperature, fit_terms)
    coverage = prior_coverage(priors, reference_modules) if reference_modules else {}
    if coverage:
        logger.info(
            f"coverage before merge: {coverage['n_covered']}/{coverage['n_reference_keys']} "
            f"of the reference's parameter tuples"
        )
    merged_coverage = {}
    if merge:
        priors = merge_priors(priors, reference_modules)
        merged_coverage = prior_coverage(priors, reference_modules)
        logger.info(
            f"coverage after merge: {merged_coverage['n_covered']}/"
            f"{merged_coverage['n_reference_keys']}"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(priors, out_dir / "priors.pt")

    terms = sorted(priors)
    configurations = [
        atomic_data(
            molecule.coords[:1],
            molecule.types,
            molecule.masses,
            pad_neighbor_lists(
                {k: v for k, v in molecule.neighbor_lists.items() if k in set(terms)}, terms
            ),
        )[0]
        for molecule in molecules[:n_configurations]
    ]
    torch.save(configurations, out_dir / "configurations.pt")

    summary: dict[str, object] = {
        "priors": terms,
        "molecules": [molecule.name for molecule in molecules],
        "n_molecules": len(molecules),
        "n_frames_per_molecule": n_frames,
        "n_frames": int(sum(len(molecule.coords) for molecule in molecules)),
        "temperature": temperature,
        "fit_terms": fit_terms,
        "merged": bool(merge),
        "reference": str(reference) if reference is not None else None,
        "coverage": coverage,
        "coverage_merged": merged_coverage,
        "seed": seed,
    }
    (out_dir / "priors.json").write_text(json.dumps(summary, indent=2))
    logger.info(f"wrote {out_dir / 'priors.pt'} and {len(configurations)} configurations")

    return summary


def prior_forces(
    priors: torch.nn.ModuleDict,
    coords: np.ndarray,
    types: Tensor,
    masses: Tensor,
    neighbor_lists: dict,
    chunk: int = 20000,
) -> np.ndarray:
    """Evaluate the summed prior forces on every frame.

    :param chunk: Frames per forward.
    :return: ``(F, N, 3)`` prior forces in kcal/mol/Angstrom."""
    from torch_geometric.loader import DataLoader

    forces = []
    for start in range(0, len(coords), chunk):
        block = coords[start : start + chunk]
        data = next(iter(DataLoader(atomic_data(block, types, masses, neighbor_lists), len(block))))
        total = torch.zeros_like(data.pos)
        for name, prior in priors.items():
            data = prior(data)
            total += data.out[name]["forces"].detach()
        forces.append(total.reshape(block.shape).numpy())

    return np.concatenate(forces)


def build_priors(
    dataset_dir: Path,
    fit_frames: int = 50000,
    n_blocks: int = 10,
    n_configurations: int = 32,
    scheme: Literal["graph", "protein"] = "graph",
    chunk: int = 20000,
) -> dict[str, object]:
    """Fit the priors of a dataset and write ``priors.pt``, the h5 and ``configurations.pt``.

    :param dataset_dir: Output directory of :mod:`.dataset` (no prior subtracted).
    :param scheme: ``"graph"`` for terms read off the all-atom bond graph (any bead set), ``"protein"``
        for the transferable model's terms on N CA CB C O.
    :param chunk: Frames per prior-force forward; lower it when a large molecule runs out of memory.
    :raises ValueError: If the dataset already has delta forces, or on an unknown scheme."""
    meta = json.loads((dataset_dir / "dataset.json").read_text())
    if meta["delta_forces"]:
        raise ValueError(f"{dataset_dir} already has delta forces; build it without a prior.")

    aa_topology = md.load_topology(meta["aa_topology"])
    indices = np.load(dataset_dir / "bead_indices.npy")
    coords = np.load(dataset_dir / "cg_coords.npy")
    forces = np.load(dataset_dir / "cg_forces.npy")

    match scheme:
        case "graph":
            neighbor_lists = prior_neighbor_lists(cg_topology(aa_topology, indices))
            fit = fit_priors
        case "protein":
            neighbor_lists = protein_neighbor_lists(aa_topology, indices)
            fit = fit_protein_priors
        case _:
            raise ValueError(f"unknown prior scheme {scheme!r}; expected 'graph' or 'protein'.")
    types = bead_types(aa_topology, indices)
    masses = torch.tensor([aa_topology.atom(int(i)).element.mass for i in indices])
    for name, nl in neighbor_lists.items():
        logger.info(f"{name}: {nl['index_mapping'].t().tolist()}")

    stride = max(1, len(coords) // fit_frames)
    priors = fit(coords[::stride], types, masses, neighbor_lists, meta["temperature"])
    torch.save(priors, dataset_dir / "priors.pt")

    delta = forces - prior_forces(priors, coords, types, masses, neighbor_lists, chunk)
    explained = 1 - (delta**2).mean() / (forces**2).mean()
    logger.info(
        f"delta forces: RMS {np.sqrt((delta**2).mean()):.2f} vs total "
        f"{np.sqrt((forces**2).mean()):.2f} kcal/mol/A (prior explains {100 * explained:.1f}%)"
    )
    np.save(dataset_dir / "cg_delta_forces.npy", delta)

    # blocks are cut within each run, so none straddles a run boundary.
    lengths = np.concatenate(
        [
            np.diff(np.linspace(0, run["n_frames"], n_blocks + 1).astype(np.int64))
            for run in meta["runs"]
        ]
    )
    names = write_multi_h5(
        dataset_dir / f"{meta['name']}_bysegment.h5",
        meta["name"],
        coords,
        delta,
        types.numpy(),
        lengths,
    )

    picks = np.linspace(0, len(coords) - 1, n_configurations).astype(np.int64)
    torch.save(
        atomic_data(coords[picks], types, masses, neighbor_lists),
        dataset_dir / "configurations.pt",
    )

    summary = {
        "priors": sorted(priors),
        "neighbor_lists": {k: v["index_mapping"].t().tolist() for k, v in neighbor_lists.items()},
        "fit_frames": int(len(coords[::stride])),
        "temperature": meta["temperature"],
        "scheme": scheme,
        "prior_explained_force_variance": float(explained),
        "segments": names,
        "segment_lengths": lengths.tolist(),
        "embedding_size": int(types.max()) + 1,
    }
    (dataset_dir / "priors.json").write_text(json.dumps(summary, indent=2))
    logger.info(f"wrote priors, {len(names)} segments and {n_configurations} configurations")

    return summary
