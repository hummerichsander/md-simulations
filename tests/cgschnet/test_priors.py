"""``cgschnet.priors``: Boltzmann-inverted prior fits and the drivers that write their mlcg inputs."""

import importlib.util
import json
from pathlib import Path

import mdtraj as md
import numpy as np
import pytest
import torch

from md_simulations.cgschnet import priors as cgp
from md_simulations.cgschnet import priors_merge as pm
from md_simulations.cgschnet import topology as cgt
from md_simulations.cgschnet.priors import (
    build_priors,
    fit_priors,
    fit_protein_priors,
    prior_forces,
)
from md_simulations.cgschnet.topology import (
    bead_types,
    cg_topology,
    prior_neighbor_lists,
    protein_neighbor_lists,
)

from .peptides import molecule, peptide, polyalanine, write_toy_dataset

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("mlcg") is None, reason="requires the 'cgschnet-potentials' extra"
)


def test_a_graph_fit_puts_each_bond_minimum_where_its_histogram_peaks() -> None:
    """Three bond types drawn around 1.5, 1.4 and 1.2 A fit to those minima.

    Asserts on the fitted ``x_0``, since ``curve_fit`` warns and returns a plausible fit on a degenerate sample."""
    topology = md.Topology()
    residue = topology.add_residue("ALA", topology.add_chain())
    atoms = [topology.add_atom(n, md.element.carbon, residue) for n in ("N", "CA", "C", "O")]
    for a, b in zip(atoms[:-1], atoms[1:]):
        topology.add_bond(a, b)
    indices = np.arange(4)

    rng = np.random.default_rng(0)
    n, lengths = 4000, np.array([1.5, 1.4, 1.2])
    unit = rng.standard_normal((3, n, 3))
    unit /= np.linalg.norm(unit, axis=-1, keepdims=True)
    steps = (lengths + 0.05 * rng.standard_normal((n, 3))).T[..., None] * unit
    coords = np.concatenate([np.zeros((1, n, 3)), np.cumsum(steps, axis=0)]).transpose(1, 0, 2)

    types = bead_types(topology, indices)
    lists = prior_neighbor_lists(cg_topology(topology, indices))
    priors = fit_priors(coords.astype(np.float32), types, torch.full((4,), 12.0), lists, 300.0)

    x_0 = priors["bonds"].model.x_0
    for (i, j), r0 in zip([(0, 1), (1, 2), (2, 3)], lengths):
        assert float(x_0[types[i], types[j]]) == pytest.approx(r0, abs=0.03)


def test_a_graph_fit_with_a_stiff_omega_gives_bounded_forces() -> None:
    """A planar peptide bond jittered by 0.02 A fits to bounded forces, not the 3e5 coefficients of a 6-degree omega."""
    topology, beads = polyalanine(3)
    rng = np.random.default_rng(0)
    reference = 1.5 * np.cumsum(rng.standard_normal((len(beads), 3)), axis=0)
    coords = (reference + 0.02 * rng.standard_normal((2000, len(beads), 3))).astype(np.float32)
    lists = prior_neighbor_lists(cg_topology(topology, beads))
    types = bead_types(topology, beads)
    masses = torch.full((len(beads),), 12.0)

    priors = fit_priors(coords, types, masses, lists, 330.0)

    forces = prior_forces(priors, coords, types, masses, lists)
    assert set(priors) == {"bonds", "angles", "dihedrals", "omega", "repulsion"}
    assert np.isfinite(forces).all()
    assert np.abs(forces).max() < 1e4


def test_a_protein_fit_gives_finite_forces_on_every_term() -> None:
    """Every protein term fits to finite, bounded forces on jittered frames of a tripeptide."""
    topology = peptide(["GLY", "PRO", "ALA"])
    indices = np.arange(topology.n_atoms)
    rng = np.random.default_rng(0)
    reference = 1.5 * np.cumsum(rng.standard_normal((topology.n_atoms, 3)), axis=0)
    coords = (reference + 0.1 * rng.standard_normal((500, topology.n_atoms, 3))).astype(np.float32)
    lists = protein_neighbor_lists(topology, indices)
    types = bead_types(topology, indices)
    masses = torch.full((topology.n_atoms,), 12.0)

    priors = fit_protein_priors(coords, types, masses, lists, 330.0)

    forces = prior_forces(priors, coords, types, masses, lists)
    assert np.isfinite(forces).all()
    assert np.abs(forces).max() < 1e4


def test_statistics_pool_across_lengths() -> None:
    """A type tuple seen in two different-length peptides gets one shared, pooled parameter."""
    short, long = molecule(["ALA", "VAL"]), molecule(["ALA", "ALA", "VAL", "GLY", "ALA"], seed=2)
    pooled = cgp.fit_transferable_priors([short, long], 310.0)
    alone = cgp.fit_transferable_priors([short], 310.0)

    assert "bulk_bonds" in pooled and "bulk_bonds" not in alone  # the dipeptide has no bulk bond
    # CB(ALA)-CA, in both molecules' n-terminal bonds, is fit once from both their histograms.
    key = (cgt.CB_TYPES["ALA"], cgt.BACKBONE_TYPES["CA"])
    assert key in pm.populated_keys(pm.prior_modules(pooled)["n_term_bonds"])
    pooled_x0 = pm.prior_modules(pooled)["n_term_bonds"].x_0[key]
    assert pooled_x0 != pm.prior_modules(alone)["n_term_bonds"].x_0[key]
    assert torch.isfinite(pooled_x0)


def test_build_priors_writes_delta_forces_in_blocks_within_each_run(tmp_path: Path) -> None:
    """Delta forces are total minus prior, and the h5 blocks cover every frame once, cut within each run."""
    h5py = pytest.importorskip("h5py")
    n_frames = write_toy_dataset(tmp_path, [250, 150])
    summary = build_priors(tmp_path, fit_frames=n_frames, n_blocks=2, n_configurations=3)

    forces = np.load(tmp_path / "cg_forces.npy")
    delta = np.load(tmp_path / "cg_delta_forces.npy")
    assert not np.allclose(delta, forces)
    assert summary["segment_lengths"] == [125, 125, 75, 75]
    with h5py.File(tmp_path / "ala2_bysegment.h5") as handle:
        stacked = np.concatenate(
            [handle["ala2"][name]["cg_delta_forces"][:] for name in summary["segments"]]
        )
    np.testing.assert_allclose(stacked, delta, rtol=1e-6)

    configurations = torch.load(tmp_path / "configurations.pt", weights_only=False)
    assert len(configurations) == 3
    assert set(configurations[0].neighbor_list) == set(
        torch.load(tmp_path / "priors.pt", weights_only=False)
    )


def test_build_transferable_priors_writes_artifacts(tmp_path: Path) -> None:
    """The driver pools several sequences and writes priors, configurations and a summary."""
    pdbs, trajectories = tmp_path / "pdbs", tmp_path / "trajectories"
    pdbs.mkdir()
    trajectories.mkdir()
    rng = np.random.default_rng(0)
    for name, residues in (("AV", ["ALA", "VAL"]), ("AVTS", ["ALA", "VAL", "THR", "SER"])):
        topology = peptide(residues)
        reference = 0.15 * np.cumsum(rng.standard_normal((topology.n_atoms, 3)), axis=0)
        frames = reference + 0.01 * rng.standard_normal((30, topology.n_atoms, 3))
        md.Trajectory(np.zeros((1, topology.n_atoms, 3)), topology).save_pdb(
            str(pdbs / f"{name}.pdb")
        )
        np.savez(trajectories / f"{name}.npz", sequence=name, positions=frames.astype(np.float32))

    reference_priors = cgp.fit_transferable_priors(
        [molecule(["ALA", "VAL", "THR", "SER"], seed=4)], 310.0
    )
    torch.save(reference_priors, tmp_path / "reference.pt")

    summary = cgp.build_transferable_priors(
        [str(trajectories / "*.npz")],
        pdbs,
        tmp_path / "out",
        temperature=310.0,
        n_frames=20,
        n_configurations=2,
        reference=tmp_path / "reference.pt",
        merge=True,
        only_terms=["n_term_*", "*_phi"],
    )

    assert summary["n_molecules"] == 2
    assert all(name.startswith("n_term_") or name.endswith("_phi") for name in summary["fit_terms"])
    assert summary["coverage_merged"]["n_missing"] == 0
    assert set(summary["priors"]) >= set(reference_priors)

    priors = torch.load(tmp_path / "out" / "priors.pt", weights_only=False)
    configurations = torch.load(tmp_path / "out" / "configurations.pt", weights_only=False)
    assert len(configurations) == 2
    assert set(configurations[0].neighbor_list) == set(priors)
    assert json.loads((tmp_path / "out" / "priors.json").read_text())["molecules"] == ["AV", "AVTS"]


def test_build_priors_rejects_what_it_cannot_fit(tmp_path: Path) -> None:
    """A dataset that already has delta forces and an unknown scheme both raise."""
    (tmp_path / "dataset.json").write_text(json.dumps({"runs": [{}], "delta_forces": True}))
    with pytest.raises(ValueError, match="delta forces"):
        build_priors(tmp_path)

    write_toy_dataset(tmp_path, [20])
    with pytest.raises(ValueError, match="unknown prior scheme"):
        build_priors(tmp_path, scheme="mystery")  # type: ignore[arg-type]


def test_the_transferable_driver_rejects_what_it_cannot_find(tmp_path: Path) -> None:
    """Merging without a reference, a pattern matching no term and no trajectory at all raise."""
    with pytest.raises(ValueError, match="--reference"):
        cgp.build_transferable_priors(["*.npz"], tmp_path, tmp_path / "out", merge=True)
    with pytest.raises(ValueError, match="matches none"):
        cgp.selected_terms(["bulk_bonds", "ALA_phi"], ["*_psi"])
    with pytest.raises(ValueError, match="no trajectory"):
        cgp.discover_pairs([str(tmp_path / "*.npz")], tmp_path, None)
