"""``cgschnet.dataset_io``: the unit conversion, prior forces, bead embeddings and the ``.h5`` writer."""

from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from md_simulations.cgschnet.dataset_io import (
    NM_TO_ANGSTROM,
    cg_embeddings,
    force_scale,
    prior_forces_from_config,
    write_h5,
)

from .fakes import _bead_types, _checkpoint_config, _write_checkpoint


def _config_file(directory: Path, **overrides) -> Path:
    """Write the fake checkpoint's config as YAML."""
    config = _checkpoint_config(**overrides)
    path = directory / "cgschnet.yaml"
    path.write_text(yaml.safe_dump(config.model_dump(mode="json", exclude_none=True)))
    return path


def _chain_forces(coords_angstrom: np.ndarray, n_pairs: int, k: float = 2.0, r0: float = 1.0):
    """Analytic forces of ``k (d - r0)^2`` on the first ``n_pairs`` chain bonds, per Angstrom.

    The fake ``bonds`` term, like mlcg, works in Angstrom and the model's energy unit, so this is
    exactly what a prior-force dataset step must return."""
    xyz = coords_angstrom.astype(np.float64)
    forces = np.zeros_like(xyz)
    for i in range(n_pairs):
        delta = xyz[:, i] - xyz[:, i + 1]
        dist = np.linalg.norm(delta, axis=-1, keepdims=True)
        pull = -2.0 * k * (dist - r0) * delta / dist
        forces[:, i] += pull
        forces[:, i + 1] -= pull
    return forces


@pytest.fixture
def frames() -> np.ndarray:
    """Three frames of six beads, well apart, in Angstrom."""
    rng = np.random.default_rng(0)
    base = np.arange(6, dtype=np.float64)[:, None] * np.ones(3) * 2.0
    return (base + rng.normal(0.0, 0.3, (3, 6, 3))).astype(np.float32)


def test_force_scale_goes_from_kjmol_per_nm_to_the_models_unit_per_angstrom() -> None:
    """The kcal factor is the historical 1 / 4.184 / 10; a kJ model only changes the length unit."""
    assert NM_TO_ANGSTROM == 10.0
    assert force_scale("kcal/mol") == pytest.approx(1.0 / 4.184 / 10.0)
    assert force_scale("kJ/mol") == pytest.approx(0.1)
    with pytest.raises(ValueError):
        force_scale("hartree")


@pytest.mark.parametrize("unit", ["kcal/mol", "kJ/mol"])
def test_prior_forces_come_back_in_the_models_own_unit(
    tmp_path: Path, frames: np.ndarray, unit: str
) -> None:
    """Prior forces equal the analytic ones per Angstrom, whichever unit the model is in.

    A kJ/mol model used to be scaled by 4.184 as if it were kcal/mol on the way in."""
    _write_checkpoint(tmp_path)
    config = _config_file(tmp_path, model_energy_unit=unit)
    forces = prior_forces_from_config(frames, config, tmp_path, tmp_path / "cg.pdb")

    assert forces.dtype == np.float32
    assert np.allclose(forces, _chain_forces(frames, 5), atol=1e-4)


def test_h5_arrays_are_in_the_models_unit(tmp_path: Path) -> None:
    """The same physical forces stored for a kJ/mol and a kcal/mol model differ by exactly 4.184.

    A mismatch between the arrays and ``energy_unit`` is a silent factor of 4.184, not an error."""
    h5py = pytest.importorskip("h5py")
    md_forces = -np.arange(1, 4, dtype=np.float64)[:, None, None] * np.ones((3, 5, 3))
    coords, embeds = np.zeros((3, 5, 3)), np.arange(5)

    stored = {}
    for unit in ("kcal/mol", "kJ/mol"):
        write_h5(tmp_path / "m.h5", "mol", coords, md_forces * force_scale(unit), embeds, unit)
        with h5py.File(tmp_path / "m.h5") as handle:
            group = handle["mol/mol"]
            assert group.attrs["energy_unit"] == unit
            stored[unit] = group["cg_delta_forces"][:]

    np.testing.assert_allclose(stored["kJ/mol"], md_forces * 0.1, rtol=1e-6)
    np.testing.assert_allclose(stored["kJ/mol"], stored["kcal/mol"] * 4.184, rtol=1e-6)


def test_write_h5_sets_what_mlcg_reads_back(tmp_path: Path) -> None:
    """The group holds the arrays at their shapes, and ``N_frames`` and ``cg_embeds`` that mlcg requires.

    ``energy_unit`` defaults to kcal/mol; mlcg ignores it. Reading the file back stands in for mlcg's loader."""
    h5py = pytest.importorskip("h5py")
    coords = np.zeros((7, 5, 3), dtype=np.float32)
    embeds = np.array([1, 2, 3, 4, 5], dtype=np.int64)
    write_h5(tmp_path / "mol.h5", "mol", coords, np.ones_like(coords), embeds)

    with h5py.File(tmp_path / "mol.h5") as handle:
        group = handle["mol/mol"]
        assert group.attrs["N_frames"] == 7
        assert np.array_equal(group.attrs["cg_embeds"], embeds)
        assert group.attrs["energy_unit"] == "kcal/mol"
        assert group["cg_coords"].shape == group["cg_delta_forces"].shape == (7, 5, 3)
        assert group["cg_coords"].dtype == np.float32


def test_the_configured_replica_picks_the_prior_and_the_bead_types(
    tmp_path: Path, frames: np.ndarray
) -> None:
    """``replica`` picks the configuration whose neighbour lists and bead types the dataset step reads."""
    _write_checkpoint(tmp_path)
    configurations = torch.load(tmp_path / "configs.pt", weights_only=False)
    bonds = configurations[1].neighbor_list["bonds"]
    bonds["index_mapping"] = bonds["index_mapping"][:, :3]  # configuration 1 has 3 bonds
    bonds["mapping_batch"] = bonds["mapping_batch"][:3]
    torch.save(configurations, tmp_path / "configs.pt")

    pdb = tmp_path / "cg.pdb"
    for replica, n_bonds in ((0, 5), (1, 3)):
        config = _config_file(tmp_path, replica=replica)
        forces = prior_forces_from_config(frames, config, tmp_path, pdb)
        embeds = cg_embeddings(config, tmp_path, pdb)

        assert np.allclose(forces, _chain_forces(frames, n_bonds), atol=1e-4)
        assert embeds.dtype == np.int64
        assert embeds.tolist() == _bead_types(replica).tolist()


def test_write_h5_rejects_embeddings_that_do_not_match_the_beads(tmp_path: Path) -> None:
    """Two embeddings for five beads raise instead of writing a file mlcg would misread."""
    pytest.importorskip("h5py")
    coords = np.zeros((2, 5, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="entries but"):
        write_h5(tmp_path / "mol.h5", "mol", coords, coords, np.array([1, 2], dtype=np.int64))


def test_a_model_without_a_schnet_term_has_no_prior_to_split_off(
    tmp_path: Path, frames: np.ndarray
) -> None:
    """A model without a ``SchNet`` term cannot be split into prior and learned part."""
    _write_checkpoint(tmp_path, with_schnet=False)
    with pytest.raises(ValueError, match="SchNet"):
        prior_forces_from_config(frames, _config_file(tmp_path), tmp_path, tmp_path / "cg.pdb")
