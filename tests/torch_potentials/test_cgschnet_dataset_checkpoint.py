"""The dataset steps that start from a CGSchNet checkpoint: prior forces and bead embeddings.

They reuse the fake checkpoint of ``test_cgschnet_potential`` (no mlcg, no data files)."""

from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from md_simulations.cgschnet.dataset_io import (
    cg_embeddings,
    prior_forces_from_config,
)

from .test_cgschnet_potential import _bead_types, _checkpoint_config, _write_checkpoint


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
def coords() -> np.ndarray:
    """Three frames of six beads, well apart, in Angstrom."""
    rng = np.random.default_rng(0)
    base = np.arange(6, dtype=np.float64)[:, None] * np.ones(3) * 2.0
    return (base + rng.normal(0.0, 0.3, (3, 6, 3))).astype(np.float32)


@pytest.mark.parametrize("unit", ["kcal/mol", "kJ/mol"])
def test_kj_model_prior_forces(tmp_path: Path, coords: np.ndarray, unit: str) -> None:
    """Prior forces come back in the model's own unit per Angstrom, whichever unit that is.

    A kJ/mol model used to be scaled by 4.184 as if it were kcal/mol on the way in."""
    _write_checkpoint(tmp_path)
    config = _config_file(tmp_path, model_energy_unit=unit)
    forces = prior_forces_from_config(coords, config, tmp_path, tmp_path / "cg.pdb")

    assert forces.dtype == np.float32
    assert np.allclose(forces, _chain_forces(coords, 5), atol=1e-4)


def test_prior_forces_drop_the_schnet_term(tmp_path: Path, coords: np.ndarray) -> None:
    """A model without a ``SchNet`` term cannot be split into prior and learned part."""
    _write_checkpoint(tmp_path, with_schnet=False)
    with pytest.raises(ValueError, match="SchNet"):
        prior_forces_from_config(coords, _config_file(tmp_path), tmp_path, tmp_path / "cg.pdb")


def test_prior_forces_use_the_configured_replica(tmp_path: Path, coords: np.ndarray) -> None:
    """``replica`` picks the configuration whose neighbour lists the prior is built on."""
    _write_checkpoint(tmp_path)
    configurations = torch.load(tmp_path / "configs.pt", weights_only=False)
    bonds = configurations[1].neighbor_list["bonds"]
    bonds["index_mapping"] = bonds["index_mapping"][:, :3]  # configuration 1 has 3 bonds
    bonds["mapping_batch"] = bonds["mapping_batch"][:3]
    torch.save(configurations, tmp_path / "configs.pt")

    pdb = tmp_path / "cg.pdb"
    first = prior_forces_from_config(coords, _config_file(tmp_path, replica=0), tmp_path, pdb)
    second = prior_forces_from_config(coords, _config_file(tmp_path, replica=1), tmp_path, pdb)
    assert np.allclose(first, _chain_forces(coords, 5), atol=1e-4)
    assert np.allclose(second, _chain_forces(coords, 3), atol=1e-4)


@pytest.mark.parametrize("replica", [0, 1])
def test_embeddings_use_the_configured_replica(tmp_path: Path, replica: int) -> None:
    """The bead types are those of the configuration at ``replica``, in the caller's bead order."""
    _write_checkpoint(tmp_path)
    config = _config_file(tmp_path, replica=replica)
    embeds = cg_embeddings(config, tmp_path, tmp_path / "cg.pdb")

    assert embeds.dtype == np.int64
    assert embeds.tolist() == _bead_types(replica).tolist()


def test_missing_checkpoint_file_is_named(tmp_path: Path, coords: np.ndarray) -> None:
    """A missing input fails in the checkpoint loader, naming the file's role."""
    _write_checkpoint(tmp_path)
    (tmp_path / "configs.pt").unlink()
    with pytest.raises(FileNotFoundError, match="configurations_file"):
        cg_embeddings(_config_file(tmp_path), tmp_path, tmp_path / "cg.pdb")
