"""Fixtures of the cgschnet tests: a small fake potential, its fake checkpoint and the trp-cage reference.

The whole directory is skipped without the ``torch-potentials`` extra. The autouse
``_float64_default`` fixture is scoped here so gradient checks are numerically tight without
perturbing the default dtype of the rest of the suite."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("torch", reason="requires the 'torch-potentials' extra")

import torch  # noqa: E402
from torch import Tensor  # noqa: E402

from md_simulations.cgschnet.potential import CGSchNetPotential  # noqa: E402
from md_simulations.units import KCALMOL_TO_KJMOL, NM_TO_ANG  # noqa: E402

from .fakes import _six_bead_potential, _write_checkpoint  # noqa: E402

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
TRPCAGE_CONFIG = FIXTURES / "trpcage-cgschnet.yaml"
TRPCAGE_BEADS = FIXTURES / "2JOF_5B-CG.pdb"
TRPCAGE_RAW = Path("trp-cage") / "CGSchNet_300K_2" / "_mlcg_raw"
N_REFERENCE_FRAMES = 8


@pytest.fixture(autouse=True)
def _float64_default():
    """Run every test in float64, then restore the default dtype."""
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(previous)


@pytest.fixture
def potential() -> CGSchNetPotential:
    """A 6-bead potential with no permutation and float64 terms."""
    return _six_bead_potential()


@pytest.fixture
def coords() -> Tensor:
    """Four well-separated frames of 6 beads, in nm.

    :return: A ``(4, 6, 3)`` tensor."""
    torch.manual_seed(0)
    base = torch.arange(6, dtype=torch.float64).unsqueeze(-1).repeat(1, 3) * 0.15
    return base.unsqueeze(0) + 0.02 * torch.randn(4, 6, 3, dtype=torch.float64)


@pytest.fixture
def checkpoint_dir(tmp_path: Path) -> Path:
    """A directory holding ``model.pt``, ``configs.pt`` (two configurations) and ``cg.pdb`` of the fake system."""
    _write_checkpoint(tmp_path)
    return tmp_path


@pytest.fixture(scope="module")
def trpcage(data_root: Path) -> SimpleNamespace:
    """The real trp-cage checkpoint and mlcg's own simulation output, or a skip without mlcg or the data.

    :return: ``build(**kwargs)`` makes a potential in the model's bead order; ``coords_ang`` are the
        first frames ``(F, N, 3)`` in Angstrom, ``energy`` their energies in kJ/mol and ``forces`` their
        forces in kJ/mol/nm, all as mlcg's ``LangevinSimulation`` wrote them."""
    pytest.importorskip("mlcg", reason="requires the 'cgschnet-potentials' extra")
    import mdtraj as md

    from md_simulations.torch_potentials import build_potential

    raw = data_root / TRPCAGE_RAW
    for path in (raw, TRPCAGE_BEADS, TRPCAGE_CONFIG):
        if not path.exists():
            pytest.skip(f"{path} not present (the data root is not part of the repo)")
    topology = md.load_topology(str(TRPCAGE_BEADS))
    frames = slice(0, N_REFERENCE_FRAMES)
    return SimpleNamespace(
        build=lambda **kwargs: build_potential(
            topology, TRPCAGE_CONFIG, data_root=data_root, **kwargs
        ),
        coords_ang=np.load(raw / "sim_coords_0000.npy")[0, frames],
        energy=np.load(raw / "sim_potential_0000.npy")[0, frames] * KCALMOL_TO_KJMOL,
        forces=np.load(raw / "sim_forces_0000.npy")[0, frames] * KCALMOL_TO_KJMOL * NM_TO_ANG,
    )
