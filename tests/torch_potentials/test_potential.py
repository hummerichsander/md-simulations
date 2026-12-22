"""``Potential``: the torch + mdtraj frontend, tested against the EMT backend.

EMT is a fast, dependency-light ASE calculator, ideal for validating single-frame gradients, frame
batching and the periodic box without needing OpenMM."""

import mdtraj as md
import numpy as np
import pytest
import torch
from ase.build import bulk
from ase.calculators.emt import EMT

from md_simulations.torch_potentials import Potential

from .traj_util import make_traj

EV_IN_KJMOL = 96.4853


def test_potential_binds_its_topology_and_atom_count(cu_traj: md.Trajectory) -> None:
    """The potential reports the topology and size it was built with."""
    pot = Potential(cu_traj.topology, EMT())

    assert pot.topology is cu_traj.topology
    assert pot.n_atoms == cu_traj.n_atoms == len(pot.atoms)


def test_gradcheck_single_frame(cu_traj: md.Trajectory) -> None:
    """``gradcheck`` validates the whole frontend (sign, units, chain rule)."""
    pot = Potential(cu_traj.topology, EMT())
    x = torch.tensor(cu_traj.xyz[0], dtype=torch.float64, requires_grad=True)

    assert torch.autograd.gradcheck(pot, (x,), atol=1e-5)


def test_batched_energies_and_gradients_equal_per_frame(cu_traj: md.Trajectory) -> None:
    """A ``(F, N, 3)`` batch returns ``(F,)`` and routes each frame's force into ``X.grad``."""
    pot = Potential(cu_traj.topology, EMT())
    X = torch.tensor(cu_traj.xyz, dtype=torch.float64, requires_grad=True)

    E = pot(X)
    E.sum().backward()

    assert E.shape == (cu_traj.n_frames,)
    for f in range(cu_traj.n_frames):
        xf = torch.tensor(cu_traj.xyz[f], dtype=torch.float64, requires_grad=True)
        ef = pot(xf)
        ef.backward()
        np.testing.assert_allclose(E[f].item(), ef.item(), atol=1e-8)
        np.testing.assert_allclose(X.grad[f].numpy(), xf.grad.numpy(), atol=1e-8)


def test_unitcell_lengths_match_periodic_reference() -> None:
    """A periodic energy via ``unitcell_lengths`` matches a periodic ASE reference."""
    ref = bulk("Cu", "fcc", a=3.6, cubic=True)
    ref.rattle(stdev=0.05, seed=1)
    ref.calc = EMT()
    e_ref = ref.get_potential_energy() * EV_IN_KJMOL
    xyz_nm = ref.get_positions() / 10.0
    pot = Potential(make_traj(["Cu"] * len(ref), xyz_nm).topology, EMT())
    x = torch.tensor(xyz_nm, dtype=torch.float64)
    lengths = torch.tensor(np.diag(np.asarray(ref.get_cell())) / 10.0)

    assert np.isclose(pot(x, unitcell_lengths=lengths).item(), e_ref, rtol=1e-6)
    assert not np.isclose(pot(x).item(), e_ref, rtol=1e-6)


def test_one_box_is_broadcast_over_a_batch(cu_traj: md.Trajectory) -> None:
    """A ``(3,)`` box equals the same box repeated as ``(F, 3)``, one row per frame."""
    pot = Potential(cu_traj.topology, EMT())
    X = torch.tensor(cu_traj.xyz, dtype=torch.float64)
    lengths = torch.tensor([0.9, 0.9, 0.9])

    single = pot(X, unitcell_lengths=lengths)
    repeated = pot(X, unitcell_lengths=lengths.expand(cu_traj.n_frames, 3))

    np.testing.assert_allclose(single.numpy(), repeated.numpy())


def test_a_box_given_once_does_not_stay_on_the_next_call(cu_traj: md.Trajectory) -> None:
    """The box is per call: a call without one is non-periodic again."""
    pot = Potential(cu_traj.topology, EMT())
    x = torch.tensor(cu_traj.xyz[0], dtype=torch.float64)
    free = pot(x).item()

    pot(x, unitcell_lengths=torch.tensor([0.4, 0.4, 0.4]))

    assert pot(x).item() == free


def test_float32_positions_give_a_float32_energy(cu_traj: md.Trajectory) -> None:
    """float32 positions give a float32 energy and finite gradients."""
    pot = Potential(cu_traj.topology, EMT())
    x = torch.tensor(cu_traj.xyz[0], dtype=torch.float32, requires_grad=True)

    energy = pot(x)
    energy.backward()

    assert energy.dtype == torch.float32
    assert torch.isfinite(x.grad).all()


def test_positions_of_the_wrong_rank_raise(cu_traj: md.Trajectory) -> None:
    """Positions that are neither ``(N, 3)`` nor ``(F, N, 3)`` raise ``ValueError``."""
    pot = Potential(cu_traj.topology, EMT())

    with pytest.raises(ValueError, match="positions must be"):
        pot(torch.zeros(3))
