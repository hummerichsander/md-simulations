"""``bridge``: the differentiable ASE -> torch boundary, in nm and kJ/mol.

ASE calculators report eV and A, so the unit tests compare against hand-written conversion factors
(1 eV = 96.4853 kJ/mol, 1 A = 0.1 nm) rather than the module's own constants."""

import numpy as np
import torch
from ase import Atoms

from md_simulations.torch_potentials.bridge import EnergyFn, positions_to_nm, potential_energy

EV_IN_KJMOL = 96.4853
NM_IN_ANGSTROM = 10.0


def test_positions_are_converted_from_angstrom_to_nm() -> None:
    """``positions_to_nm`` divides ASE's A by ten and keeps the ``(N, 3)`` shape."""
    atoms = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])

    np.testing.assert_allclose(positions_to_nm(atoms), [[0.0, 0.0, 0.0], [0.25, 0.0, 0.0]])


def test_gradcheck_positions(emt_cluster: Atoms) -> None:
    """``gradcheck`` validates sign, units and chain rule of the whole bridge."""
    x = torch.tensor(positions_to_nm(emt_cluster), requires_grad=True)

    assert torch.autograd.gradcheck(EnergyFn.apply, (x, emt_cluster), atol=1e-5)


def test_energy_is_the_engines_in_kjmol(emt_cluster: Atoms) -> None:
    """The torch energy is the engine's eV value times 96.4853 kJ/mol per eV."""
    x = torch.tensor(positions_to_nm(emt_cluster))

    energy = potential_energy(x, emt_cluster)

    np.testing.assert_allclose(
        energy.item(), emt_cluster.get_potential_energy() * EV_IN_KJMOL, rtol=1e-6
    )


def test_gradient_is_minus_the_engines_force_in_kjmol_per_nm(emt_cluster: Atoms) -> None:
    """``-x.grad`` is the engine's eV/A force times 96.4853 kJ/mol per eV and 10 A per nm."""
    x = torch.tensor(positions_to_nm(emt_cluster), requires_grad=True)

    potential_energy(x, emt_cluster).backward()

    forces = emt_cluster.get_forces() * EV_IN_KJMOL * NM_IN_ANGSTROM
    np.testing.assert_allclose(-x.grad.numpy(), forces, rtol=1e-6, atol=1e-6)


def test_gradient_flows_through_upstream(emt_cluster: Atoms) -> None:
    """Gradients flow into an upstream torch computation that produced coords."""
    raw = torch.tensor(positions_to_nm(emt_cluster), requires_grad=True)
    x = raw @ (torch.eye(3) + 1e-3 * torch.randn(3, 3))

    potential_energy(x, emt_cluster).backward()

    assert torch.isfinite(raw.grad).all()
    assert raw.grad.abs().sum() > 0


def test_float32_positions_give_a_float32_energy(emt_cluster: Atoms) -> None:
    """float32 positions yield a float32 energy and finite gradients."""
    x = torch.tensor(positions_to_nm(emt_cluster), dtype=torch.float32, requires_grad=True)

    energy = potential_energy(x, emt_cluster)
    energy.backward()

    assert energy.dtype == torch.float32
    assert torch.isfinite(x.grad).all()
