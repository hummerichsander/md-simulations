"""Engine-agnostic differentiable bridge from an ASE ``Calculator`` to PyTorch.

Never references a specific engine: it only calls ``atoms.get_potential_energy()`` and
``atoms.get_forces()``. The public torch API is nm / kJ/mol / kJ/mol/nm; ASE calculators report
eV/A, so the conversion lives here, at the single torch boundary, identical for every backend."""

from typing import Any

import ase.units as u
import numpy as np
import torch
from ase import Atoms
from torch import Tensor

# 1 nm expressed in A (== 10.0). ASE positions are in A, the torch API in nm.
NM_TO_ANG: float = u.nm
# 1 eV expressed in kJ/mol (~= 96.485). u.kJ / u.mol is 1 kJ/mol in ASE's eV.
EV_TO_KJMOL: float = 1.0 / (u.kJ / u.mol)
# eV/A force -> kJ/mol/nm: convert the energy (*EV_TO_KJMOL) and the inverse
# length (per-A -> per-nm multiplies by A-per-nm == NM_TO_ANG).
FORCE_EV_ANG_TO_KJMOL_NM: float = EV_TO_KJMOL * NM_TO_ANG
# 1 kcal/mol in kJ/mol. Not an ASE unit: mlcg-family models are native kcal/mol + A
# rather than eV + A. Kept here so every conversion factor in the package has one
# home, even though the native-torch potentials apply it at their own boundary (as an
# autograd op, so their force conversion is derived rather than hand-written).
KCALMOL_TO_KJMOL: float = 4.184


class EnergyFn(torch.autograd.Function):
    """Differentiable potential energy of an ASE ``Atoms`` object.

    ``forward`` pushes torch positions (nm) into the ``Atoms`` object, computes energy and forces and
    caches the forces; ``backward`` builds the position gradient from them. Only positions are
    differentiable, and only to first order (no Hessians, no double-backward)."""

    @staticmethod
    def forward(ctx: Any, positions: Tensor, atoms: Atoms) -> Tensor:
        """Compute the potential energy for ``positions``.

        :return: Scalar potential energy in kJ/mol, differentiable w.r.t. positions."""
        device, dtype = positions.device, positions.dtype

        # nm -> A at the boundary; set_positions triggers a recompute.
        atoms.set_positions(positions.detach().cpu().numpy() * NM_TO_ANG)
        energy = atoms.get_potential_energy() * EV_TO_KJMOL  # eV -> kJ/mol
        forces = atoms.get_forces() * FORCE_EV_ANG_TO_KJMOL_NM  # eV/A -> kJ/mol/nm

        ctx.save_for_backward(torch.as_tensor(forces, device=device, dtype=dtype))
        return torch.as_tensor(energy, device=device, dtype=dtype)

    @staticmethod
    def backward(ctx: Any, grad_output: Tensor) -> tuple[Tensor | None, None]:
        """Propagate the upstream gradient into the position gradient.

        Since ``F = -dE/dx``, ``dL/dx = -grad_output * F`` (kJ/mol, nm throughout).

            :return: Gradient w.r.t. each ``forward`` input, in order; ``None`` for the
            non-differentiable ``atoms`` argument."""
        (forces,) = ctx.saved_tensors
        grad_positions = -grad_output * forces  # dL/dx = dL/dE * (-F)
        return grad_positions, None  # None: `atoms` is not differentiable


def potential_energy(positions: Tensor, atoms: Atoms) -> Tensor:
    """Return the differentiable potential energy of ``atoms`` at ``positions``.

    :param positions: ``(N, 3)`` atomic positions in nanometre. Set
        ``requires_grad=True`` to obtain forces via ``energy.backward()``.
    :return: Scalar potential energy in kJ/mol, differentiable w.r.t. ``positions``."""
    return EnergyFn.apply(positions, atoms)


def positions_to_nm(atoms: Atoms) -> np.ndarray:
    """Return an ``Atoms`` object's positions in nanometre (ASE stores them in A), shape ``(N, 3)``."""
    return atoms.get_positions() / NM_TO_ANG
