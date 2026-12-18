"""``MappedPotential``: a potential of the heavy atoms, hydrogens placed on the way in.

A generator that samples heavy atoms only still needs the all-atom energy of its samples.
``MappedPotential(inner, placement)`` is ``E(x) = inner(placement(x))``: the input is the heavy
atoms in the order of ``placement.input_atoms``, the hydrogens are placed at the force field's own
geometry (:class:`~md_simulations.torch_potentials.hydrogens.HydrogenPlacement`) and the inner
potential scores the full-atom positions. Forces on the hydrogens are carried back onto the heavy
atoms by the chain rule, since the whole map is differentiable."""

import torch
from torch import Tensor

from md_simulations.torch_potentials.hydrogens import HydrogenPlacement
from md_simulations.torch_potentials.protocol import PotentialLike


class MappedPotential:
    """A :class:`PotentialLike` over the heavy atoms of ``inner``'s full-atom system.

    The gradient is as differentiable as ``inner``: twice on the native backend, first derivatives
    only on the ASE one (there ``backward`` is a vector-Jacobian product of the full-atom forces)."""

    def __init__(self, inner: PotentialLike, placement: HydrogenPlacement) -> None:
        """Bind ``inner`` (the full-atom potential) to the ``placement`` of its hydrogens.

        :raises ValueError: If ``placement`` and ``inner`` disagree on the atom count."""
        if placement.n_atoms != inner.n_atoms:
            raise ValueError(
                f"the placement maps to {placement.n_atoms} atoms, the potential has {inner.n_atoms}"
            )
        self._inner = inner
        self._placement = placement
        self._device = placement.heavy.device
        self._topology = inner.topology.subset(placement.input_atoms.tolist())

    @property
    def inner(self) -> PotentialLike:
        """The full-atom potential that scores the placed positions."""
        return self._inner

    @property
    def placement(self) -> HydrogenPlacement:
        """The module that places the hydrogens."""
        return self._placement

    @property
    def n_atoms(self) -> int:
        """Number of heavy atoms, the input of the potential."""
        return len(self._placement.input_atoms)

    @property
    def topology(self) -> "mdtraj.Topology":  # noqa: F821
        """The mdtraj ``Topology`` of the heavy atoms (``full_topology`` without its hydrogens)."""
        return self._topology

    @property
    def full_topology(self) -> "mdtraj.Topology":  # noqa: F821
        """The mdtraj ``Topology`` of the full-atom system that ``inner`` scores."""
        return self._inner.topology

    @property
    def input_atoms(self) -> Tensor:
        """Indices of the heavy atoms in the full topology, ascending: the order of the input."""
        return self._placement.input_atoms

    def place(self, positions: Tensor) -> Tensor:
        """Full-atom positions ``(..., N, 3)`` for heavy-atom ``positions`` ``(..., N_heavy, 3)``.

        :param positions: ``(N_heavy, 3)`` or ``(F, N_heavy, 3)`` in nanometre.
        :return: Positions in the full topology's atom order; the heavy atoms are ``positions``.
        :raises ValueError: On a malformed ``positions`` shape."""
        if positions.dim() not in (2, 3):
            raise ValueError(f"positions must be (N, 3) or (F, N, 3), got {tuple(positions.shape)}")
        if positions.shape[-2:] != (self.n_atoms, 3):
            raise ValueError(
                f"positions must end in ({self.n_atoms}, 3), the heavy atoms of the topology, "
                f"got {tuple(positions.shape)}"
            )
        if positions.device != self._device:
            self._device = positions.device
            self._placement.to(self._device)
        return self._placement(positions)

    def __call__(
        self,
        positions: Tensor,
        unitcell_lengths: Tensor | None = None,
        unitcell_angles: Tensor | None = None,
    ) -> Tensor:
        """Return the differentiable potential energy of the heavy-atom ``positions``.

        :param positions: ``(N_heavy, 3)`` or ``(F, N_heavy, 3)`` in nanometre, in the order of
            :attr:`input_atoms`.
        :param unitcell_lengths: Passed to ``inner`` (the native potential accepts ``None`` only).
        :param unitcell_angles: Passed to ``inner``.
        :return: Scalar energy in kJ/mol for ``(N_heavy, 3)`` input, else ``(F,)``."""
        return self._inner(self.place(positions), unitcell_lengths, unitcell_angles)

    def forces(self, positions: Tensor) -> Tensor:
        """Return ``-dU/dx`` on the heavy atoms by a plain autograd pass through :meth:`__call__`.

        The hydrogens' forces enter through the placement's Jacobian.

        :param positions: ``(N_heavy, 3)`` or ``(F, N_heavy, 3)`` in nanometre.
        :return: Forces in kJ/mol/nm, shaped like ``positions``."""
        positions = positions.detach().requires_grad_(True)
        return -torch.autograd.grad(self(positions).sum(), positions)[0]

    def energy_terms(self, positions: Tensor, groups: int | set[int] = -1) -> dict[str, Tensor]:
        """Return the heavy-atom ``positions``' energy split by force, as ``inner.energy_terms`` does.

        The hydrogens are placed first, so each entry is differentiable with respect to ``positions``.

        :param positions: ``(N_heavy, 3)`` or ``(F, N_heavy, 3)`` in nanometre.
        :param groups: Force groups to include, as ``NativePotential.energy_terms``.
        :raises TypeError: If ``inner`` has no ``energy_terms`` (the ASE ``Potential``); build it with
            ``backend="native"``."""
        if not hasattr(self._inner, "energy_terms"):
            raise TypeError(
                f"{type(self._inner).__name__} has no energy_terms; per-term energies need "
                "backend='native'"
            )
        return self._inner.energy_terms(self.place(positions), groups)

    def to(
        self, device: str | torch.device | None = None, dtype: torch.dtype | None = None
    ) -> "MappedPotential":
        """Move the placement to ``device`` and forward ``device`` and ``dtype`` to ``inner.to``.

        The placement keeps float64 buffers and casts to the input's dtype, so ``dtype`` reaches
        only ``inner``; an ``inner`` without ``to`` (the ASE ``Potential``) is left alone."""
        if device is not None:
            self._device = torch.device(device)
            self._placement.to(self._device)
        if hasattr(self._inner, "to"):
            self._inner.to(device, dtype)
        return self
