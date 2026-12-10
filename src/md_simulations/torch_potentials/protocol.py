"""The structural contract every torch potential in this package satisfies.

:class:`Potential` and ``CGSchNetPotential`` share no base class but are interchangeable to a caller;
:class:`PotentialLike` names that contract. It imports nothing but ``typing`` so ``build.py`` can
import it on a core install without torch."""

from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from torch import Tensor


@runtime_checkable
class PotentialLike(Protocol):
    """A differentiable potential energy bound to a fixed system (nm in, kJ/mol out)."""

    @property
    def n_atoms(self) -> int:
        """Number of atoms (or coarse-grained beads) in the bound system."""
        ...

    @property
    def topology(self) -> "mdtraj.Topology":  # noqa: F821
        """The bound mdtraj ``Topology``."""
        ...

    def __call__(
        self,
        positions: "Tensor",
        unitcell_lengths: "Tensor | None" = None,
        unitcell_angles: "Tensor | None" = None,
    ) -> "Tensor":
        """Return the differentiable potential energy at ``positions``.

        :param positions: ``(N, 3)`` (one frame) or ``(F, N, 3)`` (a batch) in nanometre.
        :param unitcell_lengths: Box edge lengths in nm, or ``None`` for a non-periodic system.
        :param unitcell_angles: Box angles in degrees, or ``None`` for orthorhombic.
        :return: Scalar energy in kJ/mol for ``(N, 3)`` input, else ``(F,)``."""
        ...
