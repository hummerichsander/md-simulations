"""Differentiable PyTorch potentials from the configured MD force fields.

Everything is in nm / kJ.mol^-1 torch tensors; ASE-backed engines are an internal detail.
Needs the ``torch-potentials`` extra (``cgschnet-potentials`` for CGSchNet, Python 3.12)."""

from md_simulations.torch_potentials.batch import batched_potential_energy
from md_simulations.torch_potentials.build import (
    build_calculator,
    build_potential,
    build_potential_terms,
)
from md_simulations.torch_potentials.potential import Potential
from md_simulations.torch_potentials.protocol import PotentialLike
from md_simulations.torch_potentials.resampled import (
    ResampledBondPotential,
    build_resampled_bond_potential,
)


def __getattr__(name: str):
    """Resolve ``CGSchNetPotential`` on first use.

    ``cgschnet.potential`` imports ``torch_potentials.bridge``, so an eager import here would be circular
    whenever ``md_simulations.cgschnet.potential`` is imported first."""
    if name == "CGSchNetPotential":
        from md_simulations.cgschnet.potential import CGSchNetPotential

        return CGSchNetPotential
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "CGSchNetPotential",
    "Potential",
    "PotentialLike",
    "ResampledBondPotential",
    "batched_potential_energy",
    "build_calculator",
    "build_potential",
    "build_potential_terms",
    "build_resampled_bond_potential",
]
