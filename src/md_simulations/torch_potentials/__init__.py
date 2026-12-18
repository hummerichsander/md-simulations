"""Differentiable PyTorch potentials from the configured MD force fields.

Everything is in nm / kJ.mol^-1 torch tensors; ASE-backed engines are an internal detail.
Needs the ``torch-potentials`` extra (``cgschnet-potentials`` for CGSchNet, Python 3.12)."""

from md_simulations.cgschnet.potential import CGSchNetPotential
from md_simulations.torch_potentials.batch import batched_potential_energy
from md_simulations.torch_potentials.build import (
    build_calculator,
    build_potential,
    build_potential_terms,
)
from md_simulations.torch_potentials.hydrogens import HydrogenPlacement
from md_simulations.torch_potentials.mapped import MappedPotential
from md_simulations.torch_potentials.native.potential import NativePotential
from md_simulations.torch_potentials.potential import Potential
from md_simulations.torch_potentials.protocol import PotentialLike
from md_simulations.torch_potentials.resampled import (
    ResampledBondPotential,
    build_resampled_bond_potential,
)

__all__ = [
    "CGSchNetPotential",
    "HydrogenPlacement",
    "MappedPotential",
    "NativePotential",
    "Potential",
    "PotentialLike",
    "ResampledBondPotential",
    "batched_potential_energy",
    "build_calculator",
    "build_potential",
    "build_potential_terms",
    "build_resampled_bond_potential",
]
