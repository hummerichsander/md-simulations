"""``PotentialLike``: the structural contract every torch potential of the package satisfies."""

import inspect

import mdtraj as md
import pytest
import torch
from torch import Tensor

from md_simulations.torch_potentials import (
    CGSchNetPotential,
    HydrogenPlacement,
    MappedPotential,
    NativePotential,
    Potential,
    PotentialLike,
)
from md_simulations.torch_potentials.native import system_spec

from ..cgschnet.fakes import _six_bead_potential
from .traj_util import make_traj


class _Minimal:
    """The smallest object that is a potential: a size, a topology and a call."""

    n_atoms = 2
    topology = make_traj(["Cu", "Cu"], [[0.0, 0.0, 0.0], [0.2, 0.0, 0.0]]).topology

    def __call__(
        self,
        positions: Tensor,
        unitcell_lengths: Tensor | None = None,
        unitcell_angles: Tensor | None = None,
    ) -> Tensor:
        """A harmonic spring between the two atoms."""
        return (positions[..., 1, :] - positions[..., 0, :]).pow(2).sum(-1)


class _WithoutTopology:
    """A callable with a size and no topology."""

    n_atoms = 2

    def __call__(self, positions: Tensor) -> Tensor:
        """The sum of the positions."""
        return positions.sum()


@pytest.fixture
def every_potential(fixture_systems) -> list:
    """One instance of each potential class of the package, over small systems.

    :return: ``Potential``, ``NativePotential``, ``MappedPotential`` and ``CGSchNetPotential``."""
    from ase.calculators.emt import EMT

    cu = make_traj(["Cu", "Cu"], [[0.0, 0.0, 0.0], [0.25, 0.0, 0.0]])
    ala2 = fixture_systems["ala2-amber14-vac"]
    native = NativePotential(system_spec(ala2.system), md.Topology.from_openmm(ala2.topology))
    placement = HydrogenPlacement.from_system(ala2.system, ala2.topology)
    return [
        Potential(cu.topology, EMT()),
        native,
        MappedPotential(native, placement),
        _six_bead_potential(),
    ]


def test_a_minimal_potential_satisfies_the_protocol() -> None:
    """An object with ``n_atoms``, ``topology`` and a ``__call__`` is a ``PotentialLike``."""
    pot = _Minimal()

    assert isinstance(pot, PotentialLike)
    assert pot(torch.zeros(2, 3)).shape == ()


def test_an_object_missing_a_member_is_not_a_potential() -> None:
    """The protocol is structural: dropping ``topology`` is enough to fail it."""
    assert not isinstance(_WithoutTopology(), PotentialLike)


def test_every_potential_of_the_package_satisfies_the_protocol(every_potential: list) -> None:
    """``Potential``, ``NativePotential``, ``MappedPotential`` and ``CGSchNetPotential`` are all ``PotentialLike``."""
    classes = [Potential, NativePotential, MappedPotential, CGSchNetPotential]

    assert [type(pot) for pot in every_potential] == classes
    assert all(isinstance(pot, PotentialLike) for pot in every_potential)


def test_every_potential_is_called_with_the_protocols_arguments(every_potential: list) -> None:
    """``isinstance`` ignores signatures, so the call arguments are compared with the protocol's."""
    expected = list(inspect.signature(PotentialLike.__call__).parameters)

    for pot in every_potential:
        assert list(inspect.signature(type(pot).__call__).parameters) == expected, type(pot)
