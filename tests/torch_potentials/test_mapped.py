"""``MappedPotential``: a potential of the heavy atoms, hydrogens placed on the way in.

The inner full-atom potential is a ``NativePotential`` of the ala2 fixture system, wrapped by hand;
the ASE inner one comes from ``build_potential``. Forces are checked against central differences."""

import mdtraj as md
import numpy as np
import pytest
import torch
from torch.testing import assert_close

from md_simulations.torch_potentials import (
    HydrogenPlacement,
    MappedPotential,
    NativePotential,
    Potential,
    build_potential,
)
from md_simulations.torch_potentials.native import system_spec

STEP = 1e-6
FORCE_TOL = {"rtol": 1e-4, "atol": 1e-2}


@pytest.fixture
def ala2(fixture_systems) -> tuple[MappedPotential, torch.Tensor, np.ndarray]:
    """The mapped ala2 potential, the heavy-atom positions of its first conformer and the full ones."""
    fixture = fixture_systems["ala2-amber14-vac"]
    inner = NativePotential(system_spec(fixture.system), md.Topology.from_openmm(fixture.topology))
    pot = MappedPotential(inner, HydrogenPlacement.from_system(fixture.system, fixture.topology))
    heavy = torch.tensor(fixture.conformers[0][pot.input_atoms.numpy()])
    return pot, heavy, fixture.conformers[0]


def _central_difference_forces(pot, x: torch.Tensor) -> torch.Tensor:
    """``-dE/dx`` of ``pot`` at ``x`` by one batched central difference per coordinate."""
    n = x.numel()
    shifts = STEP * torch.eye(n).reshape(n, *x.shape)
    return -((pot(x + shifts) - pot(x - shifts)) / (2 * STEP)).reshape(x.shape)


def test_mapped_potential_reports_the_heavy_atoms(ala2) -> None:
    """``n_atoms``, ``topology`` and ``input_atoms`` are the heavy atoms of the full topology, in its order."""
    pot, _, _ = ala2
    full = pot.full_topology
    heavy = [i for i, a in enumerate(full.atoms) if a.element.symbol != "H"]

    assert pot.input_atoms.tolist() == heavy
    assert pot.n_atoms == len(heavy) < full.n_atoms
    assert full is pot.inner.topology
    assert [a.name for a in pot.topology.atoms] == [full.atom(i).name for i in heavy]


def test_energy_equals_the_inner_potentials_at_the_placed_positions(ala2) -> None:
    """``pot(x) == inner(pot.place(x))`` for one frame and a batch, and ``place`` keeps ``x`` as the heavy rows."""
    pot, heavy, _ = ala2
    batch = heavy.repeat(3, 1, 1) + 0.002 * torch.randn(3, *heavy.shape)

    placed = pot.place(batch)

    assert placed.shape == (3, pot.full_topology.n_atoms, 3)
    assert torch.equal(placed[:, pot.input_atoms], batch)
    assert_close(pot(batch), pot.inner(placed), rtol=0, atol=1e-10)
    assert pot(batch[0]).shape == ()
    assert pot.place(batch[0]).shape == placed.shape[1:]


def test_forces_are_the_chain_rule_through_the_placement(ala2) -> None:
    """``forces`` match a central difference of ``pot`` per heavy coordinate, and the Hessian-vector product a difference of gradients."""
    pot, x, _ = ala2
    forces = pot.forces(x)

    assert forces.shape == x.shape
    assert_close(forces, _central_difference_forces(pot, x), **FORCE_TOL)

    direction = torch.tensor(np.random.default_rng(1).normal(size=x.shape))

    def gradient(point: torch.Tensor, graph: bool = False) -> torch.Tensor:
        (g,) = torch.autograd.grad(pot(point).sum(), point, create_graph=graph)
        return g

    point = x.clone().requires_grad_(True)
    (hvp,) = torch.autograd.grad(gradient(point, graph=True), point, grad_outputs=direction)
    difference = (
        gradient((x + STEP * direction).requires_grad_(True))
        - gradient((x - STEP * direction).requires_grad_(True))
    ) / (2 * STEP)
    assert_close(hvp, difference, **FORCE_TOL)
    assert hvp.abs().max() > 1.0


def test_an_ase_inner_potential_gives_the_native_heavy_atom_forces(
    ala2, ala2_built, ala2_config, fixtures_dir
) -> None:
    """On the ASE route the forces are the vector-Jacobian product of the full-atom forces, equal to the native ones."""
    top, positions = ala2_built
    config = ala2_config()
    ase = build_potential(
        top, config, fixtures_dir, hydrogens="virtual", backend="ase", platform="Reference"
    )
    native = build_potential(top, config, fixtures_dir, hydrogens="virtual", backend="native")
    x = torch.tensor(positions[ase.input_atoms.numpy()])

    assert isinstance(ase.inner, Potential) and isinstance(native.inner, NativePotential)
    assert_close(ase.forces(x), native.forces(x), rtol=1e-6, atol=1e-5)
    assert_close(ase(x), native(x), rtol=0, atol=1e-6)


def test_energy_terms_sum_to_the_energy_and_to_moves_the_inner_potential(ala2) -> None:
    """The per-force energies of the placed positions sum to ``pot(x)``; ``to`` returns the potential and casts ``inner``."""
    pot, x, _ = ala2

    terms = pot.energy_terms(x)

    assert_close(sum(terms.values()), pot(x), rtol=0, atol=1e-8)
    assert pot.to(device="cpu", dtype=torch.float64) is pot
    assert pot.inner._dtype == torch.float64


def test_malformed_positions_raise(ala2) -> None:
    """Positions of the wrong rank, or the full-atom ones instead of the heavy atoms, raise ``ValueError``."""
    pot, x, full = ala2

    with pytest.raises(ValueError, match="positions must be"):
        pot(x[:, 0])
    with pytest.raises(ValueError, match="heavy atoms"):
        pot(torch.tensor(full))


def test_mismatched_parts_and_missing_terms_raise(ala2, fixture_systems) -> None:
    """A placement of another system raises ``ValueError``; ``energy_terms`` over an ASE potential raises ``TypeError``."""
    pot, x, _ = ala2
    villin = fixture_systems["villin-amber14-vac"]
    other = HydrogenPlacement.from_system(villin.system, villin.topology)

    with pytest.raises(ValueError, match="atoms"):
        MappedPotential(pot.inner, other)

    class _NoTerms:
        n_atoms = pot.inner.n_atoms
        topology = pot.inner.topology

    with pytest.raises(TypeError, match="energy_terms"):
        MappedPotential(_NoTerms(), pot.placement).energy_terms(x)
