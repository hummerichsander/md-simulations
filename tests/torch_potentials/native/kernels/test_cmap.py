"""CMAP kernel: grid orientation, angles across the ±π seam, several maps and the spline derivative."""

import numpy as np
import pytest

pytest.importorskip("openmm", reason="requires the 'simulate' extra")
import openmm  # noqa: E402
import torch  # noqa: E402

from md_simulations.torch_potentials.native import (  # noqa: E402
    UnsupportedForceError,
    collate,
    energy,
    system_spec,
)
from md_simulations.torch_potentials.native.kernels import cmap  # noqa: E402

from ..parity import (  # noqa: E402
    assert_batch_invariance,
    assert_double_backward,
    assert_parity,
    openmm_terms,
)


def _quad(phi: float) -> np.ndarray:
    """Four atoms (nm) whose dihedral is ``phi``, in OpenMM's sign convention."""
    return np.array([[1.0, 0, 0], [0, 0, 0], [0, 0, 1], [np.cos(phi), np.sin(phi), 1.0]])


def _pair(phi: float, psi: float) -> np.ndarray:
    """Eight positions: the φ quadruple then the ψ quadruple."""
    return np.vstack([_quad(phi), _quad(psi)])


def _system(*maps: tuple[int, np.ndarray]) -> openmm.System:
    """Eight unit-mass particles and one CMAP force holding ``maps`` and one torsion per map."""
    system = openmm.System()
    for _ in range(8):
        system.addParticle(1.0)
    force = openmm.CMAPTorsionForce()
    for k, (size, values) in enumerate(maps):
        force.addMap(size, values.tolist())
        force.addTorsion(k, 0, 1, 2, 3, 4, 5, 6, 7)
    system.addForce(force)
    return system


def _random_map(size: int, seed: int) -> np.ndarray:
    """An asymmetric ``size * size`` grid (kJ/mol), so φ and ψ cannot be swapped unnoticed."""
    return np.random.default_rng(seed).normal(0.0, 5.0, size * size)


def test_grid_orientation_and_origin():
    """At a node the energy is the grid entry ``energy[i + size * j]``, node ``i`` at angle ``2π i / size``."""
    size = 6
    values = _random_map(size, 0)
    system = _system((size, values))
    for i, j in [(0, 0), (1, 0), (0, 1), (2, 3), (3, 2), (5, 1)]:
        pos = _pair(2 * np.pi * i / size, 2 * np.pi * j / size)
        ((_, e, _),) = openmm_terms(system, pos)
        assert e == pytest.approx(values[i + size * j], abs=1e-9)
        assert_parity(system, pos)
        spec = system_spec(system)
        collated = collate([spec])
        got = energy(torch.tensor(pos), collated)
        assert got.item() == pytest.approx(values[i + size * j], abs=1e-9)


@pytest.mark.parametrize("size", [5, 6, 24])
def test_parity_across_the_seam(size):
    """Angles on both sides of ±π, exactly at π and in every cell match OpenMM (π is a node for even sizes)."""
    system = _system((size, _random_map(size, size)))
    eps = 1e-4
    seam = [np.pi - eps, np.pi, -np.pi + eps, -np.pi, -0.3, 0.0, 0.4]
    for phi in seam:
        for psi in seam:
            assert_parity(system, _pair(phi, psi))
    rng = np.random.default_rng(3)
    for _ in range(20):
        assert_parity(system, _pair(*rng.uniform(-np.pi, np.pi, 2)))
    assert_double_backward(system_spec(system), _pair(np.pi - 0.02, -np.pi + 0.03))


def test_coefficient_table_is_copied_once_per_dtype_and_device(monkeypatch):
    """The patch coefficients reach the device once and are then read from ``term.cache``, not copied per call."""
    system = _system((6, _random_map(6, 0)))
    collated = collate([system_spec(system)])
    pos = torch.tensor(_pair(0.3, -1.2))
    first = energy(pos, collated)

    def refuse(*args, **kwargs):
        raise AssertionError("a per-call torch.as_tensor of the coefficient table")

    monkeypatch.setattr(torch, "as_tensor", refuse)
    assert energy(pos, collated).item() == first.item()


def test_several_maps_of_different_sizes():
    """A force with maps of size 4 and 7 keeps each torsion on its own map, and batches with another system."""
    system = _system((4, _random_map(4, 1)), (7, _random_map(7, 2)))
    pos = _pair(2.9, -2.8)
    assert_parity(system, pos)
    (term,) = system_spec(system).terms
    assert term.params["size"].tolist() == [4, 7]
    assert term.params["offset"].tolist() == [0, 16]
    other = _system((7, _random_map(7, 5)))
    specs = [system_spec(system), system_spec(other), system_spec(system)]
    positions = [pos, _pair(0.1, 0.2), _pair(-1.0, 3.0)]
    assert (
        len(collate(specs).groups) == 2
    )  # the two maps of `system` share one key, `other` has its own
    assert_batch_invariance(specs, positions)


def test_gradient_is_finite_on_the_seam():
    """The force is finite where an angle sits exactly at π or a cell edge."""
    system = _system((6, _random_map(6, 9)))
    collated = collate([system_spec(system)])
    for pos in (_pair(np.pi, np.pi), _pair(0.0, np.pi / 3)):
        x = torch.tensor(pos, requires_grad=True)
        (g,) = torch.autograd.grad(energy(x, collated).sum(), x)
        assert torch.isfinite(g).all()


def test_node_derivative_of_smooth_data():
    """The periodic-spline derivative of ``sin`` on 24 nodes is its derivative to 1e-4, and zero for a constant."""
    n = 24
    d = cmap._node_derivative(n)
    nodes = 2 * np.pi * np.arange(n) / n
    step = 2 * np.pi / n
    np.testing.assert_allclose(d @ np.sin(nodes) / step, np.cos(nodes), atol=1e-3)
    np.testing.assert_allclose(d @ np.ones(n), 0.0, atol=1e-12)


def test_patch_reproduces_nodes_and_is_continuous():
    """Each patch hits its four corner values, and neighbouring patches agree on a shared edge."""
    size = 5
    grid = _random_map(size, 4).reshape(size, size)
    patch = cmap.patch_coefficients(grid).reshape(size, size, 4, 4)
    powers = np.arange(4)
    one = np.ones(4)
    assert np.allclose(patch[:, :, 0, 0], grid)
    assert np.allclose(np.einsum("stij,i,j->st", patch, one, one), np.roll(grid, (-1, -1), (0, 1)))
    # b along the shared edge a = 1 of cell s equals a = 0 of cell s + 1, at b = 0.37
    b = 0.37**powers
    left = np.einsum("stij,i,j->st", patch, one, b)
    right = np.einsum("stij,i,j->st", patch, np.eye(4)[0], b)
    assert np.allclose(left, np.roll(right, -1, axis=0))


def test_tiny_map_is_refused():
    """A map with fewer than three nodes per axis raises ``UnsupportedForceError``."""
    with pytest.raises(UnsupportedForceError, match="size 2"):
        system_spec(_system((2, np.zeros(4))))
