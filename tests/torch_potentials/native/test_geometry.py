"""``geometry``: distances, angles and dihedrals of points, and the gather every kernel goes through."""

import math

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from md_simulations.torch_potentials.native.geometry import angle, dihedral, norm, take


class _Recorder(TorchDispatchMode):
    """Collects the name of every aten op dispatched while it is active."""

    def __init__(self) -> None:
        super().__init__()
        self.ops: set[str] = set()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.ops.add(func.overloadpacket.__name__)
        return func(*args, **(kwargs or {}))


def test_norm_is_the_euclidean_length_with_a_zero_gradient_at_the_origin() -> None:
    """``norm`` of a 3-4-0 vector is 5, and at the zero vector the value and its gradient are 0, not NaN."""
    v = torch.tensor([[3.0, 4.0, 0.0], [0.0, 0.0, 0.0]], dtype=torch.float64, requires_grad=True)
    out = norm(v)
    assert out.tolist() == [5.0, 0.0]
    (g,) = torch.autograd.grad(out.sum(), v)
    torch.testing.assert_close(g[0], torch.tensor([0.6, 0.8, 0.0], dtype=torch.float64))
    assert torch.equal(g[1], torch.zeros(3, dtype=torch.float64))


def test_angle_matches_hand_values_from_parallel_to_antiparallel() -> None:
    """The angle between axes, a diagonal, parallel and antiparallel vectors is 90, 45, 0 and 180 degrees."""
    a = torch.tensor([[1.0, 0, 0]] * 4, dtype=torch.float64)
    b = torch.tensor([[0.0, 1, 0], [1.0, 1, 0], [2.0, 0, 0], [-1.0, 0, 0]], dtype=torch.float64)
    expected = torch.tensor([math.pi / 2, math.pi / 4, 0.0, math.pi], dtype=torch.float64)
    torch.testing.assert_close(angle(a, b), expected, rtol=0, atol=1e-12)


def test_dihedral_has_openmms_sign_convention() -> None:
    """The signed dihedral of random quadruples equals the ``theta`` OpenMM's torsion force evaluates."""
    openmm = pytest.importorskip("openmm", reason="requires the 'simulate' extra")
    pos = torch.randn(4, 3, generator=torch.Generator().manual_seed(2), dtype=torch.float64)
    system = openmm.System()
    for _ in range(4):
        system.addParticle(1.0)
    force = openmm.CustomTorsionForce("theta")
    force.addTorsion(0, 1, 2, 3, [])
    system.addForce(force)
    context = openmm.Context(
        system, openmm.VerletIntegrator(0.001), openmm.Platform.getPlatformByName("Reference")
    )
    context.setPositions(pos.numpy())
    reference = (
        context.getState(getEnergy=True)
        .getPotentialEnergy()
        .value_in_unit(openmm.unit.kilojoule_per_mole)
    )

    atoms = torch.tensor([[0], [1], [2], [3]])
    assert dihedral(pos, atoms).item() == pytest.approx(reference, abs=1e-9)
    mirrored = pos * torch.tensor([1.0, 1.0, -1.0], dtype=torch.float64)
    assert dihedral(mirrored, atoms).item() == pytest.approx(-reference, abs=1e-9)


def test_take_matches_index_select_forward_and_backward() -> None:
    """``take`` equals advanced indexing for 1-D and ``(k, M)`` indices and records ``index_select``/``index_add``, never ``index_put``."""
    x = torch.randn(7, 3, dtype=torch.float64, requires_grad=True)
    for index in (torch.tensor([3, 0, 3, 6]), torch.tensor([[0, 1, 2], [6, 6, 3]])):
        out = take(x, index)
        torch.testing.assert_close(out, x[index], rtol=0, atol=0)
        assert out.shape == (*index.shape, 3)

    with _Recorder() as recorder:
        (g,) = torch.autograd.grad(take(x, index).sum(), x)
    assert "index_select" in recorder.ops and "index_add" in recorder.ops
    assert not {"index_put", "index"} & recorder.ops
    expected = torch.zeros_like(x).index_add(0, index.reshape(-1), torch.ones(6, 3).double())
    torch.testing.assert_close(g, expected)
