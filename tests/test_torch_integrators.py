"""``LangevinBAOAB`` reproduces the split-flows chain and routes its forces as documented."""

import pytest

torch = pytest.importorskip("torch")

from md_simulations.core.torch_integrators import LangevinBAOAB  # noqa: E402
from md_simulations.units import R_KJMOL  # noqa: E402

from .core.langevin_reference import LangevinBAOAB as ReferenceLangevin  # noqa: E402

K = 500.0


def _well(x):
    """A harmonic well of stiffness ``K`` per coordinate, ``(B,)`` energies."""
    return 0.5 * K * (x**2).flatten(1).sum(-1)


class _WithForces:
    """A potential that has its own ``forces`` and counts the calls, ``__call__`` unusable."""

    def __init__(self):
        self.calls = 0

    def __call__(self, x):
        raise AssertionError("forces() must not fall back to __call__")

    def forces(self, x):
        """Return ``-K x`` and count the call."""
        self.calls += 1
        return -K * x


def _chain(cls, potential, dtype, seed=0, batch=8, steps=0):
    """Seed, place a chain at small random positions and advance it ``steps`` steps."""
    torch.manual_seed(seed)
    masses = torch.linspace(10.0, 14.0, 5, dtype=dtype)
    chain = cls(potential, masses, temperature=300.0, timestep=0.001, friction=10.0)
    chain.set_positions(0.05 * torch.randn(batch, 5, 3, dtype=dtype))
    chain.step(steps)
    return chain


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_reproduces_the_split_flows_chain(dtype):
    """One seed gives the reference's positions and velocities (bitwise in float32)."""
    ours = _chain(LangevinBAOAB, _well, dtype, steps=50)
    ref = _chain(ReferenceLangevin, _well, dtype, steps=50)
    for a, b in ((ours.positions, ref.positions), (ours.velocities, ref.velocities)):
        if dtype is torch.float32:
            assert torch.equal(a, b)
        else:
            assert torch.allclose(a, b, rtol=0.0, atol=1e-10)


def test_steps_under_no_grad():
    """A potential whose ``forces`` differentiates internally still works inside ``no_grad``."""

    class Autograd:
        def forces(self, x):
            """Differentiate the well, which needs grad mode on."""
            x = x.detach().requires_grad_(True)
            (g,) = torch.autograd.grad(_well(x).sum(), x)
            return -g

    with torch.no_grad():
        chain = _chain(LangevinBAOAB, Autograd(), torch.float32, steps=3)
        autograd_route = _chain(LangevinBAOAB, _well, torch.float32, steps=3)
    assert torch.allclose(chain.positions, autograd_route.positions)


def test_set_positions_discards_the_cached_force():
    """After ``set_positions`` the next step starts from the force at the new positions."""
    masses = torch.linspace(10.0, 14.0, 5, dtype=torch.float64)
    kwargs = {"temperature": 300.0, "timestep": 0.001, "friction": 10.0}
    used = _chain(LangevinBAOAB, _WithForces(), torch.float64, steps=2)
    moved = torch.full((8, 5, 3), 0.3, dtype=torch.float64)
    used.set_positions(moved, randomize_velocities=False)
    velocities = used.velocities.clone()

    fresh = LangevinBAOAB(_WithForces(), masses, **kwargs)
    fresh.set_positions(moved)
    fresh._velocities = velocities.clone()

    torch.manual_seed(7)
    used.step(1)
    torch.manual_seed(7)
    fresh.step(1)
    assert torch.equal(used.positions, fresh.positions)
    assert torch.equal(used.velocities, fresh.velocities)


def test_state_is_detached():
    """Forces that carry a graph never reach the state, so memory stays flat."""

    class Graphy:
        def forces(self, x):
            """Return a force that is still attached to a graph."""
            return -K * x.detach().requires_grad_(True) * 1.0

    chain = _chain(LangevinBAOAB, Graphy(), torch.float32, steps=5)
    for tensor in (chain.positions, chain.velocities, chain._forces):
        assert not tensor.requires_grad and tensor.grad_fn is None


def test_force_routes_agree():
    """A potential's own ``forces`` is called, and gives the chain the autograd route gives."""
    own = _WithForces()
    a = _chain(LangevinBAOAB, own, torch.float64, steps=20)
    b = _chain(LangevinBAOAB, _well, torch.float64, steps=20)
    assert own.calls == 21
    assert torch.allclose(a.positions, b.positions, rtol=0.0, atol=1e-10)


def test_state_is_required():
    """Positions and velocities raise until ``set_positions`` has placed the chain."""
    chain = LangevinBAOAB(_well, torch.ones(2), temperature=300.0, timestep=0.001, friction=1.0)
    with pytest.raises(RuntimeError, match="no state yet"):
        _ = chain.positions
    with pytest.raises(RuntimeError, match="no state yet"):
        _ = chain.velocities


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_samples_a_harmonic_well(dtype):
    """The stationary width on a quadratic well is ``sqrt(kT / k)``, within 10 %."""
    torch.manual_seed(0)
    chain = LangevinBAOAB(
        _well,
        torch.full((2,), 12.0, dtype=dtype),
        temperature=300.0,
        timestep=0.001,
        friction=10.0,
    )
    chain.set_positions(torch.zeros(256, 2, 3, dtype=dtype))
    chain.step(800)
    expected = (R_KJMOL * 300.0 / K) ** 0.5
    assert chain.positions.std().item() == pytest.approx(expected, rel=0.1)
