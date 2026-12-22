"""``NativePotential``: one compiled spec behind the ``PotentialLike`` interface."""

import importlib

import pytest

pytest.importorskip("openmm", reason="requires the 'simulate' extra")
import mdtraj as md  # noqa: E402
import torch  # noqa: E402
from torch.testing import assert_close  # noqa: E402

from md_simulations.torch_potentials import NativePotential, PotentialLike  # noqa: E402
from md_simulations.torch_potentials.native import system_spec  # noqa: E402

from .parity import ENERGY_TOL, FORCE_TOL, openmm_terms  # noqa: E402

# ``native.energy`` the function shadows the module on the package, so the module is imported by name.
energy_module = importlib.import_module("md_simulations.torch_potentials.native.energy")

MIXED_ATOL = 4e-3  # kJ/mol, float32 pair kernels against float64 (docs/potentials.md)


@pytest.fixture(scope="module")
def ala2(fixture_systems):
    """The ala2 OBC2 fixture: its mdtraj topology, spec, four conformers and OpenMM system."""
    fixture = fixture_systems["ala2-amber14-obc2"]
    return (
        md.Topology.from_openmm(fixture.topology),
        system_spec(fixture.system),
        torch.tensor(fixture.conformers),
        fixture.system,
    )


@pytest.fixture(scope="module")
def vacuum(fixture_systems):
    """The ala2 vacuum fixture, the cheapest system to compile: topology, spec and two conformers."""
    fixture = fixture_systems["ala2-amber14-vac"]
    return (
        md.Topology.from_openmm(fixture.topology),
        system_spec(fixture.system),
        torch.tensor(fixture.conformers[:2]),
    )


@pytest.fixture(scope="module")
def compiler():
    """Skip a test where ``torch.compile`` cannot compile a one-line function."""
    try:
        compiled = torch.compile(lambda x: x * 2.0 + 1.0, dynamic=True)
        assert_close(compiled(torch.ones(3)), torch.full((3,), 3.0))
    except Exception as error:
        pytest.skip(f"torch.compile cannot run here: {type(error).__name__}: {error}")


def test_a_potential_gives_a_scalar_or_one_energy_per_frame_in_the_input_dtype(ala2) -> None:
    """One frame gives a scalar, a batch ``(F,)``, equal frame by frame; the energy follows the input dtype and ``to`` pins it."""
    top, spec, x, _ = ala2
    pot = NativePotential(spec, top)
    assert isinstance(pot, PotentialLike)
    assert pot.n_atoms == top.n_atoms and pot.topology is top and pot.spec is spec

    single, batch = pot(x[0]), pot(x)
    assert single.shape == () and batch.shape == (len(x),)
    assert_close(batch[0], single, rtol=1e-12, atol=1e-9)
    assert_close(batch, torch.stack([pot(c) for c in x]), rtol=1e-12, atol=1e-9)

    terms = pot.energy_terms(x)
    assert all(v.shape == (len(x),) for v in terms.values())
    assert_close(sum(terms.values()), batch, rtol=1e-12, atol=1e-10)
    assert all(v.dim() == 0 for v in pot.energy_terms(x[0]).values())

    low = pot(x[0].float())
    assert low.dtype == torch.float32
    assert_close(low.double(), single, rtol=1e-4, atol=1e-2)
    pinned = NativePotential(spec, top).to(dtype=torch.float64)
    assert pinned(x[0].float()).dtype == torch.float32

    mixed = NativePotential(spec, top, precision="mixed")
    assert mixed(x).dtype == torch.float64
    assert_close(mixed(x[:3]), batch[:3], rtol=0, atol=MIXED_ATOL)  # not the near-clash frame


def test_the_energy_and_the_forces_equal_openmms(ala2) -> None:
    """Energy, forces and their autograd relation: both equal OpenMM Reference's, and the force has a second derivative."""
    top, spec, x, system = ala2
    pot = NativePotential(spec, top)
    reference = openmm_terms(system, x[1].numpy())
    e_ref = sum(e for _, e, _ in reference)
    f_ref = torch.tensor(sum(f for _, _, f in reference))

    assert_close(pot(x[1]), torch.tensor(e_ref), **ENERGY_TOL)
    assert_close(pot.forces(x[1]), f_ref, **FORCE_TOL)

    y = x[:2].clone().requires_grad_(True)
    (grad,) = torch.autograd.grad(pot(y).sum(), y, create_graph=True)
    assert_close(pot.forces(x[:2]), -grad.detach())
    (hess_row,) = torch.autograd.grad(grad[0, 0, 0], y)
    assert torch.isfinite(hess_row).all() and hess_row.abs().sum() > 0


def test_a_compiled_potential_equals_the_eager_one(vacuum, compiler) -> None:
    """``compile=True`` gives the eager energies, forces and per-force entries on a trajectory."""
    top, spec, x = vacuum
    eager, compiled = NativePotential(spec, top), NativePotential(spec, top, compile=True)

    assert_close(compiled(x), eager(x), **ENERGY_TOL)
    assert_close(compiled.forces(x), eager.forces(x), **FORCE_TOL)
    fast, slow = compiled.energy_terms(x), eager.energy_terms(x)
    assert set(fast) == set(slow)
    for key in slow:
        assert_close(fast[key], slow[key], **ENERGY_TOL)


def test_a_compiled_potential_refuses_a_second_derivative_naming_compile_false(
    vacuum, compiler
) -> None:
    """The compiled graphs have no double backward: ``create_graph=True`` raises naming ``compile=False``."""
    top, spec, x = vacuum
    y = x.clone().requires_grad_(True)
    with pytest.raises(RuntimeError, match="compile=False"):
        torch.autograd.grad(NativePotential(spec, top, compile=True)(y).sum(), y, create_graph=True)


def test_only_compiler_failures_fall_back_to_eager(ala2, monkeypatch) -> None:
    """A ``TorchDynamoException`` warns and evaluates eagerly; any other exception propagates and marks nothing failed."""
    top, spec, x, _ = ala2
    pot = NativePotential(spec, top, compile=True)
    failed = set(energy_module._FAILED)

    def broken(*args):
        raise ValueError("a kernel's own error")

    monkeypatch.setattr(energy_module, "_compiled", lambda name: broken)
    with pytest.raises(ValueError, match="own error"):
        pot(x[:2])
    assert energy_module._FAILED == failed

    def compiler_failure(*args):
        raise torch._dynamo.exc.InternalTorchDynamoError("compiler bug")

    monkeypatch.setattr(energy_module, "_compiled", lambda name: compiler_failure)
    monkeypatch.setattr(energy_module, "_FAILED", set())
    with pytest.warns(RuntimeWarning, match="compiler bug"):
        e = pot(x[:2])
    assert_close(e, NativePotential(spec, top)(x[:2]), **ENERGY_TOL)
    assert energy_module._FAILED


def test_a_first_call_under_inference_mode_leaves_a_cache_a_gradient_pass_can_use(ala2) -> None:
    """Entries built in inference mode are plain tensors that a second call reuses and a later gradient pass reads."""
    top, spec, x, _ = ala2
    frames = x[:2]
    pot = NativePotential(spec, top)
    with torch.inference_mode():
        first = pot(frames)
        (collated,) = pot._cache.values()
        held = {name: dict(term.cache) for name, (_, term) in collated.groups.items()}
        pot(frames)
    assert any(held.values())
    for name, (_, term) in collated.groups.items():
        assert term.cache.keys() == held[name].keys()
        assert all(term.cache[k] is held[name][k] for k in held[name]), name
        assert not any(
            isinstance(v, torch.Tensor) and (v.is_inference() or v.requires_grad)
            for v in term.cache.values()
        )

    y = frames.clone().requires_grad_(True)
    pot(y).sum().backward()
    fresh = frames.clone().requires_grad_(True)
    e_fresh = NativePotential(spec, top)(fresh)
    e_fresh.sum().backward()
    assert_close(y.grad, fresh.grad, rtol=1e-12, atol=1e-12)
    assert_close(first, e_fresh.detach(), rtol=1e-12, atol=1e-12)


def test_collated_batches_are_cached_per_frame_count_device_and_dtype_and_bounded(ala2) -> None:
    """A batch is reused for the same frame count, device and dtype; only the eight latest stay; ``to`` drops them."""
    top, spec, x, _ = ala2
    pot = NativePotential(spec, top)
    pot(x)
    pot(x)
    assert len(pot._cache) == 1
    pot(x[:2])
    pot(x.float())
    assert len(pot._cache) == 3
    assert {k[0] for k in pot._cache} == {4, 2}
    assert {k[2] for k in pot._cache} == {torch.float64, torch.float32}

    for frames in range(1, 12):
        pot(x[:1].expand(frames, -1, -1))
    assert len(pot._cache) == 8
    assert max(k[0] for k in pot._cache) == 11 and min(k[0] for k in pot._cache) == 4

    assert pot.to(device="cpu", dtype=torch.float64) is pot
    assert not pot._cache


def test_a_request_the_potential_cannot_honour_raises(ala2) -> None:
    """A unit cell, a malformed or mismatched positions shape, a wrong topology and an unusable precision all raise."""
    top, spec, x, _ = ala2
    pot = NativePotential(spec, top)
    with pytest.raises(NotImplementedError, match="unit cell"):
        pot(x[0], torch.ones(3))
    with pytest.raises(ValueError, match="positions must be"):
        pot(x[0, :, 0])
    with pytest.raises(ValueError, match="match the bound topology"):
        pot(x[0, :-1])
    with pytest.raises(ValueError, match="input atoms"):
        NativePotential(spec, top.subset(list(range(top.n_atoms - 1))))
    with pytest.raises(ValueError, match="precision must be"):
        NativePotential(spec, top, precision="half")  # type: ignore[arg-type]
    mixed = NativePotential(spec, top, precision="mixed")
    with pytest.raises(ValueError, match="precision='mixed'"):
        mixed(x.float())
