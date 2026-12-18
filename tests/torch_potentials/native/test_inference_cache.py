"""Term caches under ``torch.inference_mode``: entries persist and serve gradient passes too (decision 46)."""

import numpy as np
import pytest
import torch

from md_simulations.torch_potentials.native import collate, energy, system_spec
from md_simulations.torch_potentials.native.batch import CollatedSystem

from .test_batch import _cloud, _op_names, _synthetic_system

# Ops a rebuilt pair plan, exclusion list or index list records. The cutoff selection's boolean mask
# also runs ``nonzero``, per call by design (it depends on the positions), so that op is not counted there.
BUILD_OPS = ("isin", "unique", "sort", "_local_scalar_dense")


def _system(cutoff: float | None):
    """The synthetic system of ``test_batch`` plus one CMAP force over its first eight particles."""
    openmm = pytest.importorskip("openmm", reason="requires the 'simulate' extra")
    system = _synthetic_system(cutoff)
    force = openmm.CMAPTorsionForce()
    force.addMap(4, np.random.default_rng(0).normal(0.0, 5.0, 16).tolist())
    force.addTorsion(0, 0, 1, 2, 3, 4, 5, 6, 7)
    system.addForce(force)
    return system


def _built(names: set[str], ops: tuple[str, ...] = BUILD_OPS) -> list[str]:
    """The recorded op names that are one of ``ops`` (substring match)."""
    return sorted(n for n in names if any(word in n for word in ops))


def _entries(value, seen: set[int] | None = None):
    """Every tensor reachable from a cache entry, through containers and plain objects."""
    seen = set() if seen is None else seen
    if id(value) in seen:
        return
    seen.add(id(value))
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from _entries(v, seen)
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from _entries(v, seen)
    elif hasattr(value, "__dict__") or hasattr(value, "__slots__"):
        names = list(getattr(value, "__dict__", {})) + list(getattr(value, "__slots__", ()))
        for name in names:
            yield from _entries(getattr(value, name, None), seen)


def _caches(collated: CollatedSystem) -> dict[str, dict]:
    return {name: term.cache for name, (_, term) in collated.groups.items()}


def _forces(pos: torch.Tensor, collated: CollatedSystem) -> torch.Tensor:
    x = pos.clone().requires_grad_(True)
    energy(x, collated).sum().backward()
    return x.grad


@pytest.mark.parametrize("cutoff", [None, 0.5])
def test_second_call_under_inference_mode_rebuilds_nothing(cutoff) -> None:
    """The first call fills every group's cache; a second one records no ``isin``, ``unique``, sort or host
    read, adds no entry and replaces none, and returns the same energies (the old throwaway cache failed all)."""
    spec = system_spec(_system(cutoff))
    pos = _cloud([10] * 4, scale=0.3)
    collated = collate([spec] * 4)
    with torch.inference_mode():
        first_names = _op_names(lambda: energy(pos, collated))
        held = {name: dict(cache) for name, cache in _caches(collated).items()}
        second = None

        def run() -> None:
            nonlocal second
            second = energy(pos, collated)

        names = _op_names(run)
        first = energy(pos, collated)
    assert _built(first_names), "the helper must see the caches being built"
    assert _built(names) == []
    if cutoff is None:
        assert _built(names, ("nonzero",)) == []
    assert any(held.values())
    for name, cache in _caches(collated).items():
        assert cache.keys() == held[name].keys()
        assert all(cache[k] is held[name][k] for k in cache), name
    torch.testing.assert_close(second, first, rtol=0, atol=0)


def test_partial_group_keeps_its_particle_index_under_inference_mode(fixture_systems) -> None:
    """A ``custom_gb`` group holding some of the samples keeps its ``isin().nonzero()`` index list."""
    names = ["ala2-amber14-obc2", "villin-amber14-gbn2"]
    specs = [system_spec(fixture_systems[n].system) for n in (names[0], names[1], names[0])]
    pos = torch.cat(
        [
            torch.as_tensor(fixture_systems[n].conformers[0], dtype=torch.float64)
            for n in (names[0], names[1], names[0])
        ]
    )
    collated = collate(specs)
    with torch.inference_mode():
        energy(pos, collated)
        held = {name: dict(cache) for name, cache in _caches(collated).items()}
        names_second = _op_names(lambda: energy(pos, collated))
    assert any("atoms" in cache for cache in held.values())
    assert _built(names_second) == []
    for name, cache in _caches(collated).items():
        assert all(cache[k] is held[name][k] for k in held[name]), name


@pytest.mark.parametrize("cutoff", [None, 0.5])
def test_inference_then_grad_then_inference_agree_with_a_fresh_collation(cutoff) -> None:
    """Entries built under inference mode serve a gradient pass and the other way round; energies and
    forces equal those of collations that never left one mode."""
    spec = system_spec(_system(cutoff))
    pos = _cloud([10] * 4, scale=0.3)
    reference = collate([spec] * 4)
    e_ref, f_ref = energy(pos, reference), _forces(pos, collate([spec] * 4))

    collated = collate([spec] * 4)
    with torch.inference_mode():
        e1 = energy(pos, collated)
    f2 = _forces(pos, collated)
    with torch.inference_mode():
        e3 = energy(pos, collated)
    f4 = _forces(pos, collated)
    for e in (e1, e3):
        torch.testing.assert_close(e, e_ref, rtol=1e-12, atol=1e-12)
    for f in (f2, f4):
        torch.testing.assert_close(f, f_ref, rtol=1e-12, atol=1e-12)

    # and an entry first built with autograd serves a later inference call
    grad_first = collate([spec] * 4)
    f_first = _forces(pos, grad_first)
    with torch.inference_mode():
        e_after = energy(pos, grad_first)
    torch.testing.assert_close(f_first, f_ref, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(e_after, e_ref, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("mode", ["inference", "grad"])
@pytest.mark.parametrize("cutoff", [None, 0.5])
def test_cache_holds_only_plain_position_independent_tensors(cutoff, mode) -> None:
    """Whichever mode fills a cache, every tensor in it is a normal tensor that requires no grad."""
    spec = system_spec(_system(cutoff))
    pos = _cloud([10] * 4, scale=0.3)
    collated = collate([spec] * 4)
    if mode == "inference":
        with torch.inference_mode():
            energy(pos, collated)
    else:
        _forces(pos, collated)
    tensors = [
        t for cache in _caches(collated).values() for v in cache.values() for t in _entries(v)
    ]
    assert tensors
    for t in tensors:
        assert not t.is_inference() and not t.requires_grad
        assert t.dtype in (torch.long, torch.bool, torch.float64, torch.float32)


def test_native_potential_first_call_under_inference_mode(fixture_systems) -> None:
    """A ``NativePotential`` evaluated first under inference mode still gives forces afterwards, and its
    second inference call rebuilds nothing."""
    import mdtraj as md

    from md_simulations.torch_potentials.native.potential import NativePotential

    fixture = fixture_systems["ala2-amber14-obc2"]
    spec = system_spec(fixture.system)
    top = md.Topology.from_openmm(fixture.topology)
    frames = torch.as_tensor(np.asarray(fixture.conformers[:2]), dtype=torch.float64)
    pot = NativePotential(spec, top)
    with torch.inference_mode():
        e1 = pot(frames)
        names = _op_names(lambda: pot(frames))
    assert _built(names) == []
    x = frames.clone().requires_grad_(True)
    pot(x).sum().backward()
    fresh = NativePotential(spec, top)
    x2 = frames.clone().requires_grad_(True)
    e2 = fresh(x2)
    e2.sum().backward()
    torch.testing.assert_close(x.grad, x2.grad, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(e1, e2.detach(), rtol=1e-12, atol=1e-12)


def test_compiled_kernels_share_the_cache_across_modes() -> None:
    """``compile=True`` with a CMAP group (whose coefficient copy is cached) gives the eager energy and
    forces in inference mode, then with autograd, then in inference mode again.

    Before P17 the CMAP group failed here: dynamo traced the numpy copy into the compiled kernel."""
    spec = system_spec(_system(None))
    pos = _cloud([10] * 2, scale=0.3)
    e_ref, f_ref = energy(pos, collate([spec] * 2)), _forces(pos, collate([spec] * 2))
    collated = collate([spec] * 2)
    with torch.inference_mode():
        first = energy(pos, collated, compile=True)
    x = pos.clone().requires_grad_(True)
    graded = energy(x, collated, compile=True)
    graded.sum().backward()
    with torch.inference_mode():
        last = energy(pos, collated, compile=True)
    for e in (first, graded.detach(), last):
        torch.testing.assert_close(e, e_ref, rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(x.grad, f_ref, rtol=1e-10, atol=1e-10)
