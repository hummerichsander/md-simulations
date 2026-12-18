"""``energy(..., compile=True)`` and ``NativePotential(compile=True)``: the ``torch.compile`` experiment.

Compiled energies and forces equal eager ones, a second derivative raises a clear error, the default
changes nothing, and a new batch size does not recompile everything."""

import importlib
import logging
import warnings
from pathlib import Path

import mdtraj as md
import pytest
import torch

from md_simulations.config import load_config
from md_simulations.config.base import AmberConfig
from md_simulations.engines import build_engine
from md_simulations.torch_potentials import NativePotential, build_potential
from md_simulations.torch_potentials.mapped import MappedPotential
from md_simulations.torch_potentials.native import collate, energy, system_spec
from md_simulations.torch_potentials.native.expressions import compile_expression
from md_simulations.torch_potentials.potential import Potential

from .parity import ENERGY_TOL, FORCE_TOL

# ``native.energy`` the function shadows the module on the package, so the module is imported by name.
energy_module = importlib.import_module("md_simulations.torch_potentials.native.energy")

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures"

# ala2 (OBC2, cutoff), villin (GBn2: the OBC2 force with another expression; no villin OBC2 fixture),
# and ala2 with a switched cutoff.
SYSTEMS = ("ala2-amber14-obc2", "villin-amber14-gbn2", "ala2-amber14-cut-switch")


@pytest.fixture(scope="module", autouse=True)
def _compile_runs():
    """Skip the module where ``torch.compile`` cannot compile a one-line function."""
    try:
        compiled = torch.compile(lambda x: x * 2.0 + 1.0, dynamic=True)
        torch.testing.assert_close(compiled(torch.ones(3)), torch.full((3,), 3.0))
    except Exception as error:
        pytest.skip(f"torch.compile cannot run here: {type(error).__name__}: {error}")


def _batch(fixture_systems, name: str, size: int):
    """``size`` conformers of fixture ``name`` as a collated batch and its flat positions."""
    fixture = fixture_systems[name]
    spec = system_spec(fixture.system)
    conformers = torch.tensor(fixture.conformers)
    flat = torch.cat([conformers[i % len(conformers)] for i in range(size)])
    return spec, collate([spec] * size, dtype=torch.float64), flat


def _energy_and_forces(flat, collated, compile: bool):
    """Energies and ``-dE/dx`` of one ``energy`` pass."""
    x = flat.clone().requires_grad_(True)
    e = energy(x, collated, compile=compile)
    (grad,) = torch.autograd.grad(e.sum(), x)
    return e.detach(), -grad


@pytest.mark.parametrize("name", SYSTEMS)
def test_compiled_equals_eager(fixture_systems, name) -> None:
    """Energies and forces of a compiled batch equal the eager ones within parity tolerances."""
    _, collated, flat = _batch(fixture_systems, name, 3)
    e_eager, f_eager = _energy_and_forces(flat, collated, compile=False)
    e_comp, f_comp = _energy_and_forces(flat, collated, compile=True)
    torch.testing.assert_close(e_comp, e_eager, **ENERGY_TOL)
    torch.testing.assert_close(f_comp, f_eager, **FORCE_TOL)


def test_heterogeneous_batch_compiled_equals_eager(fixture_systems) -> None:
    """A batch of two different systems (two groups per force, as in the benchmark) matches eager."""
    ala = fixture_systems["ala2-amber14-obc2"]
    villin = fixture_systems["villin-amber14-gbn2"]
    specs = [system_spec(ala.system), system_spec(villin.system)] * 2
    flat = torch.cat([torch.tensor((ala, villin)[i % 2].conformers[1]) for i in range(len(specs))])
    collated = collate(specs, dtype=torch.float64)
    e_eager, f_eager = _energy_and_forces(flat, collated, compile=False)
    e_comp, f_comp = _energy_and_forces(flat, collated, compile=True)
    torch.testing.assert_close(e_comp, e_eager, **ENERGY_TOL)
    torch.testing.assert_close(f_comp, f_eager, **FORCE_TOL)


def test_value_without_grad_is_compiled_too(fixture_systems) -> None:
    """Positions that need no gradient evaluate through the compiled kernels, with no graph."""
    _, collated, flat = _batch(fixture_systems, "ala2-amber14-obc2", 2)
    e_eager = energy(flat, collated)
    e_comp = energy(flat, collated, compile=True)
    assert not e_comp.requires_grad
    torch.testing.assert_close(e_comp, e_eager, **ENERGY_TOL)
    with torch.inference_mode():
        torch.testing.assert_close(energy(flat, collated, compile=True), e_eager, **ENERGY_TOL)


def test_second_derivative_raises_naming_compile_false(fixture_systems) -> None:
    """The compiled graphs have no double backward: forces with ``create_graph=True`` raise a
    ``RuntimeError`` that names ``compile=False``; eager still differentiates twice."""
    _, collated, flat = _batch(fixture_systems, "ala2-amber14-obc2", 2)
    x = flat.clone().requires_grad_(True)
    with pytest.raises(RuntimeError, match="compile=False"):
        torch.autograd.grad(energy(x, collated, compile=True).sum(), x, create_graph=True)

    x = flat.clone().requires_grad_(True)
    (grad,) = torch.autograd.grad(energy(x, collated).sum(), x, create_graph=True)
    assert grad.requires_grad


def test_default_compiles_nothing(fixture_systems) -> None:
    """``compile`` defaults to off: an eager pass builds no compiled wrapper and equals ``False``."""
    _, collated, flat = _batch(fixture_systems, "ala2-amber14-obc2", 2)
    held = dict(energy_module._COMPILED)
    default = energy(flat, collated)
    assert energy_module._COMPILED == held
    torch.testing.assert_close(default, energy(flat, collated, compile=False), rtol=0, atol=0)


def test_batch_size_recompiles_little(fixture_systems) -> None:
    """After a first batch size, new sizes add only a bounded number of graphs, and a size seen before
    adds none (``dynamic=True``, so the sizes are not baked in)."""
    from torch._dynamo.utils import counters

    graphs = lambda: counters["stats"]["unique_graphs"]  # noqa: E731
    sizes = {}
    for size in (2, 3, 4, 3):
        _, collated, flat = _batch(fixture_systems, "ala2-amber14-obc2", size)
        before = graphs()
        _energy_and_forces(flat, collated, compile=True)
        sizes[size] = graphs() - before
    assert sizes[3] <= 2 * sizes[2] and sizes[4] == 0, sizes


def test_batch_of_one_matches_eager_with_or_without_fallback(fixture_systems) -> None:
    """A batch of one gives eager values. On torch 2.13 CPU inductor cannot compile ``index_add`` into
    a one-element float64 tensor, so the kernel falls back to eager with a ``RuntimeWarning``."""
    _, collated, flat = _batch(fixture_systems, "ala2-amber14-obc2", 1)
    e_eager, f_eager = _energy_and_forces(flat, collated, compile=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        e_comp, f_comp = _energy_and_forces(flat, collated, compile=True)
    assert all(
        issubclass(w.category, RuntimeWarning) for w in caught if "compile" in str(w.message)
    )
    torch.testing.assert_close(e_comp, e_eager, **ENERGY_TOL)
    torch.testing.assert_close(f_comp, f_eager, **FORCE_TOL)


def test_native_potential_compile_flag(fixture_systems) -> None:
    """``NativePotential(compile=True)`` gives eager energies and forces on a trajectory, and refuses a
    second derivative; the default is eager and twice differentiable."""
    fixture = fixture_systems["ala2-amber14-obc2"]
    top = md.Topology.from_openmm(fixture.topology)
    spec = system_spec(fixture.system)
    x = torch.tensor(fixture.conformers[:3])
    eager, compiled = NativePotential(spec, top), NativePotential(spec, top, compile=True)

    torch.testing.assert_close(compiled(x), eager(x), **ENERGY_TOL)
    torch.testing.assert_close(compiled.forces(x), eager.forces(x), **FORCE_TOL)

    y = x.clone().requires_grad_(True)
    with pytest.raises(RuntimeError, match="compile=False"):
        torch.autograd.grad(compiled(y).sum(), y, create_graph=True)
    y = x.clone().requires_grad_(True)
    (grad,) = torch.autograd.grad(eager(y).sum(), y, create_graph=True)
    assert grad.requires_grad


def test_villin_kernels_stay_under_the_recompile_limit(fixture_systems) -> None:
    """A heterogeneous ala2/villin batch compiles every frame: the GB helpers recompile once per
    expression, which torch's default limit (8) would cut off into eager frames."""
    from torch._dynamo.utils import counters

    torch._dynamo.reset()
    counters.clear()
    ala = fixture_systems["ala2-amber14-obc2"]
    villin = fixture_systems["villin-amber14-gbn2"]
    specs = [system_spec(ala.system), system_spec(villin.system)] * 2
    flat = torch.cat([torch.tensor((ala, villin)[i % 2].conformers[1]) for i in range(len(specs))])
    _energy_and_forces(flat, collate(specs, dtype=torch.float64), compile=True)
    limited = [key for key in counters["unimplemented"] if "recompile limit" in key.lower()]
    assert not limited, limited


def test_vector_select_compiles_without_a_graph_break() -> None:
    """A vector ``select`` has no host sync, so dynamo traces the whole expression as one graph."""
    f = compile_expression("select(step(x-1), 1/(x-1), 0) + select(y, y*x, 2)")
    variables = {
        "x": torch.tensor([0.0, 1.5, 2.0, 1.0], dtype=torch.float64),
        "y": torch.tensor([0.0, 1.0, 2.0, 0.0], dtype=torch.float64),
    }
    torch._dynamo.reset()
    explanation = torch._dynamo.explain(f)(variables)
    assert explanation.graph_break_count == 0, explanation.break_reasons


def test_only_compiler_failures_fall_back(fixture_systems, monkeypatch) -> None:
    """A ``TorchDynamoException`` warns and evaluates eagerly; any other exception propagates and
    leaves the kernel compiled."""
    _, collated, flat = _batch(fixture_systems, "ala2-amber14-obc2", 2)
    failed = set(energy_module._FAILED)

    def broken(*args):
        raise ValueError("a kernel's own error")

    monkeypatch.setattr(energy_module, "_compiled", lambda name: broken)
    with pytest.raises(ValueError, match="own error"):
        energy(flat, collated, compile=True)
    assert energy_module._FAILED == failed

    def compiler_failure(*args):
        raise torch._dynamo.exc.InternalTorchDynamoError("compiler bug")

    monkeypatch.setattr(energy_module, "_compiled", lambda name: compiler_failure)
    monkeypatch.setattr(energy_module, "_FAILED", set())
    with pytest.warns(RuntimeWarning, match="compiler bug"):
        e = energy(flat, collated, compile=True)
    torch.testing.assert_close(e, energy(flat, collated), **ENERGY_TOL)
    assert energy_module._FAILED


def _ala2_config(**fields) -> AmberConfig:
    """An implicit-solvent AMBER config for the ala2 fixture."""
    options = dict(
        system="ala2",
        output_subdir="ala2",
        input_pdb="ala2.pdb",
        forcefield=["amber14-all.xml", "implicit/obc2.xml"],
        implicit_solvent=True,
    )
    return AmberConfig(**{**options, **fields})


def test_build_potential_takes_compile_on_the_native_route_only() -> None:
    """``compile=True`` reaches the ``NativePotential`` (inside a ``MappedPotential`` too) and raises
    on the ASE and CGSchNet routes; the default builds an eager potential. Nothing is evaluated."""
    config = _ala2_config()
    system = build_engine(config, FIXTURES, logging.getLogger("test")).build_system()
    top = md.Topology.from_openmm(system.topology)

    default = build_potential(top, config, FIXTURES)
    assert isinstance(default, NativePotential)
    assert default._compile is False
    compiled = build_potential(top, config, FIXTURES, compile=True)
    assert isinstance(compiled, NativePotential)
    assert compiled._compile is True

    mapped = build_potential(top, config, FIXTURES, hydrogens="virtual", compile=True)
    assert isinstance(mapped, MappedPotential)
    assert isinstance(mapped.inner, NativePotential)
    assert mapped.inner._compile is True
    assert build_potential(top, config, FIXTURES, hydrogens="virtual").inner._compile is False

    with pytest.raises(ValueError, match="compile=True"):
        build_potential(top, config, FIXTURES, backend="ase", compile=True)
    explicit = _ala2_config(
        implicit_solvent=False, forcefield=["amber14-all.xml", "amber14/tip3pfb.xml"]
    )
    assert isinstance(build_potential(top, explicit, FIXTURES), Potential)
    with pytest.raises(ValueError, match="compile=True"):
        build_potential(top, explicit, FIXTURES, compile=True)
    cgschnet = load_config(FIXTURES / "trpcage-cgschnet.yaml")
    with pytest.raises(ValueError, match="compile=True"):
        build_potential(top, cgschnet, FIXTURES, compile=True)
