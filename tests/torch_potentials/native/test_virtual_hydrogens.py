"""``MappedPotential`` and ``build_potential(hydrogens="virtual")``: a potential of the heavy atoms.

The inner full-atom potential is the one ``build_potential`` returns without ``hydrogens``; the
mapped one must equal it at the placed positions and differentiate through the placement, on the
native route (twice) and on the ASE route (first derivatives, by autograd through ``__call__``)."""

import logging
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("openmm", reason="requires the 'simulate' extra")
import mdtraj as md  # noqa: E402
import openmm.unit as unit  # noqa: E402
import torch  # noqa: E402
from torch.testing import assert_close  # noqa: E402

from md_simulations.config.base import AmberConfig, AwsemConfig, CGSchNetConfig  # noqa: E402
from md_simulations.engines import build_engine  # noqa: E402
from md_simulations.torch_potentials import (  # noqa: E402
    HydrogenPlacement,
    MappedPotential,
    NativePotential,
    Potential,
    PotentialLike,
    build_potential,
)
from md_simulations.torch_potentials import build as build_module  # noqa: E402

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures"
FORCEFIELD = ["amber14-all.xml", "implicit/gbn2.xml"]
STEP = 1e-6  # decision 19
FORCE_TOL = {"rtol": 1e-4, "atol": 1e-2}
ENERGY_TOL = {"rtol": 0, "atol": 1e-10}


def _config(name: str = "ala2", **fields) -> AmberConfig:
    """An implicit-solvent AMBER config named ``name``, unconstrained unless a test says otherwise."""
    options = dict(
        system=name,
        output_subdir=name,
        input_pdb=f"{name}.pdb",
        forcefield=FORCEFIELD,
        implicit_solvent=True,
        constraints="none",
    )
    return AmberConfig(**{**options, **fields})


@pytest.fixture(scope="module")
def ala2_built():
    """The engine's own ala2 system (hydrogens as it adds them): mdtraj topology, nm positions."""
    system = build_engine(_config(), FIXTURES, logging.getLogger("test")).build_system()
    return md.Topology.from_openmm(system.topology), np.array(
        system.positions.value_in_unit(unit.nanometer)
    )


@pytest.fixture(scope="module")
def villin(fixture_systems):
    """The hydrogenated villin fixture: mdtraj topology and four conformers."""
    fixture = fixture_systems["villin-amber14-vac"]
    return md.Topology.from_openmm(fixture.topology), fixture.conformers


def _heavy(pot: MappedPotential, positions: np.ndarray) -> torch.Tensor:
    """The heavy-atom rows of full-atom ``positions`` (``(..., N, 3)``) as float64."""
    return torch.tensor(positions[..., pot.input_atoms.numpy(), :], dtype=torch.float64)


def _case(request, name: str):
    """``(topology, config, full-atom positions)`` of ``"ala2"`` or ``"villin"``."""
    if name == "ala2":
        top, pos = request.getfixturevalue("ala2_built")
        return top, _config(), pos[None]
    top, conformers = request.getfixturevalue("villin")
    return top, _config("villin"), conformers


@pytest.mark.parametrize("name", ["ala2", "villin"])
def test_equals_the_full_potential_at_the_placed_positions(request, name) -> None:
    """``pot(x_heavy) == full(pot.place(x_heavy))`` for one frame and a batch, and ``place`` keeps ``x``."""
    top, config, positions = _case(request, name)
    pot = build_potential(top, config, data_root=FIXTURES, hydrogens="virtual")
    full = build_potential(top, config, data_root=FIXTURES)
    assert isinstance(pot, MappedPotential) and isinstance(pot, PotentialLike)
    assert isinstance(pot.inner, NativePotential) and isinstance(pot.placement, HydrogenPlacement)

    heavy = [i for i, a in enumerate(top.atoms) if a.element.symbol != "H"]
    assert pot.input_atoms.tolist() == heavy
    assert pot.n_atoms == len(pot.input_atoms) == len(heavy) < top.n_atoms
    assert pot.full_topology is top
    assert pot.topology.n_atoms == len(heavy)
    assert [a.name for a in pot.topology.atoms] == [top.atom(i).name for i in heavy]

    x = _heavy(pot, positions)
    batch = x[:3] if len(x) >= 3 else x.repeat(3, 1, 1) + 0.002 * torch.randn(3, *x.shape[1:])
    placed = pot.place(batch)
    assert placed.shape == (3, top.n_atoms, 3)
    assert torch.equal(placed[..., pot.input_atoms, :], batch)
    assert_close(pot(batch), full(placed), **ENERGY_TOL)
    assert pot(batch[0]).shape == ()
    assert_close(pot(batch[0]), full(pot.place(batch[0])), **ENERGY_TOL)
    assert pot.place(batch[0]).shape == (top.n_atoms, 3)


def test_hydrogens_none_is_unchanged(ala2_built) -> None:
    """Without ``hydrogens`` the potential is the plain native one, as before."""
    top, _ = ala2_built
    pot = build_potential(top, _config(), data_root=FIXTURES, hydrogens=None)
    assert type(pot) is NativePotential and pot.n_atoms == top.n_atoms


def test_native_forces_equal_a_central_difference_and_are_twice_differentiable(ala2_built) -> None:
    """Every coordinate of ``forces`` matches a central difference of ``pot``; the Hessian-vector product
    matches a difference of the gradient."""
    top, pos = ala2_built
    pot = build_potential(top, _config(), data_root=FIXTURES, hydrogens="virtual", backend="native")
    x = _heavy(pot, pos)
    forces = pot.forces(x)
    assert forces.shape == x.shape
    n = x.numel()
    shifts = STEP * torch.eye(n, dtype=torch.float64).reshape(n, *x.shape)
    numeric = -(pot(x + shifts) - pot(x - shifts)) / (2 * STEP)
    assert_close(forces.reshape(-1), numeric, **FORCE_TOL)

    direction = torch.tensor(np.random.default_rng(1).normal(size=x.shape), dtype=torch.float64)

    def gradient(point: torch.Tensor, graph: bool = False) -> torch.Tensor:
        (g,) = torch.autograd.grad(pot(point).sum(), point, create_graph=graph)
        return g

    point = x.clone().requires_grad_(True)
    g = gradient(point, graph=True)
    (hvp,) = torch.autograd.grad(g, point, grad_outputs=direction)
    difference = (
        gradient((x + STEP * direction).requires_grad_(True))
        - gradient((x - STEP * direction).requires_grad_(True))
    ) / (2 * STEP)
    assert_close(hvp, difference, **FORCE_TOL)
    assert hvp.abs().max() > 1.0  # a nontrivial second derivative


def test_ase_route_forces_come_from_autograd_through_the_placement(ala2_built) -> None:
    """On the ASE route (Reference platform) the heavy-atom forces are the vector-Jacobian product
    of the full-atom forces: equal to a central difference of ``pot`` and to the native ones."""
    top, pos = ala2_built
    config = _config()
    ase = build_potential(
        top, config, data_root=FIXTURES, hydrogens="virtual", backend="ase", platform="Reference"
    )
    native = build_potential(top, config, data_root=FIXTURES, hydrogens="virtual")
    assert isinstance(ase, MappedPotential) and isinstance(ase.inner, Potential)
    assert ase.input_atoms.tolist() == native.input_atoms.tolist()
    x = _heavy(ase, pos)
    n = x.numel()
    shifts = STEP * torch.eye(n, dtype=torch.float64).reshape(n, *x.shape)
    numeric = -(ase(x + shifts) - ase(x - shifts)) / (2 * STEP)
    forces = ase.forces(x)
    assert_close(forces.reshape(-1), numeric, **FORCE_TOL)
    assert_close(forces, native.forces(x), rtol=1e-6, atol=1e-5)
    assert_close(ase(x), native(x), rtol=0, atol=1e-6)


def test_hbonds_and_none_constraints_give_the_same_energy(ala2_built) -> None:
    """Placed at the constrained length the dropped X-H springs would add zero; ``allbonds`` differs."""
    top, pos = ala2_built
    energies = {}
    for constraints in ("none", "hbonds", "allbonds"):
        config = _config(constraints=constraints)
        pot = build_potential(top, config, data_root=FIXTURES, hydrogens="virtual")
        energies[constraints] = pot(_heavy(pot, pos))
    assert_close(energies["hbonds"], energies["none"], rtol=0, atol=1e-8)
    override = build_potential(
        top,
        _config(constraints="hbonds"),
        data_root=FIXTURES,
        hydrogens="virtual",
        constraints="none",
    )
    assert_close(override(_heavy(override, pos)), energies["none"], rtol=0, atol=1e-8)
    assert abs(float(energies["allbonds"] - energies["none"])) > 0.1


@pytest.mark.parametrize("backend", ["native", "ase"])
def test_placement_and_potential_share_one_scoring_system(ala2_built, monkeypatch, backend) -> None:
    """The ``System`` is built once and the placement is read from the one the potential scores."""
    top, _ = ala2_built
    calls = []
    original = build_module._scoring_system

    def recording(*args, **kwargs):
        result = original(*args, **kwargs)
        calls.append(result[0].system)
        return result

    monkeypatch.setattr(build_module, "_scoring_system", recording)
    seen = []
    from md_simulations.torch_potentials import hydrogens

    from_system = hydrogens.HydrogenPlacement.from_system
    monkeypatch.setattr(
        hydrogens.HydrogenPlacement,
        "from_system",
        classmethod(
            lambda cls, system, *a, **k: seen.append(system) or from_system(system, *a, **k)
        ),
    )
    build_potential(
        top,
        _config(constraints="hbonds"),
        data_root=FIXTURES,
        hydrogens="virtual",
        backend=backend,
        platform="Reference" if backend == "ase" else None,
    )
    assert len(calls) == 1 and seen == calls


def test_unsupported_engines_and_unknown_values_raise(ala2_built) -> None:
    """AWSEM and CGSchNet name their engine; an unknown ``hydrogens`` or ``rotors`` raises."""
    top, _ = ala2_built
    awsem = AwsemConfig(system="t", output_subdir="t", input_pdb="a.pdb")
    cgschnet = CGSchNetConfig(
        system="t",
        output_subdir="t",
        input_pdb="a.pdb",
        model_file="m.pt",
        configurations_file="c.pt",
    )
    for config, engine in ((awsem, "awsem"), (cgschnet, "cgschnet")):
        with pytest.raises(ValueError, match=engine):
            build_potential(top, config, data_root=FIXTURES, hydrogens="virtual")
    with pytest.raises(ValueError, match="hydrogens must be"):
        build_potential(top, _config(), data_root=FIXTURES, hydrogens="real")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="rotors must be"):
        build_potential(
            top,
            _config(),
            data_root=FIXTURES,
            hydrogens="virtual",
            rotors="minimize",  # type: ignore[arg-type]
        )


def test_shape_errors_and_device_handling(ala2_built, fixture_systems) -> None:
    """Wrong shapes raise; ``to`` returns the potential, moves the placement and forwards to ``inner``."""
    top, pos = ala2_built
    pot = build_potential(top, _config(), data_root=FIXTURES, hydrogens="virtual")
    x = _heavy(pot, pos)
    with pytest.raises(ValueError, match="positions must be"):
        pot(x[:, 0])
    with pytest.raises(ValueError, match="heavy atoms"):
        pot(torch.tensor(pos))  # the full-atom positions
    with pytest.raises(NotImplementedError, match="unit cell"):
        pot(x, torch.ones(3))
    assert pot.to(device="cpu", dtype=torch.float64) is pot
    assert pot.inner._dtype == torch.float64
    assert_close(pot(x.float()).to(torch.float64), pot(x), rtol=1e-4, atol=1e-2)
    ase = build_potential(top, _config(), data_root=FIXTURES, hydrogens="virtual", backend="ase")
    assert ase.to(device="cpu") is ase  # the ASE Potential has no ``to``
    other = fixture_systems["villin-amber14-vac"]
    villin_placement = HydrogenPlacement.from_system(other.system, other.topology)
    with pytest.raises(ValueError, match="atoms"):
        MappedPotential(pot.inner, villin_placement)
