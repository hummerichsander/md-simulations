"""``NativePotential`` and ``build_potential(backend=...)``: the native route behind
``PotentialLike``."""

import logging
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("openmm", reason="requires the 'simulate' extra")
import mdtraj as md  # noqa: E402
import openmm.unit as unit  # noqa: E402
import torch  # noqa: E402

from md_simulations.config.base import AmberConfig, AwsemConfig  # noqa: E402
from md_simulations.engines import build_engine  # noqa: E402
from md_simulations.torch_potentials import (  # noqa: E402
    NativePotential,
    Potential,
    PotentialLike,
    build_potential,
)
from md_simulations.torch_potentials import build as build_module  # noqa: E402
from md_simulations.torch_potentials.native import system_spec  # noqa: E402
from md_simulations.torch_potentials.native.spec import UnsupportedForceError  # noqa: E402

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures"
FORCEFIELD = ["amber14-all.xml", "implicit/gbn2.xml"]


def _config(**fields) -> AmberConfig:
    """An implicit-solvent AMBER config for the ala2 fixture, unconstrained unless a test says
    otherwise."""
    options = dict(
        system="ala2",
        output_subdir="ala2",
        input_pdb="ala2.pdb",
        forcefield=FORCEFIELD,
        implicit_solvent=True,
        constraints="none",
    )
    return AmberConfig(**{**options, **fields})


@pytest.fixture(scope="module")
def ala2(fixture_systems):
    """The ala2 OBC2 fixture: its mdtraj topology, spec and four conformers."""
    fixture = fixture_systems["ala2-amber14-obc2"]
    return (
        md.Topology.from_openmm(fixture.topology),
        system_spec(fixture.system),
        fixture.conformers,
    )


@pytest.fixture(scope="module")
def built():
    """The engine's own system for the fixture config (hydrogens as it adds them): mdtraj
    topology, nm positions."""
    config = _config()
    system = build_engine(config, FIXTURES, logging.getLogger("test")).build_system()
    return md.Topology.from_openmm(system.topology), np.array(
        system.positions.value_in_unit(unit.nanometer)
    )


def test_satisfies_potential_like_and_handles_both_shapes(ala2) -> None:
    """One frame gives a scalar, a batch ``(F,)``, equal frame by frame; a unit cell is
    rejected."""
    top, spec, conformers = ala2
    pot = NativePotential(spec, top)
    assert isinstance(pot, PotentialLike)
    assert pot.n_atoms == top.n_atoms and pot.topology is top

    x = torch.tensor(conformers)
    single = pot(x[0])
    batch = pot(x)
    assert single.shape == () and batch.shape == (len(conformers),)
    torch.testing.assert_close(batch[0], single, rtol=1e-12, atol=1e-9)
    torch.testing.assert_close(
        batch, torch.stack([pot(c) for c in x]), rtol=1e-12, atol=1e-9
    )  # frame-count independent

    with pytest.raises(NotImplementedError, match="unit cell"):
        pot(x[0], torch.ones(3))
    with pytest.raises(NotImplementedError, match="unit cell"):
        pot(x, None, torch.full((3,), 90.0))
    with pytest.raises(ValueError, match="positions must be"):
        pot(x[0, :, 0])
    with pytest.raises(ValueError, match="match the bound topology"):
        pot(x[0, :-1])


def test_topology_must_match_the_spec(ala2) -> None:
    """A topology with another atom count is rejected at construction."""
    top, spec, _ = ala2
    other = top.subset(list(range(top.n_atoms - 1)))
    with pytest.raises(ValueError, match="input atoms"):
        NativePotential(spec, other)


def test_forces_are_the_negative_gradient_and_twice_differentiable(ala2) -> None:
    """``forces`` equals ``-x.grad`` and the energy has a second derivative."""
    top, spec, conformers = ala2
    pot = NativePotential(spec, top)
    x = torch.tensor(conformers[:2], requires_grad=True)
    e = pot(x)
    (grad,) = torch.autograd.grad(e.sum(), x, create_graph=True)
    torch.testing.assert_close(pot.forces(x.detach()), -grad.detach())
    (hess_row,) = torch.autograd.grad(grad[0, 0, 0], x)
    assert torch.isfinite(hess_row).all() and hess_row.abs().sum() > 0


def test_follows_input_dtype_and_to_pins_it(ala2) -> None:
    """Float32 input gives a float32 energy; ``to(dtype=...)`` pins the evaluation and casts
    back."""
    top, spec, conformers = ala2
    pot = NativePotential(spec, top)
    x = torch.tensor(conformers[0])
    reference = pot(x)
    low = pot(x.float())
    assert low.dtype == torch.float32
    torch.testing.assert_close(low.double(), reference, rtol=1e-4, atol=1e-2)

    pinned = NativePotential(spec, top).to(dtype=torch.float64)
    out = pinned(x.float())
    assert out.dtype == torch.float32
    torch.testing.assert_close(out.double(), reference, rtol=1e-5, atol=1e-2)


def test_batch_cache_per_frame_count_device_and_dtype(ala2) -> None:
    """A collated batch is reused for the same frame count, device and dtype, and not across
    them."""
    top, spec, conformers = ala2
    pot = NativePotential(spec, top)
    x = torch.tensor(conformers)
    pot(x)
    pot(x)
    assert len(pot._cache) == 1
    pot(x[:2])
    assert len(pot._cache) == 2
    pot(x.float())
    assert len(pot._cache) == 3
    assert {k[0] for k in pot._cache} == {4, 2}
    assert {k[2] for k in pot._cache} == {torch.float64, torch.float32}


def test_cache_is_bounded(ala2) -> None:
    """Only the most recent frame counts stay cached."""
    top, spec, conformers = ala2
    pot = NativePotential(spec, top)
    x = torch.tensor(conformers[:1])
    for frames in range(1, 12):
        pot(x.expand(frames, -1, -1))
    assert len(pot._cache) == 8
    assert max(k[0] for k in pot._cache) == 11 and min(k[0] for k in pot._cache) == 4


def test_to_clears_cache(ala2) -> None:
    """``to`` drops the collated batches, which pin the old device and dtype."""
    top, spec, conformers = ala2
    pot = NativePotential(spec, top)
    x = torch.tensor(conformers)
    pot(x)
    assert pot._cache
    assert pot.to(device="cpu", dtype=torch.float64) is pot
    assert not pot._cache
    pot(x)
    assert len(pot._cache) == 1


def test_amber_implicit_config_gives_native_potential_equal_to_ase(built) -> None:
    """``build_potential`` returns the native potential for an implicit-solvent config, equal to
    the ASE one on OpenMM's double-precision Reference platform."""
    top, pos = built
    config = _config()
    native = build_potential(top, config, data_root=FIXTURES)
    ase = build_potential(top, config, data_root=FIXTURES, backend="ase", platform="Reference")
    assert isinstance(native, NativePotential) and isinstance(native, PotentialLike)
    assert isinstance(ase, Potential)
    assert isinstance(
        build_potential(top, config, data_root=FIXTURES, backend="native"), type(native)
    )

    x = torch.tensor(pos)
    torch.testing.assert_close(native(x), ase(x), rtol=0, atol=1e-6)
    xs = x[None] + 0.01 * torch.randn(3, *x.shape, generator=torch.Generator().manual_seed(0))
    torch.testing.assert_close(native(xs), ase(xs), rtol=0, atol=1e-6)


def test_native_forces_equal_ase_forces(built) -> None:
    """The native gradient equals the ASE potential's, which comes from OpenMM's own forces."""
    top, pos = built
    config = _config()
    native = build_potential(top, config, data_root=FIXTURES)
    ase = build_potential(top, config, data_root=FIXTURES, backend="ase", platform="Reference")
    x_ase = torch.tensor(pos, requires_grad=True)
    ase(x_ase).backward()
    torch.testing.assert_close(native.forces(torch.tensor(pos)), -x_ase.grad, rtol=1e-6, atol=1e-5)


@pytest.mark.parametrize("constraints", ["hbonds", "allbonds"])
def test_constrained_configs_route_native_and_equal_ase(constraints) -> None:
    """``hbonds`` and ``allbonds`` configs give the native potential, equal to the ASE one built
    from the engine's constrained system, on its own positions and on perturbed copies."""
    config = _config(constraints=constraints)
    system = build_engine(config, FIXTURES, logging.getLogger("test")).build_system()
    top = md.Topology.from_openmm(system.topology)
    pos = np.array(system.positions.value_in_unit(unit.nanometer))
    native = build_potential(top, config, data_root=FIXTURES)
    ase = build_potential(top, config, data_root=FIXTURES, backend="ase", platform="Reference")
    assert isinstance(native, NativePotential)
    x = torch.tensor(pos)
    xs = x[None] + 0.01 * torch.randn(3, *x.shape, generator=torch.Generator().manual_seed(0))
    torch.testing.assert_close(native(x), ase(x), rtol=0, atol=1e-6)
    torch.testing.assert_close(native(xs), ase(xs), rtol=0, atol=1e-6)
    x_ase = xs[1].clone().requires_grad_(True)
    ase(x_ase).backward()
    torch.testing.assert_close(native.forces(xs[1]), -x_ase.grad, rtol=1e-6, atol=1e-5)


def test_constraints_override_reaches_both_routes(built) -> None:
    """``constraints="none"`` overrides the config on native and ASE alike, differs from the
    config's ``hbonds``, and an engine without the setting refuses it."""
    top, pos = built
    config = _config(constraints="hbonds")
    x = (
        torch.tensor(pos)
        + 0.01 * torch.randn(*pos.shape, generator=torch.Generator().manual_seed(1)).double()
    )
    kwargs = dict(data_root=FIXTURES, constraints="none")
    native = build_potential(top, config, **kwargs)
    ase = build_potential(top, config, backend="ase", platform="Reference", **kwargs)
    default = build_potential(top, config, data_root=FIXTURES)
    assert isinstance(native, NativePotential)
    torch.testing.assert_close(native(x), ase(x), rtol=0, atol=1e-6)
    assert abs(float(native(x) - default(x))) > 1.0
    awsem = AwsemConfig(system="t", output_subdir="t", input_pdb="a.pdb")
    with pytest.raises(ValueError, match="awsem"):
        build_potential(top, awsem, data_root=FIXTURES, constraints="none")
    with pytest.raises(ValueError, match="constraints"):
        build_potential(top, config, data_root=FIXTURES, constraints="bogus")


def test_explicit_solvent_stays_on_ase_and_native_raises(built) -> None:
    """An explicit-solvent config returns the ASE potential; ``backend="native"`` raises."""
    top, _ = built
    config = _config(implicit_solvent=False, forcefield=["amber14-all.xml", "amber14/tip3pfb.xml"])
    pot = build_potential(top, config, data_root=FIXTURES)
    assert isinstance(pot, Potential)
    with pytest.raises(NotImplementedError, match="explicit solvent"):
        build_potential(top, config, data_root=FIXTURES, backend="native")


def test_force_groups_select_ase_and_native_refuses_them(built) -> None:
    """Force groups are an OpenMM concept: auto uses the ASE potential, native raises."""
    top, _ = built
    config = _config()
    assert isinstance(build_potential(top, config, data_root=FIXTURES, groups={0}), Potential)
    with pytest.raises(NotImplementedError, match="force groups"):
        build_potential(top, config, data_root=FIXTURES, groups={0}, backend="native")


def test_other_engines_and_unknown_backend(built) -> None:
    """An engine with no native scoring system stays off the native route; an unknown backend
    raises."""
    top, _ = built
    config = AwsemConfig(system="t", output_subdir="t", input_pdb="a.pdb")
    with pytest.raises(NotImplementedError, match="awsem"):
        build_potential(top, config, data_root=FIXTURES, backend="native")
    with pytest.raises(ValueError, match="backend must be"):
        build_potential(  # type: ignore[arg-type]
            top, _config(), data_root=FIXTURES, backend="torch"
        )


def test_auto_falls_back_to_ase_when_a_force_has_no_kernel(built, monkeypatch) -> None:
    """``auto`` takes the ASE potential when a force has no kernel; ``native`` re-raises."""
    top, _ = built

    def refuse(*args, **kwargs):
        raise UnsupportedForceError("no kernel for FooForce")

    monkeypatch.setattr(build_module, "_compile_spec", refuse)
    config = _config()
    assert isinstance(build_potential(top, config, data_root=FIXTURES), Potential)
    with pytest.raises(UnsupportedForceError, match="FooForce"):
        build_potential(top, config, data_root=FIXTURES, backend="native")


def test_no_data_root_is_defaulted(built, monkeypatch, tmp_path) -> None:
    """The native route scores without any data root and never reads the working directory."""
    top, pos = built
    monkeypatch.delenv("MD_DATA_ROOT", raising=False)
    monkeypatch.chdir(tmp_path)
    pot = build_potential(top, _config())
    assert isinstance(pot, NativePotential)
    assert torch.isfinite(pot(torch.tensor(pos)))
    with pytest.raises(ValueError, match="No data root"):
        build_potential(top, _config(), backend="ase")


@pytest.mark.parametrize(
    ("platform", "device"),
    [(None, None), ("CPU", "cpu"), ("Reference", "cpu"), ("OpenCL", "cpu"), ("CUDA", "cuda"),
     ("cuda:1", "cuda:1"), ("mps", "mps")],
)  # fmt: skip
def test_platform_names_map_to_torch_devices(platform, device) -> None:
    """The native route reads a platform name as a torch device and anything else as the CPU."""
    assert build_module._torch_device(platform) == device


def test_default_platform_follows_the_positions_device(built) -> None:
    """Without a ``platform`` the native potential pins no device (the ASE default is OpenMM's
    fastest platform, so pinning the CPU would move GPU positions to the host)."""
    top, _ = built
    pot = build_potential(top, _config(), data_root=FIXTURES)
    assert isinstance(pot, NativePotential) and pot._device is None
    assert build_potential(top, _config(), data_root=FIXTURES, platform="CPU")._device == (
        torch.device("cpu")
    )
