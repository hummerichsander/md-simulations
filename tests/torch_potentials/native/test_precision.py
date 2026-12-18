"""``precision="mixed"``: the four pair kernels in float32 from float64 distances, float64 totals.

The tolerances are the maximum measured on the fixtures below, rounded up (``docs/potentials.md``).
Parity at ``test_parity.py``'s tolerances is a statement about ``"double"`` only. The near-clash
conformer (index 3 of every fixture) is left out of those: its energies reach 1e11 kJ/mol, where
float32's relative 6e-8 is an absolute error no tolerance of this size covers; it gets a relative one."""

import logging
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("openmm", reason="requires the 'simulate' extra")
import mdtraj as md  # noqa: E402
import openmm.app as app  # noqa: E402
import torch  # noqa: E402

from md_simulations.config.base import AmberConfig, AwsemConfig  # noqa: E402
from md_simulations.engines.awsem import _patch_openawsem_imports  # noqa: E402
from md_simulations.torch_potentials import NativePotential, build_potential  # noqa: E402
from md_simulations.torch_potentials.build import _compile_spec, _scoring_system  # noqa: E402
from md_simulations.torch_potentials.native import collate, system_spec  # noqa: E402
from md_simulations.torch_potentials.native.batch import PAIR_KERNELS  # noqa: E402

ENERGY_ATOL = 0.004  # kJ/mol: measured at most 3.2e-3 (villin GBn2); the target is below 0.02
FORCE_ATOL = 0.03  # kJ/mol/nm: measured at most 2.4e-2 (villin), on forces up to 1e5
CLASH_RTOL = 2e-6  # of the near-clash energy: measured at most 9.1e-7 (ala2, 1e11 kJ/mol)
HESSIAN_RTOL = 1e-6  # of the Hessian-vector product's norm: measured 1.3e-8 (villin GBn2)
PHYSICAL = slice(0, 3)  # conformers 0..2: the input and its two Gaussian perturbations
CLASH = slice(3, 4)  # conformer 3: the near clash
FIXTURES = Path(__file__).resolve().parents[2] / "fixtures"
FIXTURE_NAMES = (
    "ala2-amber14-vac",
    "ala2-amber14-obc2",
    "ala2-amber14-cut-switch",
    "villin-amber14-vac",
    "villin-amber14-gbn2",
    "villin-amber19-vac",
    "villin-charmm36-vac",
)


def _pair(spec, topology):
    """A double and a mixed ``NativePotential`` of one spec."""
    return NativePotential(spec, topology), NativePotential(spec, topology, precision="mixed")


def _errors(double, mixed, x):
    """Largest ``|dE|`` and ``|dF|`` between the two potentials on frames ``x``."""
    e_d, e_m = double(x), mixed(x)
    f_d, f_m = double.forces(x), mixed.forces(x)
    return (e_d - e_m).abs().max().item(), (f_d - f_m).abs().max().item()


@pytest.fixture(scope="module")
def villin_obc2(fixture_systems):
    """Villin with AMBER14 and OBC2 (not a parity fixture): topology and conformers."""
    base = fixture_systems["villin-amber14-vac"]
    system = app.ForceField("amber14-all.xml", "implicit/obc2.xml").createSystem(
        base.topology, nonbondedMethod=app.NoCutoff, constraints=None, rigidWater=False
    )
    return system, base.topology, base.conformers


@pytest.fixture(scope="module")
def awsem(fixture_systems):
    """The AWSEM bead system of villin: ``(spec, mdtraj topology, conformers)``."""
    pytest.importorskip("Bio", reason="requires the 'awsem' extra")
    _patch_openawsem_imports()
    pytest.importorskip("openawsem", reason="requires the 'awsem' extra")
    fixture = fixture_systems["villin-amber14-vac"]
    config = AwsemConfig(
        system="villin", output_subdir="villin", input_pdb="a.pdb", use_helical=True
    )
    built, source, topology = _scoring_system(
        config, fixture.topology, fixture.conformers[0], None, True
    )
    spec = _compile_spec(built, source, topology)
    return spec, md.Topology.from_openmm(fixture.topology), fixture.conformers


@pytest.mark.parametrize("name", FIXTURE_NAMES)
def test_mixed_stays_within_tolerance_of_double(fixture_systems, name) -> None:
    """Energies and forces of every physical conformer agree with float64 to the stated tolerance."""
    fixture = fixture_systems[name]
    double, mixed = _pair(system_spec(fixture.system), md.Topology.from_openmm(fixture.topology))
    x = torch.tensor(fixture.conformers[PHYSICAL])
    d_e, d_f = _errors(double, mixed, x)
    assert d_e < ENERGY_ATOL and d_f < FORCE_ATOL


@pytest.mark.parametrize("name", FIXTURE_NAMES)
def test_near_clash_energy_keeps_a_float32_relative_error(fixture_systems, name) -> None:
    """On the near-clash conformer the mixed energy is within ``CLASH_RTOL`` of float64, relatively."""
    fixture = fixture_systems[name]
    double, mixed = _pair(system_spec(fixture.system), md.Topology.from_openmm(fixture.topology))
    x = torch.tensor(fixture.conformers[CLASH])
    e_d = double(x)
    assert ((mixed(x) - e_d).abs() / e_d.abs()).max().item() < CLASH_RTOL


def test_villin_obc2_and_awsem_stay_within_tolerance(villin_obc2, awsem) -> None:
    """Villin OBC2 (a ``CustomGBForce`` with the OBC2 expressions) and AWSEM (contact, burial and
    hydrogen-bond forces) agree with float64 too."""
    system, topology, conformers = villin_obc2
    double, mixed = _pair(system_spec(system), md.Topology.from_openmm(topology))
    x = torch.tensor(conformers[PHYSICAL])
    d_e, d_f = _errors(double, mixed, x)
    assert d_e < ENERGY_ATOL and d_f < FORCE_ATOL
    spec, top, conformers = awsem
    double, mixed = _pair(spec, top)
    d_e, d_f = _errors(double, mixed, torch.tensor(conformers[PHYSICAL]))
    assert d_e < ENERGY_ATOL and d_f < FORCE_ATOL


def test_energies_and_forces_are_float64_and_double_backward_works(fixture_systems) -> None:
    """The result and the forces are float64 and the force has a second derivative, close to float64's."""
    fixture = fixture_systems["villin-amber14-gbn2"]
    double, mixed = _pair(system_spec(fixture.system), md.Topology.from_openmm(fixture.topology))
    x = torch.tensor(fixture.conformers[:1])
    assert mixed(x).dtype == torch.float64 and mixed.forces(x).dtype == torch.float64
    v = torch.randn(x.shape, generator=torch.Generator().manual_seed(0), dtype=torch.float64)

    def hessian_vector(potential):
        y = x.clone().requires_grad_(True)
        (grad,) = torch.autograd.grad(potential(y).sum(), y, create_graph=True)
        (hv,) = torch.autograd.grad((grad * v).sum(), y)
        return hv

    hv_d, hv_m = hessian_vector(double), hessian_vector(mixed)
    assert hv_m.dtype == torch.float64 and torch.isfinite(hv_m).all()
    rel = ((hv_m - hv_d).norm() / hv_d.norm()).item()
    assert rel < HESSIAN_RTOL


@pytest.mark.parametrize("which", ["villin-amber14-gbn2", "awsem"])
def test_translating_by_ten_nanometres_costs_no_precision(fixture_systems, awsem, which) -> None:
    """Distances come from float64 positions, so a 10 nm offset moves the mixed energy as far as it
    moves the double one, to within the tolerance (AWSEM's own energy is not translation invariant on
    the bead system: OpenMM's Reference platform shows the same 0.077 kJ/mol shift)."""
    if which == "awsem":
        spec, top, conformers = awsem
    else:
        fixture = fixture_systems[which]
        spec, top = system_spec(fixture.system), md.Topology.from_openmm(fixture.topology)
        conformers = fixture.conformers
    double, mixed = _pair(spec, top)
    x = torch.tensor(conformers[:1])
    shifted = x + torch.tensor([10.0, -10.0, 10.0], dtype=torch.float64)
    moved_mixed = (mixed(shifted) - mixed(x)).item()
    moved_double = (double(shifted) - double(x)).item()
    assert abs(moved_mixed - moved_double) < ENERGY_ATOL
    assert abs(mixed(shifted).item() - double(shifted).item()) < ENERGY_ATOL


def test_a_large_batch_accumulates_in_float64(fixture_systems) -> None:
    """256 samples in one pass stay within the single-sample tolerance of float64."""
    fixture = fixture_systems["ala2-amber14-obc2"]
    double, mixed = _pair(system_spec(fixture.system), md.Topology.from_openmm(fixture.topology))
    rng = np.random.default_rng(5)
    base = fixture.conformers[0]
    x = torch.tensor(base + rng.normal(0.0, 0.01, size=(256, *base.shape)))
    d_e, d_f = _errors(double, mixed, x)
    assert d_e < ENERGY_ATOL and d_f < FORCE_ATOL


def test_collate_casts_only_the_pair_kernels(fixture_systems) -> None:
    """``pair_dtype`` reaches the parameters of the four pair kernels and nothing else."""
    fixture = fixture_systems["villin-amber14-gbn2"]
    collated = collate([system_spec(fixture.system)], pair_dtype=torch.float32)
    seen = set()
    for kernel, term in collated.groups.values():
        seen.add(kernel)
        floating = [t for part in (term.particle, term.params) for t in part.values()]
        want = torch.float32 if kernel in PAIR_KERNELS else torch.float64
        assert floating and all(t.dtype == want for t in floating if t.is_floating_point()), kernel
    assert {"nonbonded", "custom_gb"} <= seen and seen - PAIR_KERNELS
    assert collated.input.size == 1


def test_a_pair_group_without_floating_parameters_evaluates_in_the_pair_dtype(awsem) -> None:
    """AWSEM's interaction-group ``CustomNonbondedForce`` has only boolean particle sets; ``collate``
    still gives it ``pair_dtype``, as every pair group, and the other groups keep ``dtype``."""
    spec, _, _ = awsem
    groups = collate([spec], pair_dtype=torch.float32).groups.values()
    assert "custom_nonbonded" in {kernel for kernel, _ in groups}
    for kernel, term in groups:
        assert term.dtype == (torch.float32 if kernel in PAIR_KERNELS else torch.float64), kernel


def test_default_is_double_and_mixed_needs_float64(fixture_systems) -> None:
    """The default is ``"double"`` (identical to the explicit option); float32 and an unknown value raise."""
    fixture = fixture_systems["ala2-amber14-obc2"]
    spec, top = system_spec(fixture.system), md.Topology.from_openmm(fixture.topology)
    x = torch.tensor(fixture.conformers[:2])
    assert torch.equal(
        NativePotential(spec, top)(x), NativePotential(spec, top, precision="double")(x)
    )
    mixed = NativePotential(spec, top, precision="mixed")
    with pytest.raises(ValueError, match="precision='mixed'"):
        mixed(x.to(torch.float32))
    with pytest.raises(ValueError, match="precision='mixed'"):
        mixed.to(dtype=torch.float32)
    with pytest.raises(ValueError, match="precision='mixed'"):
        NativePotential(spec, top, dtype=torch.float32, precision="mixed")
    with pytest.raises(ValueError, match="precision must be"):
        NativePotential(spec, top, precision="half")  # type: ignore[arg-type]


def test_build_potential_takes_precision_on_the_native_route_only() -> None:
    """``precision="mixed"`` builds a mixed native potential and raises on the ASE route."""
    config = AmberConfig(
        system="ala2",
        output_subdir="ala2",
        input_pdb="ala2.pdb",
        forcefield=["amber14-all.xml", "implicit/gbn2.xml"],
        implicit_solvent=True,
    )
    from md_simulations.engines import build_engine

    system = build_engine(config, FIXTURES, logging.getLogger("test")).build_system()
    top = md.Topology.from_openmm(system.topology)
    mixed = build_potential(top, config, FIXTURES, precision="mixed")
    assert isinstance(mixed, NativePotential)
    assert (
        build_potential(top, config, FIXTURES, precision="double")(
            torch.zeros(top.n_atoms, 3, dtype=torch.float64) + torch.rand(top.n_atoms, 3)
        ).dtype
        == torch.float64
    )
    with pytest.raises(ValueError, match="precision='mixed'"):
        build_potential(top, config, FIXTURES, backend="ase", precision="mixed")
    with pytest.raises(ValueError, match="precision must be"):
        build_potential(top, config, FIXTURES, precision="half")  # type: ignore[arg-type]
