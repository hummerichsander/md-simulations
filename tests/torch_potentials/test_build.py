"""``build``: a simulation config turned into a spec, a calculator or a potential.

The calculator and per-force tests stub the engine to a self-contained two-particle system, so they
need no force-field files; the routing tests run on the ala2 fixture, whose ``tests/fixtures``
directory serves as the data root."""

from pathlib import Path

import mdtraj as md
import numpy as np
import openmm
import openmm.app as app
import openmm.unit as unit
import pytest
import torch
from openmm import Vec3

from md_simulations import engines
from md_simulations.cgschnet.potential import CGSchNetPotential
from md_simulations.config.base import (
    AmberConfig,
    AwsemConfig,
    CGSchNetConfig,
    GromacsNativeConfig,
)
from md_simulations.engines.base import BuiltSystem, Engine, OpenMMEngine
from md_simulations.torch_potentials import (
    MappedPotential,
    NativePotential,
    Potential,
    build,
    build_potential,
)

_POS_NM = np.array([[0.0, 0.0, 0.0], [0.17, 0.01, 0.0]])
_CGSCHNET = CGSchNetConfig(
    system="t",
    output_subdir="t",
    input_pdb="a.pdb",
    model_file="m.pt",
    configurations_file="c.pt",
)
_AWSEM = AwsemConfig(system="t", output_subdir="t", input_pdb="a.pdb")
_EXPLICIT = AmberConfig(
    system="t",
    output_subdir="t",
    input_pdb="a.pdb",
    forcefield=["amber14-all.xml"],
    implicit_solvent=False,
)


def _diatomic_system(with_second_bond: bool = False) -> tuple[app.Topology, openmm.System]:
    """A two-oxygen stiff-harmonic system (no data files needed).

    :param with_second_bond: Add a nonbonded force and a second bond force, so a per-force split has parts.
    :return: ``(topology, system)`` for the diatomic."""
    topology = app.Topology()
    residue = topology.addResidue("OO2", topology.addChain())
    oxygen = app.Element.getBySymbol("O")
    topology.addAtom("O1", oxygen, residue)
    topology.addAtom("O2", oxygen, residue)

    system = openmm.System()
    system.addParticle(16.0)
    system.addParticle(16.0)
    bond = openmm.HarmonicBondForce()
    bond.addBond(0, 1, 0.15, 4.0e5)
    system.addForce(bond)
    if with_second_bond:
        nonbonded = openmm.NonbondedForce()
        nonbonded.addParticle(0.0, 0.3, 0.5)
        nonbonded.addParticle(0.0, 0.3, 0.5)
        system.addForce(nonbonded)
        extra = openmm.HarmonicBondForce()
        extra.addBond(0, 1, 0.20, 1.0e4)
        system.addForce(extra)
    return topology, system


class _DiatomicEngine(OpenMMEngine):
    """OpenMM engine yielding the diatomic ``BuiltSystem`` (three forces when ``with_second_bond``)."""

    with_second_bond = False

    def build_system(self) -> BuiltSystem:
        topology, system = _diatomic_system(self.with_second_bond)
        return BuiltSystem(topology, system, [Vec3(*row) for row in _POS_NM] * unit.nanometer)


class _ThreeForceEngine(_DiatomicEngine):
    """The diatomic with a second bond force and a nonbonded force."""

    with_second_bond = True


class _NotOpenMMEngine(Engine):
    """A non-OpenMM engine (has no calculator bridge)."""

    def run(self) -> Path:
        raise NotImplementedError


def _stub(monkeypatch, engine_class: type[Engine]) -> None:
    """Make ``engines.build_engine`` return ``engine_class``."""
    monkeypatch.setattr(
        engines,
        "build_engine",
        lambda config, data_root, logger: engine_class(config, data_root, logger),
    )


@pytest.fixture
def diatomic_config() -> AmberConfig:
    """An AMBER config whose engine the stubs replace."""
    return AmberConfig(system="t", output_subdir="t", input_pdb="a.pdb")


@pytest.fixture
def ala2_spec_topology(fixture_systems) -> app.Topology:
    """The OpenMM topology of the hydrogenated ala2 fixture."""
    return fixture_systems["ala2-amber14-vac"].topology


def test_spec_follows_the_configs_constraints_and_never_defaults_a_data_root(
    ala2_spec_topology, ala2_config, monkeypatch
) -> None:
    """``build_spec`` makes one non-periodic particle per atom, drops the springs the config constrains and needs no data root."""
    top = ala2_spec_topology
    n_bonds = top.getNumBonds()
    n_xh = sum(1 for a, b in top.bonds() if "H" in (a.element.symbol, b.element.symbol))

    def springs(config, **kwargs) -> int:
        spec = build.build_spec(config, top, **kwargs)
        assert spec.n_particles == top.getNumAtoms()
        return sum(
            t.n_terms for t in spec.terms if t.kernel == "bonded" and t.meta["form"] == "bond"
        )

    assert 0 < n_xh < n_bonds
    assert springs(ala2_config()) == n_bonds
    assert springs(ala2_config(constraints="hbonds")) == n_bonds - n_xh
    assert springs(ala2_config(constraints="allbonds")) == 0
    assert springs(ala2_config(constraints="hbonds"), constraints="none") == n_bonds

    monkeypatch.delenv("MD_DATA_ROOT", raising=False)
    config = ala2_config()
    engine = build._openmm_engine(config, None, needs_root=False)
    built, _ = engine.scoring_system(top)
    assert engine.data_root is None
    assert not built.system.usesPeriodicBoundaryConditions()
    with pytest.raises(ValueError, match="No data root"):
        config.resolve(engine.data_root, config.input_pdb)


def test_auto_routes_amber_implicit_solvent_to_native_and_the_rest_elsewhere(
    ala2_built, ala2_config, fixtures_dir, monkeypatch
) -> None:
    """Auto takes the native route for AMBER implicit solvent, ASE for a force-group selection, cgschnet its own."""
    top, _ = ala2_built
    seen = {}
    monkeypatch.setattr(
        CGSchNetPotential,
        "from_config",
        classmethod(lambda cls, *args, **kwargs: seen.update(kwargs) or "potential"),
    )

    assert isinstance(build_potential(top, ala2_config(), fixtures_dir), NativePotential)
    assert isinstance(
        build_potential(top, ala2_config(), fixtures_dir, groups={0}, platform="Reference"),
        Potential,
    )
    assert build_potential(None, _CGSCHNET, fixtures_dir, fast_forces=False) == "potential"
    assert seen["fast_forces"] is False
    build_potential(None, _CGSCHNET, fixtures_dir)
    assert seen["fast_forces"] is None


def test_the_native_and_ase_routes_agree_when_forced(ala2_built, ala2_config, fixtures_dir) -> None:
    """``backend="native"`` and ``backend="ase"`` force a route and give the same energy."""
    top, positions = ala2_built
    config = ala2_config()

    native = build_potential(top, config, fixtures_dir, backend="native")
    ase = build_potential(top, config, fixtures_dir, backend="ase", platform="Reference")
    x = torch.tensor(positions)

    assert isinstance(native, NativePotential) and isinstance(ase, Potential)
    assert torch.allclose(native(x), ase(x), rtol=0, atol=1e-6)


def test_calculator_matches_a_plain_openmm_context(
    monkeypatch, tmp_path: Path, write_yaml, diatomic_config
) -> None:
    """``build_calculator`` loads a config object, ``str`` or ``Path``, and its energy and forces are OpenMM's."""
    _stub(monkeypatch, _DiatomicEngine)
    path = write_yaml(
        {"engine": "amber", "system": "t", "output_subdir": "t", "input_pdb": "a.pdb"}
    )
    topology, system = _diatomic_system()
    top = md.Topology.from_openmm(topology)
    ref = openmm.Context(system, openmm.VerletIntegrator(0.001))
    ref.setPositions(_POS_NM * unit.nanometer)
    state = ref.getState(getEnergy=True, getForces=True)
    e_ref = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    unit_force = unit.kilojoule_per_mole / unit.nanometer
    f_ref = state.getForces(asNumpy=True).value_in_unit(unit_force)

    for config in (diatomic_config, path, str(path)):
        pot = Potential(top, build.build_calculator(config, data_root=tmp_path))
        x = torch.tensor(_POS_NM, requires_grad=True)
        energy = pot(x)
        energy.backward()
        assert np.isclose(energy.item(), e_ref, atol=1e-4)
        np.testing.assert_allclose(-x.grad.numpy(), f_ref, atol=1e-4)


def test_terms_are_named_after_their_forces_and_sum_to_the_total(
    monkeypatch, tmp_path: Path, diatomic_config
) -> None:
    """Per-force potentials carry their force's name, repeats suffixed, and sum to ``build_potential``."""
    _stub(monkeypatch, _ThreeForceEngine)
    topology, _ = _diatomic_system(with_second_bond=True)
    top = md.Topology.from_openmm(topology)

    terms = build.build_potential_terms(top, diatomic_config, data_root=tmp_path)
    total = build_potential(top, diatomic_config, tmp_path, backend="ase")

    x = torch.tensor(_POS_NM)
    parts = {name: pot(x).item() for name, pot in terms.items()}
    assert list(terms) == ["HarmonicBondForce", "NonbondedForce", "HarmonicBondForce#2"]
    assert all(isinstance(pot, Potential) for pot in terms.values())
    assert np.isclose(sum(parts.values()), total(x).item(), atol=1e-6)
    assert not np.isclose(parts["HarmonicBondForce"], total(x).item())


def test_virtual_hydrogens_wrap_the_route_in_a_mapped_potential(
    ala2_built, ala2_config, fixtures_dir
) -> None:
    """``hydrogens="virtual"`` wraps either route over the heavy atoms; constrained and free bonds score alike."""
    top, positions = ala2_built
    heavy = [i for i, a in enumerate(top.atoms) if a.element.symbol != "H"]

    native = build_potential(top, ala2_config(), fixtures_dir, hydrogens="virtual")
    ase = build_potential(
        top, ala2_config(), fixtures_dir, hydrogens="virtual", backend="ase", platform="Reference"
    )
    constrained = build_potential(
        top, ala2_config(constraints="hbonds"), fixtures_dir, hydrogens="virtual"
    )
    x = torch.tensor(positions[heavy])

    assert isinstance(native, MappedPotential) and isinstance(native.inner, NativePotential)
    assert isinstance(ase, MappedPotential) and isinstance(ase.inner, Potential)
    assert native.input_atoms.tolist() == heavy
    assert (
        type(build_potential(top, ala2_config(), fixtures_dir, hydrogens=None)) is NativePotential
    )
    # placed at the constrained length, the dropped X-H springs would have added zero
    assert torch.allclose(constrained(x), native(x), rtol=0, atol=1e-8)


@pytest.mark.parametrize(
    ("options", "error", "match"),
    [
        ({"backend": "dense"}, ValueError, "backend must be"),
        ({"hydrogens": "real"}, ValueError, "hydrogens must be"),
        ({"precision": "half"}, ValueError, "precision must be"),
        ({"hydrogens": "virtual", "rotors": "minimize"}, ValueError, "rotors must be"),
        ({"hydrogens": "virtual", "config": _AWSEM}, ValueError, "needs engine 'amber'"),
        ({"constraints": "sometimes"}, ValueError, "constraints"),
        ({"config": _AWSEM, "constraints": "none"}, ValueError, "no 'constraints' setting"),
        ({"backend": "native", "config": _EXPLICIT}, NotImplementedError, "explicit solvent"),
        ({"backend": "ase", "precision": "mixed"}, ValueError, "precision='mixed'"),
        ({"backend": "ase", "compile": True}, ValueError, "compile=True"),
        ({"config": _CGSCHNET, "compile": True}, ValueError, "compile=True"),
        ({"fast_forces": True}, ValueError, "fast_forces=True"),
        ({"backend": "native", "groups": {0}}, NotImplementedError, "cannot score this config"),
    ],
)
def test_a_request_the_route_cannot_honour_raises(
    ala2_built, ala2_config, fixtures_dir, options, error, match
) -> None:
    """Each unknown value, native-only option on another route, and uncovered native request raises, naming it."""
    top, _ = ala2_built
    options = {"config": ala2_config(), **options}

    with pytest.raises(error, match=match):
        build_potential(top, data_root=fixtures_dir, **options)


def test_an_engine_without_an_openmm_bridge_raises_naming_it(monkeypatch, tmp_path: Path) -> None:
    """``build_calculator`` and ``build_potential_terms`` raise ``NotImplementedError`` naming a non-OpenMM engine."""
    _stub(monkeypatch, _NotOpenMMEngine)
    top = md.Topology.from_openmm(_diatomic_system()[0])
    config = GromacsNativeConfig(
        system="t", output_subdir="t", input_gro="a.gro", top="a.top", mdp="m.mdp"
    )

    with pytest.raises(NotImplementedError, match="gromacs_native"):
        build.build_calculator(config, data_root=tmp_path)
    with pytest.raises(NotImplementedError, match="gromacs_native"):
        build.build_potential_terms(top, config, data_root=tmp_path)
