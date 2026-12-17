"""``build_spec``: a caller's all-atom topology parameterised by the config's engine, then compiled."""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("openmm", reason="requires the 'simulate' extra")
import openmm.app as app  # noqa: E402
import torch  # noqa: E402

from md_simulations.config.base import (  # noqa: E402
    AmberConfig,
    AwsemConfig,
    MartiniConfig,
    PureLiquidConfig,
)
from md_simulations.torch_potentials.build import build_spec  # noqa: E402
from md_simulations.torch_potentials.native import collate, energy, system_spec  # noqa: E402

from .parity import ENERGY_TOL, assert_parity  # noqa: E402

FORCEFIELD = ["amber14-all.xml", "implicit/gbn2.xml"]
FIXTURES = Path(__file__).resolve().parents[2] / "fixtures"


def _config(**fields) -> AmberConfig:
    """An AMBER config for a system named ``villin``, unconstrained unless a test says otherwise;
    scoring reads no input file."""
    options = dict(
        system="villin",
        output_subdir="villin",
        input_pdb="villin.pdb",
        forcefield=FORCEFIELD,
        constraints="none",
    )
    return AmberConfig(**{**options, **fields})


@pytest.fixture(scope="module")
def villin(fixture_systems):
    """The hydrogenated villin fixture: topology and its first conformer."""
    fixture = fixture_systems["villin-amber14-vac"]
    return fixture.topology, fixture.conformers[0]


def _bond_terms(spec) -> int:
    """Number of springs of the spec's ``HarmonicBondForce`` terms."""
    return sum(t.n_terms for t in spec.terms if t.kernel == "bonded" and t.meta["form"] == "bond")


def test_implicit_spec_covers_every_atom_and_xh_bond(villin) -> None:
    """The spec has one particle per topology atom and a spring per bond, hydrogens included."""
    topology, _ = villin
    spec = build_spec(_config(implicit_solvent=True), topology)
    assert spec.n_particles == topology.getNumAtoms() == spec.n_input
    assert spec.source is None
    assert _bond_terms(spec) == topology.getNumBonds()


def _hydrogen_bonds(topology) -> int:
    """Number of bonds of the topology with a hydrogen end."""
    return sum(1 for a, b in topology.bonds() if "H" in (a.element.symbol, b.element.symbol))


def test_scoring_follows_the_config_constraints(villin) -> None:
    """``hbonds`` drops exactly the X-H springs, ``allbonds`` every spring; the override restores them."""
    topology, _ = villin
    hydrogens = _hydrogen_bonds(topology)
    assert 0 < hydrogens < topology.getNumBonds()
    hbonds = _config(implicit_solvent=True, constraints="hbonds")
    allbonds = _config(implicit_solvent=True, constraints="allbonds")
    assert _bond_terms(build_spec(hbonds, topology)) == topology.getNumBonds() - hydrogens
    assert _bond_terms(build_spec(allbonds, topology)) == 0
    for config in (hbonds, allbonds):
        spec = build_spec(config, topology, constraints="none")
        assert _bond_terms(spec) == topology.getNumBonds()
    assert hbonds.constraints == "hbonds"  # the override never mutates the caller's config


def test_constraints_override_is_validated_and_engine_specific(villin) -> None:
    """An unknown value raises through the config; an engine without the setting refuses an override."""
    topology, _ = villin
    with pytest.raises(ValueError, match="constraints"):
        build_spec(_config(implicit_solvent=True), topology, constraints="bogus")
    awsem = AwsemConfig(system="t", output_subdir="t", input_pdb="a.pdb")
    with pytest.raises(ValueError, match="awsem"):
        build_spec(awsem, topology, constraints="none")


def test_scoring_system_constraints_and_box(villin) -> None:
    """The scoring system follows the config's constraints, has no periodic force and defaults to zero positions."""
    from md_simulations.engines import build_engine

    topology, _ = villin
    config = _config(implicit_solvent=True, constraints="hbonds")
    built, source = build_engine(config, ".", None).scoring_system(topology)
    assert source is None
    assert built.system.getNumConstraints() == _hydrogen_bonds(topology)
    free, _ = build_engine(_config(implicit_solvent=True), ".", None).scoring_system(topology)
    assert free.system.getNumConstraints() == 0
    assert not built.system.usesPeriodicBoundaryConditions()
    assert built.topology is topology
    assert len(built.positions) == topology.getNumAtoms()


def test_explicit_solvent_config_scores_in_vacuum(villin) -> None:
    """An explicit-solvent config gives the vacuum system: no GB force, no periodic force."""
    topology, pos = villin
    spec = build_spec(_config(implicit_solvent=False, forcefield=["amber14-all.xml"]), topology)
    assert not any(t.kernel == "custom_gb" for t in spec.terms)
    reference = system_spec(
        app.ForceField("amber14-all.xml").createSystem(
            topology, nonbondedMethod=app.NoCutoff, constraints=None, rigidWater=False
        )
    )
    x = torch.tensor(pos)
    torch.testing.assert_close(
        energy(x, collate([spec])), energy(x, collate([reference])), **ENERGY_TOL
    )


def test_implicit_spec_matches_openmm(villin) -> None:
    """The GBn2 spec equals OpenMM on the same system, force by force, on the same conformer."""
    from md_simulations.engines import build_engine

    topology, pos = villin
    config = _config(implicit_solvent=True, nonbonded_cutoff=1.0)
    built, _ = build_engine(config, ".", None).scoring_system(topology)
    assert_parity(built.system, pos, spec=build_spec(config, topology))


def test_accepts_mdtraj_topology(villin) -> None:
    """An mdtraj topology gives the same spec energy as the OpenMM one."""
    mdtraj = pytest.importorskip("mdtraj")
    topology, pos = villin
    config = _config(implicit_solvent=True)
    from_openmm = build_spec(config, topology)
    from_mdtraj = build_spec(config, mdtraj.Topology.from_openmm(topology))
    assert from_mdtraj.n_particles == from_openmm.n_particles
    x = torch.tensor(pos)
    torch.testing.assert_close(
        energy(x, collate([from_mdtraj])), energy(x, collate([from_openmm])), **ENERGY_TOL
    )


def test_topology_without_hydrogens_raises_the_template_error(villin) -> None:
    """Hydrogens are not added: a heavy-atom topology fails to match the force field's templates."""
    topology, pos = villin
    modeller = app.Modeller(topology, pos)
    modeller.delete([a for a in modeller.topology.atoms() if a.element.symbol == "H"])
    with pytest.raises(ValueError, match="No template found"):
        build_spec(_config(implicit_solvent=True), modeller.topology)


def test_positions_are_passed_through(villin) -> None:
    """Given positions reach the built system instead of the zero default."""
    from md_simulations.engines import build_engine

    topology, pos = villin
    built, _ = build_engine(_config(implicit_solvent=True), ".", None).scoring_system(topology, pos)
    assert np.array_equal(np.asarray(built.positions), pos)


@pytest.mark.parametrize(
    "config",
    [
        MartiniConfig(system="t", output_subdir="t", input_gro="a.gro", top="a.top"),
        PureLiquidConfig(system="t", output_subdir="t", input_pdb="a.pdb"),
    ],
    ids=["martini", "pure_liquid"],
)
def test_other_engines_raise_naming_the_engine(config, villin) -> None:
    """An engine that cannot parameterise a caller's topology raises ``NotImplementedError`` naming itself."""
    topology, _ = villin
    with pytest.raises(NotImplementedError, match=config.engine):
        build_spec(config, topology)


def test_engine_without_openmm_bridge_raises_naming_the_engine(villin) -> None:
    """cgschnet has no OpenMM engine (its spec arrives with C6), so it raises naming the engine."""
    from md_simulations.config import load_config

    topology, _ = villin
    config = load_config(FIXTURES / "trpcage-cgschnet.yaml")
    with pytest.raises(NotImplementedError, match="cgschnet"):
        build_spec(config, topology)


def test_missing_data_root_is_not_defaulted(villin, monkeypatch) -> None:
    """Without a root the engine gets ``None``, not the working directory, and AMBER still scores."""
    from md_simulations.torch_potentials.build import _openmm_engine

    monkeypatch.delenv("MD_DATA_ROOT", raising=False)
    config = _config(implicit_solvent=True)
    engine = _openmm_engine(config, None, needs_root=False)
    assert engine.data_root is None
    with pytest.raises(ValueError, match="No data root"):
        config.resolve(engine.data_root, config.input_pdb)
    assert config.resolve(None, "/abs/villin.pdb").is_absolute()
    topology, _ = villin
    assert build_spec(config, topology).n_particles == topology.getNumAtoms()
