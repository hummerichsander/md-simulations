from collections.abc import Callable
from pathlib import Path

import numpy as np
import openmm
import openmm.app as app
import openmm.unit as unit
import pytest

from md_simulations.engines.amber import AmberEngine, resolve_constraints


def test_every_scheme_maps_to_openmms_constant() -> None:
    """hbonds and allbonds become OpenMM's own constants, and none becomes no constraints."""
    assert resolve_constraints("hbonds") is app.HBonds
    assert resolve_constraints("allbonds") is app.AllBonds
    assert resolve_constraints("none") is None


def test_an_unknown_scheme_raises() -> None:
    """A scheme outside the three is an error naming it, not a silent default."""
    with pytest.raises(ValueError, match="hangles"):
        resolve_constraints("hangles")  # type: ignore[arg-type]


def test_the_constraint_count_follows_the_scheme(ala3_amber: Callable[..., AmberEngine]) -> None:
    """None leaves no constraint, hbonds fixes the X-H bonds, and allbonds fixes those and the heavy-atom ones."""
    counts = {
        kind: ala3_amber(kind).build_system().system.getNumConstraints()
        for kind in ("none", "hbonds", "allbonds")
    }
    assert counts["none"] == 0
    assert 0 < counts["hbonds"] < counts["allbonds"]


def test_explicit_solvent_adds_water_in_a_periodic_box(
    ala3_amber: Callable[..., AmberEngine],
) -> None:
    """Without implicit solvent the build is solvated, periodic and PME, so it holds more than the peptide."""
    implicit = ala3_amber().build_system()
    explicit = ala3_amber(
        implicit_solvent=False,
        forcefield=["amber14-all.xml", "amber14/tip3pfb.xml"],
        nonbonded_cutoff=0.8,
        padding=0.6,
    ).build_system()

    assert explicit.system.usesPeriodicBoundaryConditions()
    assert not implicit.system.usesPeriodicBoundaryConditions()
    assert explicit.system.getNumParticles() > 10 * implicit.system.getNumParticles()
    assert {r.name for r in explicit.topology.residues()} >= {"HOH"}


def test_scoring_adds_no_atoms_and_no_box(ala3_amber: Callable[..., AmberEngine]) -> None:
    """The scoring system keeps the caller's atoms in order, has no box and no map, and defaults to zero positions."""
    topology = ala3_amber().build_system().topology
    built, source = ala3_amber().scoring_system(topology)

    assert built.system.getNumParticles() == topology.getNumAtoms()
    assert not built.system.usesPeriodicBoundaryConditions()
    assert source is None
    positions = np.asarray(built.positions.value_in_unit(unit.nanometer))
    assert positions.shape == (topology.getNumAtoms(), 3)
    assert not positions.any()


def test_scoring_system_has_the_energy_of_the_engines_own(
    ala3_amber: Callable[..., AmberEngine],
) -> None:
    """Scoring a built topology reproduces the engine's own system: same energy at the same positions, in any scheme.

    It exists because a scoring system that differs by a force or a constraint still returns a plausible energy."""
    for constraints in ("hbonds", "none"):
        own = ala3_amber(constraints).build_system()
        scored, _ = ala3_amber(constraints).scoring_system(own.topology, own.positions)

        assert scored.system.getNumConstraints() == own.system.getNumConstraints()
        energies = []
        for built in (own, scored):
            context = openmm.Context(
                built.system,
                openmm.VerletIntegrator(0.001),
                openmm.Platform.getPlatformByName("Reference"),
            )
            context.setPositions(built.positions)
            energies.append(
                context.getState(getEnergy=True)
                .getPotentialEnergy()
                .value_in_unit(unit.kilojoule_per_mole)
            )
        assert energies[0] == pytest.approx(energies[1], rel=1e-9)


def test_an_explicit_solvent_config_scores_in_vacuum_under_its_constraints_at_the_given_positions(
    ala3_amber: Callable[..., AmberEngine],
) -> None:
    """Scoring ignores the water and box an explicit-solvent config asks for, keeps its constraints and the positions.

    It exists because a scoring system that solvated or dropped a constraint still returns a plausible energy."""
    own = ala3_amber("hbonds").build_system()
    built, _ = ala3_amber(
        "hbonds", implicit_solvent=False, forcefield=["amber14-all.xml", "amber14/tip3pfb.xml"]
    ).scoring_system(own.topology, own.positions)

    assert built.system.getNumParticles() == own.topology.getNumAtoms()
    assert not built.system.usesPeriodicBoundaryConditions()
    assert "CustomGBForce" not in {type(f).__name__ for f in built.system.getForces()}
    assert 0 < built.system.getNumConstraints() == own.system.getNumConstraints()
    given = np.asarray(own.positions.value_in_unit(unit.nanometer))
    assert np.array_equal(np.asarray(built.positions.value_in_unit(unit.nanometer)), given)


def test_scoring_a_topology_without_hydrogens_raises(
    ala3_amber: Callable[..., AmberEngine], tmp_path: Path
) -> None:
    """Hydrogens are not added when scoring, so the heavy-atom topology fails OpenMM's template match."""
    heavy = app.PDBFile(str(tmp_path / "ala3.pdb")).topology
    with pytest.raises(ValueError, match="template"):
        ala3_amber().scoring_system(heavy)
