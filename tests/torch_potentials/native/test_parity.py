"""Parity of the native torch path with OpenMM, force by force, on the shared fixture systems.

One case per (fixture system, force class); a class (or force configuration) without a kernel is skipped by name, so the
skip list is the to-do list of the kernel tickets."""

import numpy as np
import pytest

pytest.importorskip("openmm", reason="requires the 'simulate' extra")

from md_simulations.torch_potentials.native import (  # noqa: E402
    UnsupportedForceError,
    kernel_for,
    system_spec,
)

from .parity import (  # noqa: E402
    BUILD_SECONDS,
    assert_batch_invariance,
    assert_double_backward,
    assert_parity,
    build_fixture_systems,
    openmm_terms,
    subsystem,
)

# GBn2's neck term is a ``step`` of the pair distance: on villin's input conformer a pair sits within 1e-6 nm of its
# jump, so the default central difference straddles it (the Hessian product itself agrees to 5e-5 at 1e-7).
DOUBLE_BACKWARD_STEP = {"villin-amber14-gbn2": 1e-7}


def _cases() -> list:
    """One ``(system name, force class)`` parameter per distinct class of each fixture system."""
    cases = []
    for name, fixture in build_fixture_systems().items():
        classes = dict.fromkeys(type(f).__name__ for f in fixture.system.getForces())
        cases.extend(pytest.param(name, cls, id=f"{name}-{cls}") for cls in classes)
    return cases


def _covered(fixture_systems: dict) -> dict:
    """The specs of the fixture systems whose every force has a kernel."""
    specs = {}
    for name, fixture in fixture_systems.items():
        try:
            specs[name] = system_spec(fixture.system)
        except UnsupportedForceError:
            pass
    return specs


@pytest.mark.parametrize(("name", "class_name"), _cases())
def test_force_parity(fixture_systems, name, class_name):
    """Energy and forces of one force class equal OpenMM's on every conformer, twice differentiable."""
    try:
        kernel_for(class_name)
    except UnsupportedForceError:
        pytest.skip(f"no kernel for {class_name}")
    fixture = fixture_systems[name]
    try:
        spec = system_spec(subsystem(fixture.system, class_name))
    except UnsupportedForceError as error:
        pytest.skip(str(error))
    for pos in fixture.conformers:
        assert_parity(fixture.system, pos, class_name, spec=spec)
    if spec.terms:
        step = DOUBLE_BACKWARD_STEP.get(name, 1e-6)
        assert_double_backward(spec, fixture.conformers[0], step=step)


def test_fixture_systems_are_what_the_ticket_says(fixture_systems):
    """The systems are unconstrained, non-periodic, free of water and ions, with four conformers."""
    assert set(fixture_systems) == set(BUILD_SECONDS)
    for name, fixture in fixture_systems.items():
        n = fixture.system.getNumParticles()
        assert fixture.system.getNumConstraints() == 0, name
        assert not fixture.system.usesPeriodicBoundaryConditions(), name
        assert fixture.conformers.shape == (4, n, 3), name
        assert {r.name.upper() for r in fixture.topology.residues()}.isdisjoint(
            {"HOH", "WAT", "CL", "NA"}
        ), name
        assert np.isfinite(fixture.conformers).all(), name


def test_clash_conformer_is_close(fixture_systems):
    """The last conformer has a pair of heavy atoms 0.12 nm apart that the others do not."""
    fixture = fixture_systems["villin-amber14-vac"]
    heavy = [a.index for a in fixture.topology.atoms() if a.element.symbol != "H"]

    def closest(pos):
        d = np.linalg.norm(pos[heavy][:, None] - pos[heavy][None], axis=-1)
        bonded = np.zeros_like(d, dtype=bool)
        index = {a: k for k, a in enumerate(heavy)}
        for a, b in fixture.topology.bonds():
            if a.index in index and b.index in index:
                bonded[index[a.index], index[b.index]] = bonded[index[b.index], index[a.index]] = (
                    True
                )
        d[bonded | np.eye(len(heavy), dtype=bool)] = np.inf
        return d.min()

    assert closest(fixture.conformers[3]) == pytest.approx(0.12, abs=1e-9)
    assert closest(fixture.conformers[0]) > 0.12


def test_fixture_build_time():
    """Building all fixture systems took under 30 s."""
    assert sum(BUILD_SECONDS.values()) < 30.0


def test_reference_terms_sum_to_the_whole_system(fixture_systems):
    """The per-force OpenMM energies sum to the system's energy (each force in its own group)."""
    import openmm

    fixture = fixture_systems["ala2-amber14-vac"]
    pos = fixture.conformers[0]
    terms = openmm_terms(fixture.system, pos)
    assert len(terms) == fixture.system.getNumForces()
    context = openmm.Context(
        fixture.system,
        openmm.VerletIntegrator(0.001),
        openmm.Platform.getPlatformByName("Reference"),
    )
    context.setPositions(pos)
    whole = (
        context.getState(getEnergy=True)
        .getPotentialEnergy()
        .value_in_unit(openmm.unit.kilojoule_per_mole)
    )
    assert sum(e for _, e, _ in terms) == pytest.approx(whole, rel=1e-9)


def test_batch_invariance(fixture_systems):
    """A batch of every fully covered fixture system equals each alone and any reordering."""
    specs = _covered(fixture_systems)
    if not specs:
        pytest.skip("no fixture system has a kernel for every force")
    assert_batch_invariance(
        list(specs.values()), [fixture_systems[name].conformers[1] for name in specs]
    )


@pytest.mark.parametrize("name", list(build_fixture_systems()))
def test_double_backward(fixture_systems, name):
    """A fully covered fixture system's force is differentiable a second time."""
    spec = _covered({name: fixture_systems[name]}).get(name)
    if spec is None:
        pytest.skip(f"no kernel for every force of {name}")
    step = DOUBLE_BACKWARD_STEP.get(name, 1e-6)
    assert_double_backward(spec, fixture_systems[name].conformers[0], step=step)


def test_reference_places_virtual_sites():
    """A force class subset keeps the virtual sites, and OpenMM places them from their parents."""
    import openmm

    system = openmm.System()
    for mass in (1.0, 1.0, 0.0):
        system.addParticle(mass)
    system.setVirtualSite(2, openmm.TwoParticleAverageSite(0, 1, 0.5, 0.5))
    bond = openmm.HarmonicBondForce()
    bond.addBond(0, 2, 0.0, 100.0)
    system.addForce(bond)
    system.addForce(openmm.CMMotionRemover())
    sub = subsystem(system, "HarmonicBondForce")
    assert sub.getNumForces() == 1 and sub.isVirtualSite(2)
    pos = np.array([[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [5.0, 5.0, 5.0]])  # site row is stale
    ((_, e, forces),) = openmm_terms(sub, pos)
    assert e == pytest.approx(0.5 * 100.0 * 0.1**2)
    # The site's -10 kJ/mol/nm is spread half onto each parent; Reference also leaves it on the site's own
    # row, which openmm_terms zeroes, as the native gradient has no component there.
    np.testing.assert_allclose(
        forces, [[5.0, 0.0, 0.0], [-5.0, 0.0, 0.0], [0.0, 0.0, 0.0]], atol=1e-9
    )
    assert_parity(sub, pos)
