"""``spec``: an OpenMM ``System`` compiled into term specs, and the key that decides which terms collate together."""

import numpy as np
import pytest
import torch

from md_simulations.torch_potentials.native import (
    TermLabel,
    TermSpec,
    UnsupportedForceError,
    system_spec,
    term_key,
)


class _Force:
    """A stand-in force; only its class name and periodicity matter."""

    def __init__(self, periodic: bool = False) -> None:
        self.periodic = periodic

    def usesPeriodicBoundaryConditions(self) -> bool:  # noqa: N802 - OpenMM's name
        return self.periodic


class _System:
    """A duck-typed stand-in for ``openmm.System``."""

    def __init__(self, forces: list) -> None:
        self.forces = forces

    def getForces(self) -> list:  # noqa: N802
        return self.forces

    def getNumParticles(self) -> int:  # noqa: N802
        return 3

    def isVirtualSite(self, i: int) -> bool:  # noqa: N802
        return False

    def usesPeriodicBoundaryConditions(self) -> bool:  # noqa: N802
        return any(f.usesPeriodicBoundaryConditions() for f in self.forces)


def _nonbonded_system(cutoff: float):
    """Six particles under a ``CutoffNonPeriodic`` nonbonded force of the given cutoff."""
    openmm = pytest.importorskip("openmm", reason="requires the 'simulate' extra")
    system = openmm.System()
    force = openmm.NonbondedForce()
    for k in range(6):
        system.addParticle(1.0)
        force.addParticle(0.2 * (-1) ** k, 0.15, 0.5)
    force.setNonbondedMethod(openmm.NonbondedForce.CutoffNonPeriodic)
    force.setCutoffDistance(cutoff)
    system.addForce(force)
    return system


def test_system_spec_gives_every_force_one_labelled_cpu_term(fixture_systems) -> None:
    """Each force with terms compiles to one term labelled by its OpenMM position, in float64 or long on the CPU."""
    system = fixture_systems["ala2-amber14-obc2"].system
    spec = system_spec(system)
    forces = list(system.getForces())

    assert spec.n_particles == spec.n_input == system.getNumParticles()
    assert spec.source is None and spec.virtual_sites is None
    labels = [term.label for term in spec.terms]
    assert len(set(labels)) == len(labels) and [lab.index for lab in labels] == sorted(
        lab.index for lab in labels
    )
    for term in spec.terms:
        force = forces[term.label.index]
        assert term.label == TermLabel(
            term.label.index, type(force).__name__, force.getName(), force.getForceGroup()
        )
        tensors = [
            t
            for part in (term.indices, term.params, term.particle, term.pairs)
            for t in part.values()
        ]
        assert all(t.device.type == "cpu" for t in tensors)
        assert all(t.dtype in (torch.float64, torch.long, torch.bool) for t in tensors)
    bonds = next(t for t in spec.terms if t.kernel == "bonded" and t.meta["form"] == "bond")
    assert (
        bonds.n_terms
        == next(f for f in forces if type(f).__name__ == "HarmonicBondForce").getNumBonds()
    )
    assert TermSpec(kernel="k", key="k").n_terms == 0


def test_a_force_with_another_constant_gets_another_key_and_a_label_never_does() -> None:
    """Forces differing in a constant (the cutoff) do not collate; renaming or regrouping one changes no key."""
    key = system_spec(_nonbonded_system(0.5)).terms[0].key
    assert system_spec(_nonbonded_system(0.5)).terms[0].key == key
    assert system_spec(_nonbonded_system(0.6)).terms[0].key != key

    system = _nonbonded_system(0.5)
    system.getForce(0).setName("elec")
    system.getForce(0).setForceGroup(3)
    (term,) = system_spec(system).terms
    assert term.label == TermLabel(0, "NonbondedForce", "elec", 3)
    assert term.key == key


def test_term_key_ignores_order_and_follows_every_constant() -> None:
    """Dict order does not matter; any constant, an array's bytes included, does; numpy scalars key as Python numbers."""
    a = term_key("k", {"expr": "x^2", "table": torch.arange(3.0), "cutoff": 1.0})
    assert a.startswith("k:")
    assert a == term_key("k", {"cutoff": 1.0, "table": torch.arange(3.0), "expr": "x^2"})
    assert a != term_key("k", {"expr": "x^2", "table": torch.arange(1.0, 4.0), "cutoff": 1.0})
    assert a != term_key("k", {"expr": "x^2", "table": torch.arange(3.0), "cutoff": 1.1})
    assert term_key("k", {"c": 1.5, "n": 2}) == term_key(
        "k", {"c": np.float64(1.5), "n": np.int64(2)}
    )


def test_a_label_prints_its_name_only_when_it_differs_from_its_class() -> None:
    """``str(label)`` is ``index:kind``, plus ``:name`` for a force renamed away from its class."""
    assert str(TermLabel(14, "CustomHbondForce", "CustomHbondForce", 0)) == "14:CustomHbondForce"
    assert str(TermLabel(2, "NonbondedForce", "elec", 3)) == "2:NonbondedForce:elec"


def test_a_force_without_a_kernel_raises_naming_its_class() -> None:
    """A force the native path cannot compile raises ``UnsupportedForceError`` with its class name."""
    mystery = type("MysteryForce", (_Force,), {})
    with pytest.raises(UnsupportedForceError, match="MysteryForce"):
        system_spec(_System([mystery()]))


def test_a_periodic_system_raises_naming_the_periodic_force() -> None:
    """A periodic system raises ``UnsupportedForceError``, naming the force that is periodic."""
    periodic = type("CMMotionRemover", (_Force,), {})
    with pytest.raises(UnsupportedForceError, match="periodic.*CMMotionRemover"):
        system_spec(_System([periodic(periodic=True)]))
