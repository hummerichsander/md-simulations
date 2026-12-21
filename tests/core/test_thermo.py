import openmm
import pytest

from md_simulations.core.system import BuiltSystem
from md_simulations.core.thermo import (
    SpeedClock,
    degrees_of_freedom,
    kinetic_temperature,
    state_metrics,
)
from md_simulations.units import R_KJMOL


def test_free_particles_have_three_degrees_each_less_the_centre_of_mass(
    argon_system: BuiltSystem,
) -> None:
    """Fifty free particles with a motion remover leave 3 * 50 - 3 degrees of freedom."""
    assert degrees_of_freedom(argon_system.system) == 3 * 50 - 3


def test_a_constraint_costs_a_degree_only_while_an_end_can_move() -> None:
    """Constraints between massless particles are free; one with a massive end removes one degree."""
    system = openmm.System()
    for mass in (1.0, 1.0, 1.0, 0.0, 0.0):
        system.addParticle(mass)
    system.addConstraint(0, 1, 0.1)
    system.addConstraint(2, 3, 0.1)
    system.addConstraint(3, 4, 0.1)

    assert degrees_of_freedom(system) == 3 * 3 - 2


def test_kinetic_temperature_inverts_equipartition() -> None:
    """The kinetic energy of ``dof`` degrees at temperature ``T`` is ``dof * R * T / 2`` and maps back to ``T``."""
    dof, temperature = 147, 300.0
    kinetic = 0.5 * dof * R_KJMOL * temperature

    assert kinetic_temperature(kinetic, dof) == pytest.approx(temperature, rel=1e-12)


def test_without_degrees_of_freedom_the_temperature_is_zero() -> None:
    """A fully frozen system has no temperature, and no division by zero."""
    assert kinetic_temperature(5.0, 0) == 0.0


def test_speed_clock_uses_the_clock_it_is_given() -> None:
    """Ticking at injected times gives ns/day from the simulated and the wall-clock difference."""
    clock = SpeedClock()

    assert clock.tick(0.0, now=100.0) is None
    assert clock.tick(1.0, now=200.0) == pytest.approx(0.864)
    assert clock.tick(2.0, now=200.0) is None


def test_state_metrics_report_energies_temperature_and_a_speed_once_ticked() -> None:
    """Total is potential plus kinetic, and ``speed/ns_per_day`` appears only from the second tick on."""
    clock = SpeedClock()
    clock.tick(0.0, now=0.0)
    metrics = state_metrics(-10.0, 4.0, 3, clock, ps=1.0)

    assert metrics["energy/total"] == -6.0
    assert metrics["speed/ns_per_day"] > 0.0
    assert metrics["temperature"] == kinetic_temperature(4.0, 3)
    assert "speed/ns_per_day" not in state_metrics(-10.0, 4.0, 3, None)
