"""Thermodynamic helpers: the temperature of a system, its degrees of freedom, the logged metrics."""

import time

import openmm
import openmm.unit as unit

_R = unit.MOLAR_GAS_CONSTANT_R.value_in_unit(unit.kilojoule_per_mole / unit.kelvin)


def kinetic_temperature(kinetic: float, dof: int) -> float:
    """Convert a kinetic energy in kJ/mol into a temperature in Kelvin, 0 without degrees of freedom."""
    return 2.0 * kinetic / (dof * _R) if dof > 0 else 0.0


def degrees_of_freedom(system: openmm.System) -> int:
    """Count the degrees of freedom of a system, as OpenMM's ``StateDataReporter`` does."""
    massive = [
        system.getParticleMass(i).value_in_unit(unit.dalton) > 0
        for i in range(system.getNumParticles())
    ]
    dof = 3 * sum(massive)
    for i in range(system.getNumConstraints()):
        p1, p2, _ = system.getConstraintParameters(i)
        if massive[p1] or massive[p2]:
            dof -= 1
    if any(isinstance(force, openmm.CMMotionRemover) for force in system.getForces()):
        dof -= 3
    return dof


class SpeedClock:
    """Measure the simulation speed between successive reports."""

    def __init__(self) -> None:
        """Create a clock that has not been ticked yet."""
        self.last: tuple[float, float] | None = None

    def tick(self, ps: float, now: float | None = None) -> float | None:
        """Record the simulated time *ps* and return the speed in ns/day since the previous tick.

        :param now: Wall-clock seconds, the current time by default.
        :return: ``None`` at the first tick and when no wall-clock time has passed."""
        now = time.time() if now is None else now
        last, self.last = self.last, (ps, now)
        if last is None or now <= last[1]:
            return None
        return (ps - last[0]) * 86.4 / (now - last[1])


def state_metrics(
    potential: float, kinetic: float, dof: int, clock: SpeedClock | None, ps: float = 0.0
) -> dict[str, float]:
    """Return the metrics every engine logs for a state: energies in kJ/mol, temperature and speed.

    :param ps: Simulated time of the state, handed to *clock*.
    :param clock: Supplies ``speed/ns_per_day`` once it has been ticked before; ``None`` omits it."""
    metrics = {
        "energy/potential": potential,
        "energy/kinetic": kinetic,
        "energy/total": potential + kinetic,
        "temperature": kinetic_temperature(kinetic, dof),
    }
    speed = clock.tick(ps) if clock is not None else None
    if speed is not None:
        metrics["speed/ns_per_day"] = speed
    return metrics
