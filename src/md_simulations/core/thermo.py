"""Thermodynamic helpers: the temperature of a system and its degrees of freedom."""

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
