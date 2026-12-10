"""ASE ``Calculator`` wrapping an OpenMM ``Context`` (the reference backend).

OpenMM works in nm / kJ.mol^-1, ASE in A / eV. Units are converted at this one boundary and the
ASE convention (A, eV, eV/A) is kept downstream, because unit bugs here are silent."""

import ase.units as u
import numpy as np
from ase.calculators.calculator import Calculator, all_changes
from openmm import Context, Platform, System, VerletIntegrator, unit


class OpenMMCalculator(Calculator):
    """ASE calculator that evaluates energy and forces via an OpenMM ``Context``."""

    implemented_properties = ["energy", "forces"]

    def __init__(
        self,
        context: Context,
        groups: int | set[int] = -1,
        **kwargs: object,
    ) -> None:
        """Store the OpenMM context to evaluate.

        :param groups: OpenMM force groups to include, as a bitmask or a set of group indices;
            ``-1`` is all groups."""
        super().__init__(**kwargs)
        self.context = context
        self.groups = groups

    @classmethod
    def from_system(
        cls,
        system: System,
        positions: object,
        box_vectors: object | None = None,
        groups: int | set[int] = -1,
        platform: str | None = None,
        **kwargs: object,
    ) -> "OpenMMCalculator":
        """Build a calculator from an OpenMM ``System`` (a ``Context`` is created here).

        The integrator is never stepped and the positions set here are just a valid initial state;
        :class:`~md_simulations.torch_potentials.potential.Potential` overwrites them per call.

        :param positions: Initial atomic positions (an OpenMM-acceptable quantity, e.g. in nm).
        :param groups: OpenMM force groups to include (see :meth:`__init__`).
        :param platform: OpenMM platform name (``"CUDA"``, ``"CPU"``, ...); ``None`` lets OpenMM choose."""
        integrator = VerletIntegrator(0.001)  # required by Context, never stepped
        if platform is None:
            context = Context(system, integrator)
        else:
            context = Context(system, integrator, Platform.getPlatformByName(platform))
        context.setPositions(positions)
        if box_vectors is not None:
            context.setPeriodicBoxVectors(*box_vectors)
        return cls(context, groups=groups, **kwargs)

    def calculate(
        self,
        atoms=None,
        properties=("energy",),
        system_changes=all_changes,
    ) -> None:
        """Push geometry into OpenMM and store energy and forces in ``self.results``.

        :param atoms: ASE ``Atoms`` to evaluate (uses the attached one if ``None``)."""
        super().calculate(atoms, properties, system_changes)

        # ASE positions are in A; tagging with unit.angstrom lets OpenMM convert
        # to its internal nm. Periodic box vectors, if any, are handled the same way.
        self.context.setPositions(self.atoms.get_positions() * unit.angstrom)
        if self.atoms.cell.rank == 3 and self.atoms.pbc.all():
            self.context.setPeriodicBoxVectors(*(self.atoms.get_cell() * unit.angstrom))

        groups = self.groups
        if isinstance(groups, set):
            # OpenMM accepts a bitmask int; fold the index set into one.
            groups = sum(1 << i for i in groups)

        state = self.context.getState(getEnergy=True, getForces=True, groups=groups)
        e = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        f = state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer)

        # kJ/mol -> eV via the factor (u.kJ / u.mol), ASE's eV-based value of a kJ/mol.
        self.results["energy"] = e * (u.kJ / u.mol)
        # kJ/mol/nm -> eV/A: apply the energy factor, then /u.nm (u.nm == 10 A).
        self.results["forces"] = np.asarray(f) * (u.kJ / u.mol) / u.nm
