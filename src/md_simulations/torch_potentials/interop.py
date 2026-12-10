"""Build an ASE ``Atoms`` from an mdtraj ``Topology``.

Only the chemical identity per atom is carried; positions and the box are supplied at call time by
:class:`~md_simulations.torch_potentials.potential.Potential`."""

import numpy as np
from ase import Atoms


def atoms_from_topology(topology: "mdtraj.Topology") -> Atoms:  # noqa: F821
    """Create an ``ase.Atoms`` with the topology's element symbols and zero-filled placeholder positions."""
    symbols = [atom.element.symbol for atom in topology.atoms]
    return Atoms(symbols=symbols, positions=np.zeros((len(symbols), 3)))
