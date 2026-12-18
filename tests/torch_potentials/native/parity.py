"""Helpers that check the native torch path against live OpenMM, and the fixture systems they run on.

Every comparison is made against a Reference-platform ``Context`` of the same ``System``, with each
force in its own force group, so a failure names one force class. Imports openmm, so a test module
using it calls ``pytest.importorskip("openmm")`` first. Fixture systems are built once per process
(``build_fixture_systems``): ``Modeller.addHydrogens`` may place different atoms on another OpenMM
version, so nothing is stored and parity is only ever asserted within one build."""

import functools
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import openmm
import openmm.app as app
import openmm.unit as unit
import torch
from torch.testing import assert_close

from md_simulations.torch_potentials.native import (
    SystemSpec,
    collate,
    energy,
    system_spec,
)

ENERGY_TOL = {"rtol": 1e-7, "atol": 1e-6}  # kJ/mol
FORCE_TOL = {"rtol": 1e-6, "atol": 1e-5}  # kJ/mol/nm
INVARIANCE_TOL = {"rtol": 1e-9, "atol": 1e-9}  # summation order only
FIXTURES = Path(__file__).resolve().parents[2] / "fixtures"
ION_RESIDUES = frozenset({"CL", "NA", "K", "MG", "CA", "ZN", "LI", "RB", "CS", "F", "BR", "I"})
PERTURBATION_SIGMA = 0.02  # nm
CLASH_DISTANCE = 0.12  # nm
SEEDS = (11, 23)
OPENMM_PLATFORM = "Reference"


@dataclass
class FixtureSystem:
    """One fixture: an OpenMM topology and system, and ``(C, N, 3)`` conformers in nm."""

    topology: app.Topology
    system: openmm.System
    conformers: np.ndarray


# name -> (structure, force fields, createSystem keyword arguments)
_RECIPES: dict[str, tuple[str, tuple[str, ...], dict]] = {
    "ala2-amber14-vac": ("ala2", ("amber14-all.xml",), {"nonbondedMethod": app.NoCutoff}),
    "villin-amber14-vac": ("villin", ("amber14-all.xml",), {"nonbondedMethod": app.NoCutoff}),
    "ala2-amber14-obc2": (
        "ala2",
        ("amber14-all.xml", "implicit/obc2.xml"),
        {"nonbondedMethod": app.CutoffNonPeriodic, "nonbondedCutoff": 2.0 * unit.nanometer},
    ),
    "villin-amber14-gbn2": (
        "villin",
        ("amber14-all.xml", "implicit/gbn2.xml"),
        {"nonbondedMethod": app.NoCutoff},
    ),
    "villin-amber19-vac": ("villin", ("amber19-all.xml",), {"nonbondedMethod": app.NoCutoff}),
    "villin-charmm36-vac": ("villin", ("charmm36.xml",), {"nonbondedMethod": app.NoCutoff}),
    "ala2-amber14-cut-switch": (
        "ala2",
        ("amber14-all.xml",),
        {
            "nonbondedMethod": app.CutoffNonPeriodic,
            "nonbondedCutoff": 0.6 * unit.nanometer,
            "switchDistance": 0.5 * unit.nanometer,
        },
    ),
}
BUILD_SECONDS: dict[str, float] = {}


def _structure(name: str) -> app.PDBFile:
    """Read the ``ala2`` or ``villin`` input structure."""
    if name == "ala2":
        return app.PDBFile(str(FIXTURES / "ala2.pdb"))
    return app.PDBFile(str(Path(app.__file__).parent / "data" / "test.pdb"))


def _protonated(structure: str, files: tuple[str, ...]) -> app.Modeller:
    """The structure without water or ions, hydrogens added for force field ``files``."""
    pdb = _structure(structure)
    modeller = app.Modeller(pdb.topology, pdb.positions)
    modeller.deleteWater()
    modeller.delete([r for r in modeller.topology.residues() if r.name.upper() in ION_RESIDUES])
    modeller.topology.setPeriodicBoxVectors(None)
    modeller.addHydrogens(app.ForceField(*files))
    return modeller


def _bond_distances(topology: app.Topology, source: int) -> dict[int, int]:
    """Number of bonds between atom ``source`` and each atom it connects to."""
    neighbours: dict[int, list[int]] = {}
    for a, b in topology.bonds():
        neighbours.setdefault(a.index, []).append(b.index)
        neighbours.setdefault(b.index, []).append(a.index)
    seen = {source: 0}
    frontier = [source]
    while frontier:
        nxt = []
        for atom in frontier:
            for other in neighbours.get(atom, ()):
                if other not in seen:
                    seen[other] = seen[atom] + 1
                    nxt.append(other)
        frontier = nxt
    return seen


def _near_clash(topology: app.Topology, pos: np.ndarray) -> np.ndarray:
    """Move a heavy atom to ``CLASH_DISTANCE`` of the nearest heavy atom more than three bonds away."""
    heavy = [a.index for a in topology.atoms() if a.element.symbol != "H"]
    mover = heavy[len(heavy) // 3]
    distances = _bond_distances(topology, mover)
    others = [i for i in heavy if distances.get(i, 99) > 3]
    target = min(others, key=lambda i: np.linalg.norm(pos[i] - pos[mover]))
    direction = pos[mover] - pos[target]
    out = pos.copy()
    out[mover] = pos[target] + direction / np.linalg.norm(direction) * CLASH_DISTANCE
    return out


def _conformers(topology: app.Topology, pos: np.ndarray) -> np.ndarray:
    """The input, two seeded Gaussian perturbations and a near-clash, ``(4, N, 3)`` in nm."""
    perturbed = [
        pos + np.random.default_rng(seed).normal(0.0, PERTURBATION_SIGMA, pos.shape)
        for seed in SEEDS
    ]
    return np.stack([pos, *perturbed, _near_clash(topology, pos)])


@functools.cache
def build_fixture_systems() -> dict[str, FixtureSystem]:
    """Build every fixture system once per process, all unconstrained with flexible water."""
    modellers: dict[tuple[str, tuple[str, ...]], app.Modeller] = {}
    out = {}
    for name, (structure, files, options) in _RECIPES.items():
        start = time.perf_counter()
        key = (structure, files[:1])
        if key not in modellers:
            modellers[key] = _protonated(*key)
        modeller = modellers[key]
        system = app.ForceField(*files).createSystem(
            modeller.topology, constraints=None, rigidWater=False, **options
        )
        pos = np.array(modeller.positions.value_in_unit(unit.nanometer))
        out[name] = FixtureSystem(modeller.topology, system, _conformers(modeller.topology, pos))
        BUILD_SECONDS[name] = time.perf_counter() - start
    return out


def subsystem(system: openmm.System, class_name: str | None) -> openmm.System:
    """A copy of ``system`` holding only its forces of class ``class_name`` (all of them if ``None``).

    The copy keeps everything else of ``system``, virtual sites included."""
    out = openmm.XmlSerializer.deserialize(openmm.XmlSerializer.serialize(system))
    for i in reversed(range(out.getNumForces())):
        if class_name is not None and type(out.getForce(i)).__name__ != class_name:
            out.removeForce(i)
    return out


def openmm_terms(system: openmm.System, pos: np.ndarray) -> list[tuple[str, float, np.ndarray]]:
    """Energy (kJ/mol) and forces (kJ/mol/nm) of each force of ``system`` at ``pos`` (nm).

    Runs on a Reference ``Context`` of a copy of ``system``, force ``i`` in force group ``i``; virtual
    sites are placed from their parents, so ``pos`` holds every particle and its virtual-site rows are
    ignored. Reference keeps the force it spreads onto the parents also on the site's own row; those
    rows are zeroed here, as the native gradient (which places the site from its parents) has none.

    :return: ``(class name, energy, (N, 3) forces)`` per force, in system order.
    :raises ValueError: when the system has more than OpenMM's 32 force groups."""
    work = subsystem(system, None)
    if work.getNumForces() > 32:
        raise ValueError(f"system has {work.getNumForces()} forces, OpenMM allows 32 groups")
    for i, force in enumerate(work.getForces()):
        force.setForceGroup(i)
    context = openmm.Context(
        work,
        openmm.VerletIntegrator(0.001),
        openmm.Platform.getPlatformByName(OPENMM_PLATFORM),
    )
    context.setPositions(pos)
    context.computeVirtualSites()
    sites = [i for i in range(work.getNumParticles()) if work.isVirtualSite(i)]
    terms = []
    for i, force in enumerate(work.getForces()):
        state = context.getState(getEnergy=True, getForces=True, groups={i})
        forces = np.array(
            state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer)
        )
        forces[sites] = 0.0
        terms.append(
            (
                type(force).__name__,
                state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole),
                forces,
            )
        )
    return terms


def native_energy_forces(spec: SystemSpec, pos: np.ndarray) -> tuple[float, np.ndarray]:
    """Energy and forces (minus the autograd gradient) of one spec at ``pos`` (nm), in float64."""
    x = torch.tensor(pos, dtype=torch.float64, requires_grad=True)
    e = energy(x, collate([spec]))
    if not e.requires_grad:  # a spec without terms
        return e.sum().item(), np.zeros_like(pos)
    (grad,) = torch.autograd.grad(e.sum(), x)
    return e.sum().item(), -grad.numpy()


def assert_parity(
    system: openmm.System,
    pos: np.ndarray,
    class_name: str | None = None,
    spec: SystemSpec | None = None,
) -> None:
    """Assert the native energy and forces equal OpenMM's, for the forces of one class.

    The forces of class ``class_name`` (all forces if ``None``) are compiled into a spec, unless
    ``spec`` is given, and compared with the same forces on a Reference ``Context``.

    :param system: The OpenMM system the forces are taken from.
    :param pos: ``(N, 3)`` positions in nm.
    :raises UnsupportedForceError: when a force of the class has no kernel."""
    sub = subsystem(system, class_name)
    reference = openmm_terms(sub, pos)
    e_ref = sum(e for _, e, _ in reference)
    f_ref = sum((f for _, _, f in reference), np.zeros_like(pos))
    e_native, f_native = native_energy_forces(spec or system_spec(sub), pos)
    label = class_name or "all forces"
    assert_close(e_native, e_ref, **ENERGY_TOL, msg=lambda m: f"energy of {label}: {m}")
    assert_close(
        torch.tensor(f_native),
        torch.tensor(f_ref),
        **FORCE_TOL,
        msg=lambda m: f"forces of {label}: {m}",
    )


def assert_batch_invariance(specs: list[SystemSpec], positions: list[np.ndarray]) -> None:
    """Assert a batch's energies equal each spec evaluated alone, in any order of the batch.

    :param positions: ``(N_i, 3)`` positions in nm of each spec."""

    def batched(order: list[int]) -> torch.Tensor:
        flat = torch.cat([torch.tensor(positions[i], dtype=torch.float64) for i in order])
        return energy(flat, collate([specs[i] for i in order]))

    together = batched(list(range(len(specs))))
    separate = torch.cat([batched([i]) for i in range(len(specs))])
    assert_close(together, separate, **INVARIANCE_TOL, msg=lambda m: f"collated vs alone: {m}")
    order = list(np.random.default_rng(0).permutation(len(specs)))
    shuffled = batched(order)
    assert_close(
        shuffled, together[order], **INVARIANCE_TOL, msg=lambda m: f"shuffled batch order: {m}"
    )


def assert_double_backward(spec: SystemSpec, pos: np.ndarray, step: float = 1e-6) -> None:
    """Assert the force is differentiable: a Hessian-vector product matches a finite difference.

    The product comes from autograd through the force; the difference is of the gradient at
    ``pos`` shifted by ``±step`` along a seeded direction."""
    collated = collate([spec])
    direction = torch.tensor(np.random.default_rng(1).normal(size=pos.shape), dtype=torch.float64)

    def gradient(x: torch.Tensor, graph: bool = False) -> torch.Tensor:
        (g,) = torch.autograd.grad(energy(x, collated).sum(), x, create_graph=graph)
        return g

    x = torch.tensor(pos, dtype=torch.float64, requires_grad=True)
    g = gradient(x, graph=True)
    assert g.requires_grad, "the gradient has no graph: no double backward"
    (hvp,) = torch.autograd.grad((g * direction).sum(), x)
    plus = gradient(torch.tensor(pos + step * direction.numpy(), requires_grad=True))
    minus = gradient(torch.tensor(pos - step * direction.numpy(), requires_grad=True))
    assert torch.isfinite(hvp).all()
    assert_close(hvp, (plus - minus) / (2 * step), rtol=1e-4, atol=1e-2)
