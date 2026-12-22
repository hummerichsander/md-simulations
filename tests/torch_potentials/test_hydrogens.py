"""``HydrogenPlacement``: hydrogens on heavy-atom positions, at the geometry the force field asks for.

The fixture systems are ala2 and villin (``native/parity.py``); their conformers' heavy atoms are the
input. Small synthetic molecules (``_toy``) cover the bonding patterns the fixtures do not and the
errors."""

import itertools
import math

import numpy as np
import openmm
import openmm.app as app
import openmm.unit as unit
import pytest
import torch
from torch.testing import assert_close

from md_simulations.torch_potentials.hydrogens import ROTOR, HydrogenPlacement
from md_simulations.torch_potentials.native import geometry

ALA2 = "ala2-amber14-vac"
VILLIN = "villin-amber14-vac"
# nm; measured max 0.025-0.026 on villin, the residual of Modeller's minimisation in the full field
MODELLER_TOLERANCE = 0.03


@pytest.fixture
def placements(fixture_systems) -> dict[str, HydrogenPlacement]:
    """The placement of the ala2 and villin fixture systems."""
    return {
        name: HydrogenPlacement.from_system(
            fixture_systems[name].system, fixture_systems[name].topology
        )
        for name in (ALA2, VILLIN)
    }


def _heavy(fixture_systems, placements, name: str) -> torch.Tensor:
    """``(C, N_heavy, 3)`` heavy-atom positions of every conformer of ``name``, float64."""
    conformers = fixture_systems[name].conformers
    return torch.tensor(conformers[:, placements[name].heavy.numpy()], dtype=torch.float64)


def _toy(
    elements: str,
    bonds: list[tuple[int, int]],
    angles: dict[tuple[int, int, int], float],
    bond_length: float = 0.1,
) -> tuple[app.Topology, openmm.System]:
    """A molecule of ``elements`` (symbols, one per atom) with harmonic bonds and angles ``(a, b, c)`` in degrees."""
    topology = app.Topology()
    residue = topology.addResidue("MOL", topology.addChain())
    atoms = [
        topology.addAtom(f"{s}{i}", app.Element.getBySymbol(s), residue)
        for i, s in enumerate(elements)
    ]
    system = openmm.System()
    for _ in atoms:
        system.addParticle(1.0)
    bond_force, angle_force = openmm.HarmonicBondForce(), openmm.HarmonicAngleForce()
    for a, b in bonds:
        topology.addBond(atoms[a], atoms[b])
        bond_force.addBond(a, b, bond_length, 1000.0)
    for (a, b, c), degrees in angles.items():
        angle_force.addAngle(a, b, c, math.radians(degrees), 100.0)
    system.addForce(bond_force)
    system.addForce(angle_force)
    return topology, system


def _amine(planar: bool) -> tuple[app.Topology, openmm.System]:
    """``C0-C1-N2(H3)(H4)``: ``NH2`` on a carbon with a further heavy neighbour."""
    h_n_h, h_n_c = (120.0, 120.0) if planar else (106.0, 109.5)
    return _toy(
        "CCNHH",
        [(0, 1), (1, 2), (2, 3), (2, 4)],
        {(1, 2, 3): h_n_c, (1, 2, 4): h_n_c, (3, 2, 4): h_n_h},
    )


def _angle(out: torch.Tensor, a, b, c) -> torch.Tensor:
    """Angle a-b-c of the atoms (index tensors) in ``out`` ``(..., N, 3)``."""
    return geometry.angle(out[..., a, :] - out[..., b, :], out[..., c, :] - out[..., b, :])


def _wrap(delta: torch.Tensor) -> torch.Tensor:
    """``delta`` wrapped to ``(-pi, pi]``."""
    return torch.atan2(torch.sin(delta), torch.cos(delta))


def _modeller_hydrogens(fixture) -> torch.Tensor:
    """Conformer 0 of ``fixture`` with its hydrogens stripped and re-added by ``Modeller.addHydrogens``.

    Rows follow the fixture's atoms, matched by residue and atom name; a hydrogen Modeller does not
    place again (another histidine tautomer) is NaN. Villin's input PDB carries hydrogens from an MD
    snapshot, which ``addHydrogens`` keeps as they are, so the fixture itself is no Modeller reference."""
    modeller = app.Modeller(fixture.topology, fixture.conformers[0] * unit.nanometer)
    modeller.delete([a for a in modeller.topology.atoms() if a.element.symbol in ("H", "D")])
    platform = openmm.Platform.getPlatformByName("CPU")
    modeller.addHydrogens(app.ForceField("amber14-all.xml"), platform=platform)
    placed = np.asarray(modeller.positions.value_in_unit(unit.nanometer))
    where = {(a.residue.index, a.name): a.index for a in modeller.topology.atoms()}
    out = np.full((fixture.topology.getNumAtoms(), 3), np.nan)
    for atom in fixture.topology.atoms():
        if (key := (atom.residue.index, atom.name)) in where:
            out[atom.index] = placed[where[key]]
    return torch.tensor(out, dtype=torch.float64)


def test_placement_leaves_heavy_atoms_fixed(fixture_systems, placements) -> None:
    """The heavy rows of the output are the input bit for bit, in the full atom count, batched or not."""
    hp = placements[VILLIN]
    x = _heavy(fixture_systems, placements, VILLIN)[:3]

    out = hp(x)

    assert out.shape == (3, hp.n_atoms, 3)
    assert torch.equal(out[:, hp.input_atoms], x)
    assert (hp.input_atoms[1:] > hp.input_atoms[:-1]).all()
    assert hp(x[1]).shape == (hp.n_atoms, 3)
    assert_close(out[1], hp(x[1]), rtol=0, atol=1e-12)


def test_placement_matches_modeller_on_villin(fixture_systems, placements) -> None:
    """Every non-rotor hydrogen is within 0.03 nm of Modeller's, which re-adds them to villin's heavy atoms."""
    hp = placements[VILLIN]
    reference = _modeller_hydrogens(fixture_systems[VILLIN])
    out = hp(_heavy(fixture_systems, placements, VILLIN)[:1])[0]
    worst = 0.0
    for parent in hp.parent.unique().tolist():
        rows = ((hp.parent == parent) & (hp.kind != ROTOR)).nonzero().flatten()
        atoms = hp.hydrogen[rows]
        if len(rows) == 0 or reference[atoms].isnan().any():
            continue
        # a methylene's or amide's two hydrogens carry equal parameters, so match them in the better order
        distance = torch.cdist(out[atoms], reference[atoms])
        worst = max(
            worst,
            min(
                max(distance[i, j].item() for i, j in enumerate(order))
                for order in itertools.permutations(range(len(rows)))
            ),
        )

    assert 0.0 < worst < MODELLER_TOLERANCE


def test_xh_lengths_equal_the_bond_r0_or_the_constraint_length(fixture_systems, placements) -> None:
    """Placed X-H lengths are each bond's ``r0``, or the constraint length when the system constrains them."""
    fixture = fixture_systems[VILLIN]
    hp = placements[VILLIN]
    (bond_force,) = [
        f for f in fixture.system.getForces() if isinstance(f, openmm.HarmonicBondForce)
    ]
    r0 = {}
    for i in range(bond_force.getNumBonds()):
        a, b, length, _ = bond_force.getBondParameters(i)
        r0[(min(a, b), max(a, b))] = length.value_in_unit(unit.nanometer)
    out = hp(_heavy(fixture_systems, placements, VILLIN))
    lengths = geometry.norm(out[:, hp.hydrogen] - out[:, hp.parent])
    expected = torch.tensor(
        [r0[(min(p, h), max(p, h))] for p, h in zip(hp.parent.tolist(), hp.hydrogen.tolist())]
    )
    assert_close(lengths, expected.expand_as(lengths), rtol=0, atol=1e-9)

    ala2 = fixture_systems[ALA2]
    system = app.ForceField("amber14-all.xml").createSystem(
        ala2.topology, constraints=app.HBonds, rigidWater=False
    )
    constrained = HydrogenPlacement.from_system(system, ala2.topology)
    constraint = {}
    for i in range(system.getNumConstraints()):
        a, b, distance = system.getConstraintParameters(i)
        constraint[(min(a, b), max(a, b))] = distance.value_in_unit(unit.nanometer)
    expected = [
        constraint[(min(p, h), max(p, h))]
        for p, h in zip(constrained.parent.tolist(), constrained.hydrogen.tolist())
    ]
    assert_close(constrained.length, torch.tensor(expected), rtol=0, atol=1e-12)


def test_rotors_follow_the_staggered_rule(fixture_systems, placements) -> None:
    """Rotor hydrogens sit at theta0 of H-P-A and at a staggered dihedral to B (180 and +-60, or 0 and 180 for planar NH2)."""
    hp = placements[VILLIN]
    rows = (hp.kind == ROTOR).nonzero().flatten()
    out = hp(_heavy(fixture_systems, placements, VILLIN))
    h, p, a, b = hp.hydrogen[rows], hp.parent[rows], hp.frame[rows, 0], hp.frame[rows, 1]

    assert len(rows)
    assert_close(_angle(out, h, p, a), hp.angle[rows].expand(out.shape[0], -1), rtol=0, atol=1e-9)
    measured = geometry.dihedral_points(out[:, h], out[:, p], out[:, a], out[:, b])
    assert_close(_wrap(measured - hp.dihedral[rows]), torch.zeros_like(measured), rtol=0, atol=1e-9)
    allowed = torch.tensor([0.0, math.pi, math.pi / 3, -math.pi / 3])
    assert (_wrap(hp.dihedral[rows, None] - allowed).abs().min(-1).values < 1e-12).all()


def test_planar_and_pyramidal_nh2_are_placed_differently() -> None:
    """A planar NH2 (amide) is placed in plane, an sp3 NH2 staggered; a wrong class is a plausible wrong geometry."""
    heavy = torch.tensor([[0.2, 0.1, 0.0], [0.1, 0.0, 0.0], [0.0, 0.0, 0.05]])
    n, h1, h2, c = 2, 3, 4, 1
    totals = {}
    for planar in (True, False):
        topology, system = _amine(planar)
        out = HydrogenPlacement.from_system(system, topology)(heavy)
        totals[planar] = _angle(out, h1, n, c) + _angle(out, h2, n, c) + _angle(out, h1, n, h2)

    assert abs(totals[True] - 2 * math.pi) < 1e-9
    assert totals[False] < 2 * math.pi - 0.1


def test_placement_is_twice_differentiable_and_stays_finite_on_a_collinear_frame(
    fixture_systems, placements
) -> None:
    """First and second derivatives match finite differences on ala2; a collinear P-A-B frame gives no NaN."""
    hp = placements[ALA2]
    x = _heavy(fixture_systems, placements, ALA2)[1].clone().requires_grad_(True)

    assert torch.autograd.gradcheck(hp, (x,))
    assert torch.autograd.gradgradcheck(hp, (x,))

    topology, system = _toy("CCCH", [(0, 1), (1, 2), (2, 3)], {(1, 2, 3): 109.5})
    line = torch.tensor([[0.0, 0, 0], [0.1, 0, 0], [0.2, 0, 0]], requires_grad=True)
    out = HydrogenPlacement.from_system(system, topology)(line)
    (grad,) = torch.autograd.grad(out.sum(), line)

    assert torch.isfinite(out).all() and torch.isfinite(grad).all()


def _water():
    """``OHH`` with no heavy neighbour: a hydrogen without a frame."""
    return _toy("OHH", [(0, 1), (0, 2)], {(1, 0, 2): 104.5}), {}


def _dimer():
    """``H-H``: a hydrogen bonded to another hydrogen."""
    return _toy("HH", [(0, 1)], {}), {}


def _unknown_rotors():
    """A fine amine with ``rotors`` set to a value that does not exist."""
    return _amine(True), {"rotors": "minimize"}


def _without_a_further_heavy_atom():
    """``C-O(H)`` plus three hydrogens on C and none beyond O: no atom B to fix a dihedral."""
    return _toy("COHHHH", [(0, 1), (0, 2), (0, 3), (0, 4), (1, 5)], {}), {}


def _overfull_parent():
    """``C0`` with three heavy neighbours and two hydrogens: more of both than any placement class takes."""
    return _toy("CCCCHH", [(0, 1), (0, 2), (0, 3), (0, 4), (0, 5)], {}), {}


def _without_an_angle():
    """An NH2 whose second H-N-C angle has no ``HarmonicAngleForce`` entry."""
    return _toy("CCNHH", [(0, 1), (1, 2), (2, 3), (2, 4)], {(1, 2, 3): 120.0}), {}


def _without_a_bond_force():
    """The planar amine with its bond force removed: no X-H length."""
    topology, system = _amine(True)
    system.removeForce(0)
    return (topology, system), {}


def _with_an_extra_particle():
    """A system with one more particle than the topology has atoms."""
    topology, system = _amine(True)
    system.addParticle(1.0)
    return (topology, system), {}


@pytest.mark.parametrize(
    ("case", "match"),
    [
        (_unknown_rotors, "rotors"),
        (_with_an_extra_particle, "particles"),
        (_dimer, "not bonded to one heavy atom"),
        (_water, "no heavy frame"),
        (_without_a_further_heavy_atom, "no further heavy atom"),
        (_overfull_parent, "3 heavy neighbours and 2 hydrogens"),
        (_without_an_angle, "no HarmonicAngleForce entry"),
        (_without_a_bond_force, "no bond or constraint"),
    ],
)
def test_input_it_cannot_place_raises_value_error(case, match) -> None:
    """Each way a topology and system cannot give a placement raises ``ValueError`` naming it."""
    (topology, system), options = case()

    with pytest.raises(ValueError, match=match):
        HydrogenPlacement.from_system(system, topology, **options)
