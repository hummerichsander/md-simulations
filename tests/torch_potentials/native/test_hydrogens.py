"""HydrogenPlacement: hydrogens on heavy-atom positions, at the geometry the force field's own terms ask for.

Fixture systems are the AMBER and CHARMM ones of ``parity.py``; their conformers' heavy atoms are the
input. Small synthetic molecules (``_toy``) cover the bonding patterns the fixtures do not and the
errors."""

import functools
import itertools
import math

import numpy as np
import pytest

pytest.importorskip("openmm", reason="requires the 'simulate' extra")
import openmm  # noqa: E402
import openmm.app as app  # noqa: E402
import openmm.unit as unit  # noqa: E402
import torch  # noqa: E402
from torch.testing import assert_close  # noqa: E402

from md_simulations.torch_potentials.hydrogens import (  # noqa: E402
    METHINE,
    METHYLENE,
    PLANAR,
    ROTOR,
    HydrogenPlacement,
)
from md_simulations.torch_potentials.native import (  # noqa: E402
    collate,
    energy,
    geometry,
    system_spec,
)

from .parity import build_fixture_systems  # noqa: E402

NAMES = list(build_fixture_systems())
ALA2 = "ala2-amber14-vac"
# villin fixture -> the force field its hydrogens are re-added with
VILLIN = {
    "villin-amber14-vac": "amber14-all.xml",
    "villin-amber19-vac": "amber19-all.xml",
    "villin-charmm36-vac": "charmm36.xml",
}
# nm; measured max 0.004 on ala2 and 0.025-0.026 on villin (decision 30)
MODELLER_TOLERANCE = {"ala2": 0.02, "villin": 0.03}


@functools.cache
def _placement(name: str) -> HydrogenPlacement:
    """The placement of fixture system ``name``."""
    fixture = build_fixture_systems()[name]
    return HydrogenPlacement.from_system(fixture.system, fixture.topology)


def _heavy(name: str) -> torch.Tensor:
    """``(C, N_heavy, 3)`` heavy-atom positions of every conformer of ``name``, float64."""
    conformers = build_fixture_systems()[name].conformers
    return torch.tensor(conformers[:, _placement(name).heavy.numpy()], dtype=torch.float64)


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


_AMINE_HEAVY = torch.tensor(
    [[0.2, 0.1, 0.0], [0.1, 0.0, 0.0], [0.0, 0.0, 0.05]], dtype=torch.float64
)


def _angle(out: torch.Tensor, a, b, c) -> torch.Tensor:
    """Angle a-b-c of the atoms (index tensors) in ``out`` ``(..., N, 3)``."""
    return geometry.angle(out[..., a, :] - out[..., b, :], out[..., c, :] - out[..., b, :])


def _wrap(delta: torch.Tensor) -> torch.Tensor:
    """``delta`` wrapped to ``(-π, π]``."""
    return torch.atan2(torch.sin(delta), torch.cos(delta))


@pytest.mark.parametrize("name", NAMES)
def test_xh_lengths_equal_r0_and_terms_vanish(name):
    """Placed X-H lengths equal each bond's ``r0`` and the X-H spring terms, evaluated by the bonded kernel, sum to zero."""
    fixture = build_fixture_systems()[name]
    hp = _placement(name)
    (bond_force,) = [
        f for f in fixture.system.getForces() if type(f).__name__ == "HarmonicBondForce"
    ]
    r0 = {}
    for i in range(bond_force.getNumBonds()):
        a, b, length, _ = bond_force.getBondParameters(i)
        r0[(min(a, b), max(a, b))] = length.value_in_unit(length.unit)
    out = hp(_heavy(name))
    pairs = [(p, h) for p, h in zip(hp.parent.tolist(), hp.hydrogen.tolist(), strict=True)]
    lengths = geometry.norm(out[:, hp.hydrogen] - out[:, hp.parent])
    expected = torch.tensor([r0[(min(p, h), max(p, h))] for p, h in pairs], dtype=torch.float64)
    assert_close(lengths, expected.expand_as(lengths), rtol=0, atol=1e-9)

    xh = openmm.HarmonicBondForce()  # exactly the X-H bond terms of the system
    for p, h in pairs:
        i = next(
            i
            for i in range(bond_force.getNumBonds())
            if set(bond_force.getBondParameters(i)[:2]) == {p, h}
        )
        xh.addBond(*bond_force.getBondParameters(i))
    system = openmm.System()
    for _ in range(hp.n_atoms):
        system.addParticle(1.0)
    system.addForce(xh)
    spec = system_spec(system)
    batched = energy(out.reshape(-1, 3), collate([spec] * out.shape[0]))
    assert batched.abs().max() < 1e-10


def test_constrained_lengths_equal_constraint_lengths():
    """Built from ala2 with ``constraints=HBonds`` the lengths are the constraint lengths (no X-H bond terms left)."""
    fixture = build_fixture_systems()[ALA2]
    system = app.ForceField("amber14-all.xml").createSystem(
        fixture.topology, constraints=app.HBonds, rigidWater=False
    )
    hp = HydrogenPlacement.from_system(system, fixture.topology)
    constraint = {}
    for i in range(system.getNumConstraints()):
        a, b, distance = system.getConstraintParameters(i)
        constraint[(min(a, b), max(a, b))] = distance.value_in_unit(distance.unit)
    assert len(constraint) == len(hp.hydrogen)
    expected = [
        constraint[(min(p, h), max(p, h))]
        for p, h in zip(hp.parent.tolist(), hp.hydrogen.tolist(), strict=True)
    ]
    assert_close(hp.length, torch.tensor(expected, dtype=torch.float64), rtol=0, atol=1e-12)
    out = hp(_heavy(ALA2))
    lengths = geometry.norm(out[:, hp.hydrogen] - out[:, hp.parent])
    assert_close(lengths, hp.length.expand_as(lengths), rtol=0, atol=1e-9)


@pytest.mark.parametrize("name", NAMES)
def test_rotors_follow_the_staggered_rule(name):
    """Rotor hydrogens sit at θ0 of H-P-A and at a staggered dihedral to B (180 and ±60, or 0 and 180 for planar NH2)."""
    hp = _placement(name)
    rows = (hp.kind == ROTOR).nonzero().flatten()
    assert len(rows)
    out = hp(_heavy(name))
    h, p, a, b = hp.hydrogen[rows], hp.parent[rows], hp.frame[rows, 0], hp.frame[rows, 1]
    assert_close(_angle(out, h, p, a), hp.angle[rows].expand(out.shape[0], -1), rtol=0, atol=1e-9)
    measured = geometry.dihedral_points(out[:, h], out[:, p], out[:, a], out[:, b])
    assert_close(_wrap(measured - hp.dihedral[rows]), torch.zeros_like(measured), rtol=0, atol=1e-9)
    allowed = torch.tensor([0.0, math.pi, math.pi / 3, -math.pi / 3], dtype=torch.float64)
    assert (_wrap(hp.dihedral[rows, None] - allowed).abs().min(-1).values < 1e-12).all()


@pytest.mark.parametrize("name", NAMES)
def test_heavy_atoms_pass_through_bit_for_bit(name):
    """The heavy rows of the output are the input, and the shape is the full atom count."""
    hp = _placement(name)
    x = _heavy(name)
    out = hp(x)
    assert out.shape == (x.shape[0], hp.n_atoms, 3)
    assert torch.equal(out[:, hp.input_atoms], x)
    assert (hp.input_atoms[1:] > hp.input_atoms[:-1]).all()


def test_gradcheck_and_gradgradcheck_on_ala2():
    """First and second derivatives of the placement match finite differences (float64)."""
    hp = _placement(ALA2)
    x = _heavy(ALA2)[1].clone().requires_grad_(True)
    assert torch.autograd.gradcheck(hp, (x,))
    assert torch.autograd.gradgradcheck(hp, (x,))


@pytest.mark.parametrize("name", [ALA2, "villin-amber14-vac"])
def test_batch_equals_frames_alone(name):
    """``(3, N_heavy, 3)`` equals each frame alone, and an unbatched ``(N_heavy, 3)`` gives ``(N, 3)``."""
    hp = _placement(name)
    x = _heavy(name)[:3]
    together = hp(x)
    for i in range(3):
        alone = hp(x[i])
        assert alone.shape == (hp.n_atoms, 3)
        assert_close(together[i], alone, rtol=0, atol=1e-12)


@pytest.mark.parametrize("name", NAMES)
def test_gradients_finite(name):
    """The gradient of the placed positions is finite on every conformer, the near-clash included."""
    hp = _placement(name)
    x = _heavy(name).clone().requires_grad_(True)
    weights = torch.tensor(
        np.random.default_rng(0).normal(size=(x.shape[0], hp.n_atoms, 3)), dtype=torch.float64
    )
    (grad,) = torch.autograd.grad((hp(x) * weights).sum(), x)
    assert torch.isfinite(grad).all()


def test_collinear_frame_stays_finite():
    """A collinear P-A-B frame (undefined orientation) gives finite positions and gradients, not NaN."""
    topology, system = _toy("CCCH", [(0, 1), (1, 2), (2, 3)], {(1, 2, 3): 109.5})
    hp = HydrogenPlacement.from_system(system, topology)
    x = torch.tensor(
        [[0.0, 0, 0], [0.1, 0, 0], [0.2, 0, 0]], dtype=torch.float64, requires_grad=True
    )
    out = hp(x)
    (grad,) = torch.autograd.grad(out.sum(), x)
    assert torch.isfinite(out).all()
    assert torch.isfinite(grad).all()


def _modeller_hydrogens(name: str, forcefield: str) -> torch.Tensor:
    """Conformer 0 of ``name`` with its hydrogens stripped and re-added by ``Modeller.addHydrogens``.

    Rows follow the fixture's atoms, matched by residue and atom name; a hydrogen Modeller does not
    place again (another histidine tautomer) is NaN. Villin's input PDB carries hydrogens from an MD
    snapshot, which ``addHydrogens`` keeps as they are, so the fixture itself is no Modeller reference."""
    fixture = build_fixture_systems()[name]
    modeller = app.Modeller(fixture.topology, fixture.conformers[0] * unit.nanometer)
    modeller.delete([a for a in modeller.topology.atoms() if a.element.symbol in ("H", "D")])
    platform = openmm.Platform.getPlatformByName("CPU")
    modeller.addHydrogens(app.ForceField(forcefield), platform=platform)
    placed = np.asarray(modeller.positions.value_in_unit(unit.nanometer))
    where = {(a.residue.index, a.name): a.index for a in modeller.topology.atoms()}
    out = np.full((fixture.topology.getNumAtoms(), 3), np.nan)
    for atom in fixture.topology.atoms():
        if (key := (atom.residue.index, atom.name)) in where:
            out[atom.index] = placed[where[key]]
    return torch.tensor(out, dtype=torch.float64)


def _deviation_from_modeller(name: str, reference: torch.Tensor) -> float:
    """Largest distance (nm) of a non-rotor hydrogen placed on conformer 0 from ``reference``.

    Hydrogens of one parent are matched in the better of the two orders (a methylene's or an
    amide's two hydrogens carry equal parameters, so the labelling carries no energy); a parent
    with a hydrogen missing from ``reference`` (NaN) is left out."""
    hp = _placement(name)
    out = hp(_heavy(name)[:1])[0]
    worst = 0.0
    for parent in hp.parent.unique().tolist():
        rows = ((hp.parent == parent) & (hp.kind != ROTOR)).nonzero().flatten()
        atoms = hp.hydrogen[rows]
        if len(rows) == 0 or reference[atoms].isnan().any():
            continue
        distance = torch.cdist(out[atoms], reference[atoms])  # placed (rows) x Modeller (columns)
        matching = min(
            max(distance[i, j].item() for i, j in enumerate(order))
            for order in itertools.permutations(range(len(rows)))
        )
        worst = max(worst, matching)
    return worst


def test_matches_modeller_on_ala2():
    """On ala2, whose hydrogens Modeller added, every non-rotor hydrogen is within 0.02 nm of them (measured 0.004)."""
    own = torch.tensor(build_fixture_systems()[ALA2].conformers[0], dtype=torch.float64)
    assert _deviation_from_modeller(ALA2, own) < MODELLER_TOLERANCE["ala2"]


@pytest.mark.parametrize("name", list(VILLIN))
def test_matches_modeller_on_villin(name):
    """Within 0.03 nm of Modeller's hydrogens re-added to villin's heavy atoms (measured max 0.025-0.026 nm).

    The residual is Modeller's minimisation in the full force field (non-bonded pull on NH and CH),
    which the geometric rule leaves out by design (decision 30)."""
    reference = _modeller_hydrogens(name, VILLIN[name])
    assert _deviation_from_modeller(name, reference) < MODELLER_TOLERANCE["villin"]


def test_all_classes_occur_on_villin():
    """Every placement class is exercised by villin, so the parity cases above cover all four."""
    kinds = set(_placement("villin-amber14-vac").kind.tolist())
    assert kinds == {METHINE, PLANAR, METHYLENE, ROTOR}


def test_charmm_urey_bradley_entries_are_not_x_h_bonds():
    """CHARMM's 1-3 Urey-Bradley entries in the bond force are never taken as X-H bonds."""
    fixture = build_fixture_systems()["villin-charmm36-vac"]
    (bond_force,) = [
        f for f in fixture.system.getForces() if type(f).__name__ == "HarmonicBondForce"
    ]
    topology_bonds = sum(1 for _ in fixture.topology.bonds())
    assert bond_force.getNumBonds() > topology_bonds
    hp = _placement("villin-charmm36-vac")
    out = hp(_heavy("villin-charmm36-vac"))
    assert_close(
        geometry.norm(out[:, hp.hydrogen] - out[:, hp.parent]),
        hp.length.expand(out.shape[0], -1),
        rtol=0,
        atol=1e-9,
    )


def test_nh2_planarity():
    """A planar NH2 (amide, guanidinium) is placed in plane, an sp3 NH2 staggered; villin has the planar kind."""
    for planar in (True, False):
        topology, system = _amine(planar)
        hp = HydrogenPlacement.from_system(system, topology)
        out = hp(_AMINE_HEAVY)
        n, h1, h2, c = 2, 3, 4, 1
        total = _angle(out, h1, n, c) + _angle(out, h2, n, c) + _angle(out, h1, n, h2)
        if planar:
            assert abs(total - 2 * math.pi) < 1e-9
            assert_close(hp.dihedral, torch.tensor([0.0, math.pi], dtype=torch.float64))
        else:
            assert total < 2 * math.pi - 0.1
            assert_close(
                hp.dihedral, torch.tensor([math.pi / 3, -math.pi / 3], dtype=torch.float64)
            )
    hp = _placement("villin-amber14-vac")
    pairs = [
        rows
        for parent in hp.parent.unique().tolist()
        if len(rows := ((hp.parent == parent) & (hp.kind == ROTOR)).nonzero().flatten()) == 2
    ]
    assert pairs  # Asn, Gln and Arg side chains
    out = hp(_heavy("villin-amber14-vac")[:1])[0]
    for rows in pairs:
        h1, h2 = hp.hydrogen[rows]
        p, a = hp.parent[rows[0]], hp.frame[rows[0], 0]
        total = _angle(out, h1, p, a) + _angle(out, h2, p, a) + _angle(out, h1, p, h2)
        assert abs(total - 2 * math.pi) < 1e-9


def test_mdtraj_topology_gives_the_same_placement():
    """An mdtraj topology (properties instead of methods) builds an identical placement."""
    md = pytest.importorskip("mdtraj", reason="requires mdtraj")
    fixture = build_fixture_systems()[ALA2]
    other = HydrogenPlacement.from_system(fixture.system, md.Topology.from_openmm(fixture.topology))
    ours = _placement(ALA2)
    assert set(ours.state_dict()) == set(other.state_dict())
    for key, value in ours.state_dict().items():
        assert torch.equal(value, other.state_dict()[key]), key


def test_water_hydrogen_raises():
    """A hydrogen whose parent has no heavy neighbour has no frame: ``ValueError`` naming the atom."""
    topology, system = _toy("OHH", [(0, 1), (0, 2)], {(1, 0, 2): 104.5})
    with pytest.raises(ValueError, match="no heavy frame"):
        HydrogenPlacement.from_system(system, topology)


def test_errors():
    """Unknown ``rotors``, a rotor without B, a missing angle and a missing bond raise ``ValueError``."""
    topology, system = _amine(True)
    with pytest.raises(ValueError, match="rotors"):
        HydrogenPlacement.from_system(system, topology, rotors="minimize")
    topology, system = _toy("COHHHH", [(0, 1), (0, 2), (0, 3), (0, 4), (1, 5)], {})
    with pytest.raises(ValueError, match="no further heavy atom"):
        HydrogenPlacement.from_system(system, topology)
    topology, system = _toy("CCNHH", [(0, 1), (1, 2), (2, 3), (2, 4)], {(1, 2, 3): 120.0})
    with pytest.raises(ValueError, match="no HarmonicAngleForce entry"):
        HydrogenPlacement.from_system(system, topology)
    topology, system = _amine(True)
    system.removeForce(0)  # the bond force: no length for any X-H
    with pytest.raises(ValueError, match="no bond or constraint"):
        HydrogenPlacement.from_system(system, topology)
