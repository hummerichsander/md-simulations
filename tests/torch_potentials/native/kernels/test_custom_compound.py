"""``CustomCompoundBondForce`` kernel and the geometry functions: AWSEM-like expressions, numbering, tables, collation,
and AWSEM's real bead system, whose forces this kernel mostly evaluates."""

import numpy as np
import pytest

pytest.importorskip("openmm", reason="requires the 'simulate' extra")
import openmm  # noqa: E402
import openmm.app as app  # noqa: E402
import openmm.unit as unit  # noqa: E402
import torch  # noqa: E402

from md_simulations.config.base import AwsemConfig  # noqa: E402
from md_simulations.engines.awsem import _patch_openawsem_imports  # noqa: E402
from md_simulations.torch_potentials.build import _compile_spec, _scoring_system  # noqa: E402
from md_simulations.torch_potentials.native import collate, energy, system_spec  # noqa: E402
from md_simulations.torch_potentials.native.expressions import (  # noqa: E402
    ExpressionError,
    compile_expression,
)
from md_simulations.torch_potentials.native.kernels import custom_compound  # noqa: E402
from md_simulations.torch_potentials.native.spec import UnsupportedForceError  # noqa: E402

from ..parity import (  # noqa: E402
    ENERGY_TOL,
    FORCE_TOL,
    assert_batch_invariance,
    assert_double_backward,
    assert_parity,
    native_energy_forces,
)

# openawsem's chi_term (k_chi = 251.04, chi0 = -0.71): a signed volume over |u||v||r|, with definitions
CHI = (
    "251.04*(chi*norm+0.71)^2;"
    "chi=crossproduct_x*r_cacb_x+crossproduct_y*r_cacb_y+crossproduct_z*r_cacb_z;"
    "crossproduct_x=(u_y*v_z-u_z*v_y);"
    "crossproduct_y=(u_z*v_x-u_x*v_z);"
    "crossproduct_z=(u_x*v_y-u_y*v_x);"
    "norm=1/((u_x*u_x+u_y*u_y+u_z*u_z)*(v_x*v_x+v_y*v_y+v_z*v_z)"
    "*(r_cacb_x*r_cacb_x+r_cacb_y*r_cacb_y+r_cacb_z*r_cacb_z))^0.5;"
    "r_cacb_x=x1-x4;r_cacb_y=y1-y4;r_cacb_z=z1-z4;"
    "u_x=x1-x2; u_y=y1-y2; u_z=z1-z2;"
    "v_x=x3-x1; v_y=y3-y1; v_z=z3-z1;"
)

# openawsem's rama_term with its three wells: two dihedrals of five particles, wells as globals
RAMA_PARAMETERS = {
    "k_rama": 8.368,
    **{f"w{i}": w for i, w in enumerate([1.3149, 1.32016, 1.0264])},
    **{f"sigma{i}": s for i, s in enumerate([15.398, 49.0521, 49.0954])},
    **{f"omega_phi{i}": o for i, o in enumerate([0.15, 0.25, 0.65])},
    **{f"phi0{i}": p for i, p in enumerate([-1.74, -1.265, 1.041])},
    **{f"omega_psi{i}": o for i, o in enumerate([0.65, 0.45, 0.25])},
    **{f"psi0{i}": p for i, p in enumerate([2.138, -0.318, 0.78])},
}
RAMA = (
    "-k_rama*("
    + "+".join(
        f"w{i}*exp(-sigma{i}*(omega_phi{i}*phi_term{i}^2+omega_psi{i}*psi_term{i}^2))"
        for i in range(3)
    )
    + ");"
    + "".join(
        f"phi_term{i}=cos(phi_{i}-phi0{i})-1; phi_{i}=dihedral(p1, p2, p3, p4);"
        f"psi_term{i}=cos(psi_{i}-psi0{i})-1; psi_{i}=dihedral(p2, p3, p4, p5);"
        for i in range(3)
    )
)


def _system(n: int, *forces) -> openmm.System:
    """A system of ``n`` unit-mass particles holding ``forces``."""
    system = openmm.System()
    for _ in range(n):
        system.addParticle(1.0)
    for force in forces:
        system.addForce(force)
    return system


def _positions(n: int, seed: int = 0) -> np.ndarray:
    """Seeded positions (nm) a few tenths of a nanometre apart."""
    return np.random.default_rng(seed).normal(0.0, 0.25, (n, 3))


def _compound(k: int, expression: str, bonds, parameters=(), globals_=None):
    """A ``CustomCompoundBondForce`` over ``k`` particles with per-bond ``parameters`` and ``globals_``."""
    force = openmm.CustomCompoundBondForce(k, expression)
    for name in parameters:
        force.addPerBondParameter(name)
    for name, value in (globals_ or {}).items():
        force.addGlobalParameter(name, value)
    for particles, values in bonds:
        force.addBond(particles, values)
    return force


def test_the_awsem_chi_and_rama_expressions_match_openmm_twice_differentiable():
    """AWSEM's chi (definitions, ``x1..z4``, a power of a sum) and rama (``dihedral`` of p1..p4 and p2..p5, wells as globals) match."""
    chi = _compound(4, CHI, [([0, 1, 2, 3], []), ([4, 5, 6, 7], []), ([3, 1, 5, 7], [])])
    rama = _compound(
        5, RAMA, [([0, 1, 2, 3, 4], []), ([3, 4, 5, 6, 7], [])], globals_=RAMA_PARAMETERS
    )
    for force in (chi, rama):
        system, pos = _system(8, force), _positions(8, 0)
        assert_parity(system, pos, "CustomCompoundBondForce")
        assert_double_backward(system_spec(system), pos)


def test_geometry_functions_match_openmm_and_a_singular_branch_has_no_nan_gradient():
    """``distance``, ``angle``, ``dihedral`` and their point forms agree with OpenMM; an unchosen singular ``select`` branch stays finite."""
    expression = (
        "a*distance(p1,p2)+b*angle(p1,p2,p3)+c*dihedral(p1,p2,p3,p4)"
        "+pointdistance(x1,y1,z1,x4,y4,z4)^2+pointangle(x2,y2,z2,x3,y3,z3,x4,y4,z4)"
        "+0.3*pointdihedral(x4,y4,z4,x3,y3,z3,x2,y2,z2,x1,y1,z1)"
    )
    force = _compound(
        4,
        expression,
        [([0, 1, 2, 3], [1.0, 2.0, 3.0]), ([5, 4, 3, 2], [0.5, -1.0, 2.5])],
        parameters=("a", "b", "c"),
    )
    system = _system(6, force)
    for seed in range(4):
        assert_parity(system, _positions(6, seed), "CustomCompoundBondForce")

    singular = _compound(
        4,
        "select(step(distance(p1,p2)-0.01), 1/distance(p1,p2), 0)",
        [([0, 1, 2, 3], []), ([2, 2, 1, 0], [])],
    )
    x = torch.tensor(_positions(4), requires_grad=True)
    e = energy(x, collate([system_spec(_system(4, singular))]))
    (grad,) = torch.autograd.grad(e.sum(), x)
    assert torch.isfinite(grad).all()  # the unchosen singular branch must not leak a NaN


def test_names_follow_the_bond_and_a_repeated_one_resolves_as_in_openmm():
    """``p1..pk`` and ``x1..zk`` are the k-th particle of the bond, whatever the atom indices; a repeated name is the
    coordinate, then the per-bond parameter, then the global; a constant gives one energy per bond."""
    force = _compound(
        3,
        "distance(p3,p1)*(x2-x3)+angle(p3,p1,p2)*(z1-y2)+pointdistance(x2,y2,z2,x1,y1,z1)",
        [([4, 0, 2], []), ([1, 3, 0], []), ([3, 1, 4], [])],
    )
    system = _system(5, force)
    for seed in range(3):
        assert_parity(system, _positions(5, seed), "CustomCompoundBondForce")
    # an asymmetric expression of coordinates: swapping the atoms of the bond changes the energy
    pos = _positions(3, 5)
    first = _system(3, _compound(2, "x1-2*y2+z1*x2", [([0, 1], [])]))
    second = _system(3, _compound(2, "x1-2*y2+z1*x2", [([1, 0], [])]))
    energies = [
        energy(torch.tensor(pos), collate([system_spec(s)])).item() for s in (first, second)
    ]
    assert energies[0] != pytest.approx(energies[1])
    for system in (first, second):
        assert_parity(system, pos, "CustomCompoundBondForce")

    clash = _compound(
        2,
        "x1*k+y2*w",
        [([0, 1], [3.0, 9.0])],
        parameters=("k", "x1"),
        globals_={"k": 5.0, "w": 2.0},
    )
    system, pos = _system(2, clash), _positions(2)
    assert_parity(system, pos, "CustomCompoundBondForce")
    e = energy(torch.tensor(pos), collate([system_spec(system)])).item()
    assert e == pytest.approx(
        pos[0, 0] * 3.0 + pos[1, 1] * 2.0
    )  # x1 is the coordinate, k the per-bond value

    constant = _system(3, _compound(2, "2.5", [([0, 1], []), ([1, 2], [])]))
    assert_parity(constant, _positions(3), "CustomCompoundBondForce")


@pytest.mark.parametrize("offset", [-0.02, 0.02, 0.0])
@pytest.mark.parametrize("side", [1.0, -1.0])
def test_dihedral_sign_is_the_torsion_kernels(side, offset):
    """``dihedral`` equals ``theta`` of ``CustomTorsionForce`` (and OpenMM's) on both sides of the branch cut."""
    phi = side * (np.pi - abs(offset)) if offset else 0.0
    pos = np.array(
        [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [np.cos(phi), np.sin(phi), 1.0]]
    )
    compound = _compound(
        4, "3*dihedral(p1,p2,p3,p4)+(dihedral(p1,p2,p3,p4)-0.4)^2", [([0, 1, 2, 3], [])]
    )
    torsion = openmm.CustomTorsionForce("3*theta+(theta-0.4)^2")
    torsion.addTorsion(0, 1, 2, 3, [])
    system = _system(4, compound)
    assert_parity(system, pos, "CustomCompoundBondForce")
    native = [
        energy(torch.tensor(pos), collate([system_spec(system)])).item(),
        energy(torch.tensor(pos), collate([system_spec(_system(4, torsion))])).item(),
    ]
    assert native[0] == pytest.approx(native[1], abs=1e-12)


def test_table_with_per_bond_index_and_globals():
    """A ``Discrete2DFunction`` indexed by a per-bond parameter and a floored angle, as in AWSEM's template terms."""
    sizes = (3, 6)
    values = np.random.default_rng(0).uniform(-2.0, 2.0, sizes[0] * sizes[1]).tolist()
    expression = (
        "k*((v2-v1)*angle+v1*angle_2-v2*angle_1)/(angle_2-angle_1);"
        "v1=ml_table(index, angle_index_1); v2=ml_table(index, angle_index_2);"
        "angle_1=-3.2+1.28*angle_index_1; angle_2=-3.2+1.28*angle_index_2;"
        "angle_index_2=angle_index_1+1;"
        "angle_index_1=min(4, floor((angle+3.2)/1.28));"
        "angle=dihedral(p1, p2, p3, p4)"
    )
    force = _compound(
        4,
        expression,
        [([0, 1, 2, 3], [0.0]), ([1, 2, 3, 4], [1.0]), ([4, 3, 2, 0], [2.0])],
        parameters=("index",),
        globals_={"k": 2.5},
    )
    force.addTabulatedFunction("ml_table", openmm.Discrete2DFunction(*sizes, values))
    system = _system(5, force)
    for seed in range(5):
        assert_parity(system, _positions(5, seed), "CustomCompoundBondForce")
    assert_double_backward(system_spec(system), _positions(5, 0))
    (term,) = system_spec(system).terms
    assert term.meta["tables"]["ml_table"]["sizes"] == list(sizes)


def test_unsupported_configurations_raise():
    """Periodic forces, energy parameter derivatives, ``Continuous*`` tables, undefined names and a particle the bond lacks raise."""
    periodic = _compound(2, "distance(p1,p2)", [([0, 1], [])])
    periodic.setUsesPeriodicBoundaryConditions(True)
    with pytest.raises(UnsupportedForceError, match="periodic"):
        custom_compound.from_force(periodic, None)

    derivative = _compound(2, "lam*distance(p1,p2)", [([0, 1], [])], globals_={"lam": 1.0})
    derivative.addEnergyParameterDerivative("lam")
    with pytest.raises(UnsupportedForceError, match="derivatives"):
        system_spec(_system(2, derivative))

    continuous = _compound(2, "f(distance(p1,p2))", [([0, 1], [])])
    continuous.addTabulatedFunction("f", openmm.Continuous1DFunction([0.0, 1.0, 4.0], 0.0, 2.0))
    with pytest.raises(UnsupportedForceError, match="Continuous1DFunction"):
        system_spec(_system(2, continuous))

    undefined = _compound(2, "kk*x1", [([0, 1], [])])
    with pytest.raises(UnsupportedForceError, match="kk"):
        system_spec(_system(2, undefined))

    for text in ("distance(p1,p5)", "distance(p1,x2)", "angle(p1,p2)", "distance(p1,p2,p3)"):
        with pytest.raises(ExpressionError):
            compile_expression(text, particles=4)


def test_collation_groups_and_batch_invariance():
    """Equal expressions and tables share a group, a different expression, global or table makes another."""

    def system(expression: str, scale: float, n: int = 4, table_shift: float = 0.0):
        force = _compound(
            3,
            expression,
            [([i, i + 1, i + 2], [float(i)]) for i in range(n - 2)],
            parameters=("index",),
            globals_={"scale": scale},
        )
        force.addTabulatedFunction("tab", openmm.Discrete1DFunction([1.0 + table_shift, 2.0, 3.0]))
        return _system(n, force)

    text = "scale*tab(index)*angle(p1,p2,p3)"
    systems = [
        system(text, 1.0),
        system(text, 1.0, 5),  # same group as the first
        system(text, 2.0),  # other global
        system(text, 1.0, table_shift=0.5),  # other table
        system("scale*distance(p1,p3)*tab(index)", 1.0),  # other expression
    ]
    specs = [system_spec(s) for s in systems]
    assert len(collate(specs).groups) == 4
    positions = [_positions(s.getNumParticles(), i) for i, s in enumerate(systems)]
    assert_batch_invariance(specs, positions)
    for s, pos in zip(systems, positions, strict=True):
        assert_parity(s, pos)


def test_the_awsem_bead_system_matches_openmm_per_force_class_and_through_the_all_atom_map(
    fixture_systems, tmp_path
) -> None:
    """Villin's AWSEM bead system, with and without a memory term, equals Reference per force class on every
    conformer, and scoring all-atom positions gives its energy and forces by input atom (virtual sites included)."""
    pytest.importorskip("Bio", reason="requires the 'awsem' extra")
    _patch_openawsem_imports()
    pytest.importorskip("openawsem", reason="requires the 'awsem' extra")
    fixture = fixture_systems["villin-amber14-vac"]
    memory = tmp_path / "mem.pdb"
    with open(memory, "w") as handle:
        app.PDBFile.writeFile(fixture.topology, fixture.conformers[0] * unit.nanometer, handle)
    fields = dict(system="villin", output_subdir="villin", input_pdb="a.pdb", use_helical=True)
    plain = AwsemConfig(**fields)
    with_memory = AwsemConfig(**fields, use_associative_memory=True, memory_pdbs=[str(memory)])

    n_forces = []
    for config in (plain, with_memory):
        built, source, topology = _scoring_system(
            config, fixture.topology, fixture.conformers[0], None, True
        )
        spec = _compile_spec(built, source, topology)
        reference = system_spec(built.system)
        assert reference.source is None and spec.source is not None
        names = [type(f).__name__ for f in built.system.getForces()]
        n_forces.append(len(names))
        assert names.count("CustomHbondForce") == 3  # beta terms 1, 2 and 3
        classes = set(names)
        assert {
            "CustomGBForce",
            "CustomHbondForce",
            "CustomCompoundBondForce",
            "CustomBondForce",
        } <= classes
        real = source >= 0
        for conformer in fixture.conformers:
            bead_pos = np.array(conformer)[np.where(real, source, 0)]
            for name in sorted(classes):
                assert_parity(built.system, bead_pos, name)
            e_input, f_input = native_energy_forces(spec, np.array(conformer))
            e_bead, f_bead = native_energy_forces(reference, bead_pos)
            torch.testing.assert_close(
                torch.tensor(e_input), torch.tensor(e_bead), **ENERGY_TOL, check_dtype=False
            )
            expected = np.zeros_like(f_input)
            expected[source[real]] = f_bead[real]
            torch.testing.assert_close(torch.tensor(f_input), torch.tensor(expected), **FORCE_TOL)
    assert n_forces[1] == n_forces[0] + 1  # the memory term is one force beside the default ones
