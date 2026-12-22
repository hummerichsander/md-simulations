"""``energy``: the native energy pass equals OpenMM force by force, per sample and per term.

The parity harness (``parity.py``) compares against a Reference ``Context`` in float64, on one small
and one large fixture system; the kernels' own files hold the per-force-class parity."""

import copy
import dataclasses
from types import SimpleNamespace

import pytest
import torch
from torch.testing import assert_close

pytest.importorskip("openmm", reason="requires the 'simulate' extra")
import openmm  # noqa: E402
import openmm.unit as unit  # noqa: E402

from md_simulations.torch_potentials.native import (  # noqa: E402
    SystemSpec,
    TermSpec,
    collate,
    energy,
    energy_terms,
    register_kernel,
    system_spec,
    term_key,
)

from .parity import (  # noqa: E402
    ENERGY_TOL,
    FORCE_TOL,
    assert_batch_invariance,
    assert_double_backward,
    assert_parity,
    openmm_terms,
    subsystem,
)

SUM_TOL = {"rtol": 1e-12, "atol": 1e-10}  # the entries add up to the total, up to summation order
ALA2, VILLIN = "ala2-amber14-obc2", "villin-amber14-gbn2"

register_kernel(
    "ones",
    SimpleNamespace(
        FORCE_CLASSES=("OnesForce",),
        from_force=lambda force, system: [],
        energy=lambda pos, term, batch: pos.new_ones(batch.size),
    ),
)
register_kernel(
    "misshapen",
    SimpleNamespace(
        FORCE_CLASSES=("MisshapenForce",),
        from_force=lambda force, system: [],
        energy=lambda pos, term, batch: pos.new_ones(batch.size + 1),
    ),
)


def _f64(array) -> torch.Tensor:
    """``array`` as a float64 tensor."""
    return torch.as_tensor(array, dtype=torch.float64)


def _kernel_spec(kernel: str) -> SystemSpec:
    """A two-particle system holding one hand-built term of ``kernel``, with no label."""
    return SystemSpec(
        n_particles=2, n_input=2, terms=[TermSpec(kernel=kernel, key=term_key(kernel, {}))]
    )


def _with_inserted_angle(system: openmm.System) -> openmm.System:
    """A copy of ``system`` whose force 0 is an extra ``HarmonicAngleForce`` (everything else shifts by one)."""
    out = subsystem(system, None)
    originals = [copy.deepcopy(force) for force in out.getForces()]
    for index in reversed(range(out.getNumForces())):
        out.removeForce(index)
    extra = openmm.HarmonicAngleForce()
    extra.addAngle(0, 1, 2, 1.9, 150.0)
    out.addForce(extra)
    for force in originals:
        out.addForce(force)
    return out


def _openmm_energy(system: openmm.System, pos, groups: int) -> float:
    """OpenMM Reference's potential energy of ``system`` at ``pos`` for ``getState(groups=groups)``."""
    context = openmm.Context(
        system, openmm.VerletIntegrator(0.001), openmm.Platform.getPlatformByName("Reference")
    )
    context.setPositions(pos)
    context.computeVirtualSites()
    state = context.getState(getEnergy=True, groups=groups)
    return state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)


def test_energy_equals_openmm_force_by_force_on_a_small_and_a_large_system(fixture_systems) -> None:
    """Energy and forces equal OpenMM's on ala2 (input and near-clash conformers) and villin, class by class."""
    ala2, villin = fixture_systems[ALA2], fixture_systems[VILLIN]
    for fixture, conformers in ((ala2, (0, 3)), (villin, (0,))):
        spec = system_spec(fixture.system)
        for conformer in conformers:
            assert_parity(fixture.system, fixture.conformers[conformer], spec=spec)
    for class_name in ("NonbondedForce", "CustomGBForce"):
        assert_parity(villin.system, villin.conformers[1], class_name)


def test_a_heterogeneous_batch_equals_the_systems_one_at_a_time(fixture_systems) -> None:
    """A batch of three different systems equals each alone and any reordering of the batch."""
    names = ("ala2-amber14-vac", ALA2, VILLIN)
    assert_batch_invariance(
        [system_spec(fixture_systems[n].system) for n in names],
        [fixture_systems[n].conformers[1] for n in names],
    )


def test_energy_terms_equal_openmms_per_force_and_sum_to_the_energy(fixture_systems) -> None:
    """Each entry is keyed by its force's label, equals that force's OpenMM energy and force, and they sum to ``energy``."""
    fixture = fixture_systems[ALA2]
    spec, pos = system_spec(fixture.system), fixture.conformers[0]
    reference = openmm_terms(fixture.system, pos)
    x = _f64(pos).requires_grad_(True)
    collated = collate([spec])
    terms = energy_terms(x, collated)

    assert set(terms) == {str(term.label) for term in spec.terms}
    assert_close(sum(terms.values()), energy(x, collated), **SUM_TOL)
    for term in spec.terms:
        kind, e_ref, f_ref = reference[term.label.index]
        assert kind == term.label.kind
        entry = terms[str(term.label)]
        assert_close(entry, _f64([e_ref]), **ENERGY_TOL)
        (grad,) = torch.autograd.grad(entry.sum(), x, retain_graph=True)
        assert_close(-grad, _f64(f_ref), **FORCE_TOL)


def test_a_group_merging_forces_of_other_positions_is_split_by_label_per_sample(
    fixture_systems,
) -> None:
    """Equal forces at other positions share a collation group but are reported under their own labels; a term without a label under its key."""
    fixture = fixture_systems["ala2-amber14-vac"]
    shifted = _with_inserted_angle(fixture.system)
    pos = fixture.conformers[0]
    x = _f64(torch.cat([_f64(pos)] * 2))
    terms = energy_terms(x, collate([system_spec(fixture.system), system_spec(shifted)]))

    kinds = [type(f).__name__ for f in fixture.system.getForces()]
    bond = kinds.index("HarmonicBondForce")
    plain, moved = openmm_terms(fixture.system, pos), openmm_terms(shifted, pos)
    # The bond force sits at `bond` in sample 0 and at `bond + 1` in sample 1: one group, two labels.
    assert_close(terms[f"{bond}:HarmonicBondForce"], _f64([plain[bond][1], 0.0]), **ENERGY_TOL)
    assert_close(
        terms[f"{bond + 1}:HarmonicBondForce"], _f64([0.0, moved[bond + 1][1]]), **ENERGY_TOL
    )
    assert_close(terms["0:HarmonicAngleForce"], _f64([0.0, moved[0][1]]), **ENERGY_TOL)

    unlabelled = _kernel_spec("ones")
    (key,) = energy_terms(_f64(torch.zeros(2, 3)), collate([unlabelled]))
    assert key == unlabelled.terms[0].key


def test_groups_select_like_openmm_and_mask_the_samples_of_a_merged_group(fixture_systems) -> None:
    """With forces in two force groups ``groups=`` selects as ``getState(groups=...)``, per sample where a group merges."""
    fixture = fixture_systems[ALA2]
    system = subsystem(fixture.system, None)
    for force in system.getForces():
        force.setForceGroup(1 if type(force).__name__ in ("NonbondedForce", "CustomGBForce") else 0)
    spec, pos = system_spec(system), fixture.conformers[0]
    collated, x = collate([spec]), _f64(pos)
    for groups in (-1, {1}, 2, {0, 1}, set()):
        mask = sum(1 << g for g in groups) if isinstance(groups, set) else groups
        expected = _f64(_openmm_energy(system, pos, mask))
        assert_close(energy(x, collated, groups=groups)[0], expected, **ENERGY_TOL)
        terms = energy_terms(x, collated, groups=groups)
        for term in spec.terms:  # an entry exists exactly for the forces of a selected group
            assert (str(term.label) in terms) == bool(mask >> term.label.group & 1)
        assert_close(sum((v[0] for v in terms.values()), _f64(0.0)), expected, **ENERGY_TOL)

    a, b = system_spec(fixture.system), system_spec(fixture.system)
    for term in b.terms:
        term.label = dataclasses.replace(term.label, group=1)
    merged, both = collate([a, b]), _f64(torch.cat([_f64(pos)] * 2))
    total = energy(both, merged)
    assert len(merged.groups) == len(a.terms)  # every term merged into one group
    assert_close(energy(both, merged, groups={0}), torch.stack([total[0], _f64(0.0)]), **SUM_TOL)
    assert_close(energy(both, merged, groups={1}), torch.stack([_f64(0.0), total[1]]), **SUM_TOL)


def test_the_force_is_differentiable_a_second_time(fixture_systems) -> None:
    """A Hessian-vector product through the native force matches a finite difference of the force."""
    assert_double_backward(
        system_spec(fixture_systems[ALA2].system), fixture_systems[ALA2].conformers[0]
    )
    # GBn2's neck term jumps within 1e-6 nm of one of villin's pairs, so the difference must be finer.
    villin = fixture_systems[VILLIN]
    assert_double_backward(system_spec(villin.system), villin.conformers[0], step=1e-7)


def test_a_batch_a_group_or_a_kernel_that_does_not_fit_raises() -> None:
    """Positions of the wrong shape, a force group outside 0 to 31 and a kernel returning the wrong shape all raise."""
    collated = collate([_kernel_spec("ones")])
    with pytest.raises(ValueError, match=r"positions have shape \(3, 3\), want \(2, 3\)"):
        energy(torch.zeros(3, 3), collated)
    with pytest.raises(ValueError, match="0..31"):
        energy(torch.zeros(2, 3), collated, groups={32})
    with pytest.raises(RuntimeError, match="kernel 'misshapen' returned shape"):
        energy(torch.zeros(2, 3), collate([_kernel_spec("misshapen")]))
