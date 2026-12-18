"""Per-term energies (``energy_terms``, ``TermLabel``): each OpenMM force reported on its own.

The entries equal OpenMM Reference's energy of that force alone and sum to ``energy``; a collation
group that merges forces of different positions is split per sample; ``groups=`` selects like
OpenMM's ``getState(groups=...)``."""

import copy
import dataclasses
import logging
from pathlib import Path

import mdtraj as md
import numpy as np
import pytest

pytest.importorskip("openmm", reason="requires the 'simulate' extra")
import openmm  # noqa: E402
import openmm.unit as unit  # noqa: E402
import torch  # noqa: E402
from torch.testing import assert_close  # noqa: E402

from md_simulations.config.base import AmberConfig, AwsemConfig  # noqa: E402
from md_simulations.engines import build_engine  # noqa: E402
from md_simulations.engines.awsem import _patch_openawsem_imports  # noqa: E402
from md_simulations.torch_potentials import (  # noqa: E402
    MappedPotential,
    NativePotential,
    build_potential,
)
from md_simulations.torch_potentials.build import _compile_spec, _scoring_system  # noqa: E402
from md_simulations.torch_potentials.native import (  # noqa: E402
    TermLabel,
    collate,
    energy,
    energy_terms,
    system_spec,
)

from .parity import (  # noqa: E402
    ENERGY_TOL,
    FORCE_TOL,
    build_fixture_systems,
    openmm_terms,
    subsystem,
)

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures"
SUM_TOL = {"rtol": 1e-12, "atol": 1e-10}  # the entries add up to the total, up to summation order


def _f64(array) -> torch.Tensor:
    """``array`` as a float64 tensor."""
    return torch.as_tensor(np.asarray(array), dtype=torch.float64)


def _single(spec, pos) -> dict[str, torch.Tensor]:
    """``energy_terms`` of one spec at ``pos``, each entry a scalar, after checking they sum to ``energy``."""
    collated, x = collate([spec]), _f64(pos)
    terms = energy_terms(x, collated)
    assert_close(sum(terms.values()), energy(x, collated), **SUM_TOL)
    return {key: value[0] for key, value in terms.items()}


def _assert_matches_openmm(spec, terms, system, pos) -> None:
    """Each labelled entry equals OpenMM's energy of its force alone; a force without one has energy 0."""
    reference = openmm_terms(system, pos)
    labels = {str(term.label): term.label for term in spec.terms}
    assert set(terms) == set(labels)
    for key, label in labels.items():
        kind, e_ref, _ = reference[label.index]
        assert kind == label.kind
        assert_close(terms[key], _f64(e_ref), **ENERGY_TOL, msg=lambda m, k=key: f"{k}: {m}")
    used = {label.index for label in labels.values()}
    for index, (kind, e_ref, _) in enumerate(reference):
        if index not in used:
            assert abs(e_ref) < 1e-9, f"force {index} ({kind}) has no entry but energy {e_ref}"


@pytest.fixture(scope="module", params=list(build_fixture_systems()))
def fixture_name(request) -> str:
    """The name of each fixture system, one case per system."""
    return request.param


def test_entries_equal_openmm_per_force(fixture_systems, fixture_name) -> None:
    """On every fixture system and conformer the entries sum to ``energy`` and equal each OpenMM force."""
    fixture = fixture_systems[fixture_name]
    spec = system_spec(fixture.system)
    forces = list(fixture.system.getForces())
    labels = [term.label for term in spec.terms]
    # One term per force (decision 40), so the label names one term, and the labels are unique.
    assert len(set(labels)) == len(labels)
    assert [label.index for label in labels] == sorted(label.index for label in labels)
    for term in spec.terms:
        force = forces[term.label.index]
        assert term.label == TermLabel(
            term.label.index, type(force).__name__, force.getName(), force.getForceGroup()
        )
    for conformer in (0, len(fixture.conformers) - 1):  # the input and the near-clash
        pos = fixture.conformers[conformer]
        _assert_matches_openmm(spec, _single(spec, pos), fixture.system, pos)


def test_labels_are_equal_across_two_compilations(fixture_systems, fixture_name) -> None:
    """Compiling the same system twice labels its terms identically, keys included."""
    system = fixture_systems[fixture_name].system
    first, second = system_spec(system), system_spec(system)
    assert [t.label for t in first.terms] == [t.label for t in second.terms]
    assert [str(t.label) for t in first.terms] == [str(t.label) for t in second.terms]


def test_forces_per_term_are_one_autograd_pass_each(fixture_systems) -> None:
    """``autograd.grad(terms[k].sum(), x, retain_graph=True)`` gives the force of one OpenMM force."""
    fixture = fixture_systems["ala2-amber14-obc2"]
    spec, pos = system_spec(fixture.system), fixture.conformers[0]
    reference = openmm_terms(fixture.system, pos)
    x = _f64(pos).requires_grad_(True)
    terms = energy_terms(x, collate([spec]))
    for term in spec.terms:
        (grad,) = torch.autograd.grad(terms[str(term.label)].sum(), x, retain_graph=True)
        assert_close(-grad, _f64(reference[term.label.index][2]), **FORCE_TOL)


def test_label_text_and_unlabelled_terms(fixture_systems) -> None:
    """``str(label)`` adds the name only when it differs from the class; hand-built terms use the group name."""
    assert str(TermLabel(14, "CustomHbondForce", "CustomHbondForce", 0)) == "14:CustomHbondForce"
    assert str(TermLabel(2, "NonbondedForce", "elec", 3)) == "2:NonbondedForce:elec"

    system = subsystem(fixture_systems["ala2-amber14-obc2"].system, "NonbondedForce")
    system.getForce(0).setName("elec")
    system.getForce(0).setForceGroup(3)
    (term,) = system_spec(system).terms
    assert term.label == TermLabel(0, "NonbondedForce", "elec", 3)

    spec = system_spec(fixture_systems["ala2-amber14-obc2"].system)
    for term in spec.terms:
        term.label = None
    collated = collate([spec])
    pos = _f64(fixture_systems["ala2-amber14-obc2"].conformers[0])
    terms = energy_terms(pos, collated)
    assert set(terms) == set(collated.groups)
    assert_close(sum(terms.values()), energy(pos, collated), **SUM_TOL)
    assert energy_terms(pos, collated, groups={1}) == {}  # unlabelled terms are in force group 0
    assert not energy(pos, collated, groups={1}).any()


@pytest.fixture(scope="module")
def villin_awsem(fixture_systems):
    """``(built, source, spec, conformers)`` of the villin AWSEM bead system, all-atom input."""
    pytest.importorskip("Bio", reason="requires the 'awsem' extra")
    _patch_openawsem_imports()
    pytest.importorskip("openawsem", reason="requires the 'awsem' extra")
    fixture = fixture_systems["villin-amber14-vac"]
    config = AwsemConfig(
        system="villin", output_subdir="villin", input_pdb="a.pdb", use_helical=True
    )
    built, source, topology = _scoring_system(
        config, fixture.topology, fixture.conformers[0], None, True
    )
    return built, source, _compile_spec(built, source, topology), fixture.conformers


def test_awsem_beads_report_every_force(villin_awsem) -> None:
    """From all-atom input the AWSEM terms equal OpenMM's bead forces, the three beta terms apart."""
    built, source, spec, conformers = villin_awsem
    assert spec.source is not None
    for conformer in conformers[:2]:
        terms = _single(spec, conformer)
        beads = np.asarray(conformer)[np.where(np.asarray(source) >= 0, source, 0)]
        _assert_matches_openmm(spec, terms, built.system, beads)
    hbond = [
        index
        for index, force in enumerate(built.system.getForces())
        if type(force).__name__ == "CustomHbondForce"
    ]
    assert len(hbond) == 3  # beta terms 1, 2 and 3: one kernel, no names
    keys = [str(t.label) for t in spec.terms if t.label.kind == "CustomHbondForce"]
    assert len(set(keys)) == 3
    assert [t.label.index for t in spec.terms if t.label.kind == "CustomHbondForce"] == hbond


def _ala2_config() -> AmberConfig:
    """An unconstrained implicit-solvent AMBER config for the ala2 fixture."""
    return AmberConfig(
        system="ala2",
        output_subdir="ala2",
        input_pdb="ala2.pdb",
        forcefield=["amber14-all.xml", "implicit/gbn2.xml"],
        implicit_solvent=True,
        constraints="none",
    )


@pytest.fixture(scope="module")
def ala2_built():
    """The engine's own ala2 system: mdtraj topology and nm positions."""
    system = build_engine(_ala2_config(), FIXTURES, logging.getLogger("test")).build_system()
    return md.Topology.from_openmm(system.topology), np.array(
        system.positions.value_in_unit(unit.nanometer)
    )


def test_mapped_potential_reports_terms_of_heavy_atoms(ala2_built) -> None:
    """``MappedPotential.energy_terms`` places the hydrogens, so entries equal OpenMM's at the placed atoms."""
    top, pos = ala2_built
    config = _ala2_config()
    pot = build_potential(top, config, data_root=FIXTURES, hydrogens="virtual")
    assert isinstance(pot, MappedPotential) and isinstance(pot.inner, NativePotential)
    x = _f64(pos[pot.input_atoms.numpy()])
    terms = pot.energy_terms(x)
    assert_close(sum(terms.values()), pot(x), **SUM_TOL)
    assert all(value.dim() == 0 for value in terms.values())
    built, _, _ = _scoring_system(config, top, pos, FIXTURES, True)
    placed = pot.place(x).detach().numpy()
    _assert_matches_openmm(pot.inner.spec, {k: v for k, v in terms.items()}, built.system, placed)

    frames = torch.stack([x, x + 0.01])
    batched = pot.energy_terms(frames)
    assert all(value.shape == (2,) for value in batched.values())
    assert_close(sum(batched.values()), pot(frames), **SUM_TOL)

    # The entries are differentiable in the heavy atoms, through the placement.
    leaf = x.clone().requires_grad_(True)
    entry = next(iter(pot.energy_terms(leaf).values()))
    assert torch.autograd.grad(entry, leaf)[0].abs().max() > 0


def test_mapped_potential_over_the_ase_route_raises(ala2_built) -> None:
    """The ASE ``Potential`` has no per-term energies: ``MappedPotential`` says so, naming the backend."""
    top, pos = ala2_built
    pot = build_potential(
        top,
        _ala2_config(),
        data_root=FIXTURES,
        hydrogens="virtual",
        backend="ase",
        platform="Reference",
    )
    with pytest.raises(TypeError, match="backend='native'"):
        pot.energy_terms(_f64(pos[pot.input_atoms.numpy()]))


def _expected_groups(specs) -> int:
    """Number of collation groups of ``specs``: distinct (key, n-th occurrence in a system)."""
    found = set()
    for spec in specs:
        seen: dict[str, int] = {}
        for term in spec.terms:
            n = seen.get(term.key, 0)
            seen[term.key] = n + 1
            found.add((term.key, n))
    return len(found)


def _batch_terms(specs, positions) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """``energy_terms`` and ``energy`` of the batch of ``specs`` at ``positions`` (one array per spec)."""
    collated = collate(specs)
    assert len(collated.groups) == _expected_groups(specs)  # labels are not in the key
    x = torch.cat([_f64(p) for p in positions])
    return energy_terms(x, collated), energy(x, collated)


def _assert_batch_equals_singles(specs, positions) -> dict[str, torch.Tensor]:
    """Each sample's entries equal those of its spec alone, and 0 where it has none."""
    terms, total = _batch_terms(specs, positions)
    assert_close(sum(terms.values()), total, **SUM_TOL)
    for b, (spec, pos) in enumerate(zip(specs, positions)):
        alone = _single(spec, pos)
        for key, value in terms.items():
            expected = alone.get(key, _f64(0.0))
            assert_close(value[b], expected, **SUM_TOL, msg=lambda m, k=key, b=b: f"{k}[{b}]: {m}")
    return terms


def test_heterogeneous_batches_report_per_sample(fixture_systems) -> None:
    """A force only some samples have (CMAP; a GB force) is 0 for the others; groups are unchanged."""
    f = fixture_systems
    v14, v19 = f["villin-amber14-vac"], f["villin-amber19-vac"]
    classes = [{type(x).__name__ for x in v.system.getForces()} for v in (v14, v19)]
    assert ("CMAPTorsionForce" in classes[0]) != ("CMAPTorsionForce" in classes[1])
    specs = [system_spec(v14.system), system_spec(v19.system)]
    terms = _assert_batch_equals_singles(specs, [v14.conformers[0], v19.conformers[0]])
    (cmap,) = [k for k in terms if "CMAPTorsionForce" in k]
    has = int("CMAPTorsionForce" in classes[1])
    assert terms[cmap][1 - has] == 0 and terms[cmap][has] != 0

    vac, obc2 = f["ala2-amber14-vac"], f["ala2-amber14-obc2"]
    specs = [system_spec(vac.system), system_spec(obc2.system)]
    terms = _assert_batch_equals_singles(specs, [vac.conformers[0], obc2.conformers[0]])
    (gb,) = [k for k in terms if "CustomGBForce" in k]
    assert terms[gb][0] == 0 and terms[gb][1] != 0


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


def test_merged_group_with_different_labels_splits_per_sample(fixture_systems) -> None:
    """Forces of equal constants at other positions share a group but are reported under their own labels."""
    fixture = fixture_systems["ala2-amber14-vac"]
    shifted = _with_inserted_angle(fixture.system)
    specs = [system_spec(fixture.system), system_spec(shifted)]
    pos = fixture.conformers[0]
    terms = _assert_batch_equals_singles(specs, [pos, pos])

    kinds = [type(f).__name__ for f in fixture.system.getForces()]
    bond, angle = kinds.index("HarmonicBondForce"), kinds.index("HarmonicAngleForce")
    plain, moved = openmm_terms(fixture.system, pos), openmm_terms(shifted, pos)
    # The bond force sits at `bond` in sample 0 and at `bond + 1` in sample 1: one group, two labels.
    keys = [k for k in terms if k.endswith("HarmonicBondForce")]
    assert sorted(keys) == sorted([f"{bond}:HarmonicBondForce", f"{bond + 1}:HarmonicBondForce"])
    assert_close(terms[f"{bond}:HarmonicBondForce"], _f64([plain[bond][1], 0.0]), **ENERGY_TOL)
    assert_close(
        terms[f"{bond + 1}:HarmonicBondForce"], _f64([0.0, moved[bond + 1][1]]), **ENERGY_TOL
    )
    # The inserted angle force is index 0 in sample 1 only, the original one is reported at angle + 1.
    assert_close(terms["0:HarmonicAngleForce"], _f64([0.0, moved[0][1]]), **ENERGY_TOL)
    assert_close(
        terms[f"{angle + 1}:HarmonicAngleForce"], _f64([0.0, moved[angle + 1][1]]), **ENERGY_TOL
    )
    assert_close(terms[f"{angle}:HarmonicAngleForce"], _f64([plain[angle][1], 0.0]), **ENERGY_TOL)


def _energy_of_groups(system: openmm.System, pos, groups) -> float:
    """OpenMM Reference's potential energy of ``system`` at ``pos`` for ``getState(groups=groups)``."""
    context = openmm.Context(
        system, openmm.VerletIntegrator(0.001), openmm.Platform.getPlatformByName("Reference")
    )
    context.setPositions(pos)
    context.computeVirtualSites()
    state = context.getState(getEnergy=True, groups=groups)
    return state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)


@pytest.mark.parametrize("groups", [-1, {0}, {1}, {2}, 2, 3, {0, 1}, set(), 0])
def test_groups_select_like_openmm(fixture_systems, groups) -> None:
    """With forces in two force groups, ``groups=`` selects as ``getState(groups=...)``."""
    fixture = fixture_systems["ala2-amber14-obc2"]
    system = subsystem(fixture.system, None)
    for force in system.getForces():
        force.setForceGroup(1 if type(force).__name__ in ("NonbondedForce", "CustomGBForce") else 0)
    spec, pos = system_spec(system), fixture.conformers[0]
    collated, x = collate([spec]), _f64(pos)
    mask = sum(1 << g for g in groups) if isinstance(groups, set) else groups
    expected = _energy_of_groups(system, pos, mask)

    assert_close(energy(x, collated, groups=groups)[0], _f64(expected), **ENERGY_TOL)
    terms = energy_terms(x, collated, groups=groups)
    for term in spec.terms:  # an entry exists exactly for the forces of a selected group
        assert (str(term.label) in terms) == bool(mask >> term.label.group & 1)
    total = sum((v[0] for v in terms.values()), _f64(0.0))
    assert_close(total, _f64(expected), **ENERGY_TOL)


def test_groups_mask_samples_of_a_merged_group(fixture_systems) -> None:
    """A group whose members sit in different force groups counts only the selected samples."""
    fixture = fixture_systems["ala2-amber14-vac"]
    a, b = system_spec(fixture.system), system_spec(fixture.system)
    for term in b.terms:
        term.label = dataclasses.replace(term.label, group=1)
    pos = [fixture.conformers[0]] * 2
    collated = collate([a, b])
    x = torch.cat([_f64(p) for p in pos])
    total = energy(x, collated)
    assert len(collated.groups) == len(system_spec(fixture.system).terms)  # all merged
    assert_close(energy(x, collated, groups={0}), torch.stack([total[0], _f64(0.0)]), **SUM_TOL)
    assert_close(energy(x, collated, groups={1}), torch.stack([_f64(0.0), total[1]]), **SUM_TOL)
    assert_close(energy(x, collated, groups={0, 1}), total, **SUM_TOL)
    only_one = energy_terms(x, collated, groups={1})
    assert all(value[0] == 0 for value in only_one.values())
    with pytest.raises(ValueError, match="0..31"):
        energy(x, collated, groups={32})


def test_native_potential_energy_terms(fixture_systems) -> None:
    """Scalar entries for ``(N, 3)``, ``(F,)`` for ``(F, N, 3)``; mixed precision entries sum to its total."""
    fixture = fixture_systems["ala2-amber14-obc2"]
    top, spec = md.Topology.from_openmm(fixture.topology), system_spec(fixture.system)
    x = _f64(fixture.conformers)
    for precision in ("double", "mixed"):
        pot = NativePotential(spec, top, precision=precision)
        single = pot.energy_terms(x[0])
        assert all(v.dim() == 0 for v in single.values())
        assert_close(sum(single.values()), pot(x[0]), **SUM_TOL)
        frames = pot.energy_terms(x)
        assert all(v.shape == (4,) for v in frames.values())
        assert_close(sum(frames.values()), pot(x), **SUM_TOL)
    with pytest.raises(ValueError, match="positions"):
        pot.energy_terms(x[0, :-1])


def test_energy_terms_with_compile(fixture_systems) -> None:
    """``energy_terms`` on ``compile=True`` equals the eager entries (skipped where torch.compile cannot run)."""
    try:
        compiled = torch.compile(lambda t: t * 2.0 + 1.0, dynamic=True)
        assert_close(compiled(torch.ones(3)), torch.full((3,), 3.0))
    except Exception as error:
        pytest.skip(f"torch.compile cannot run here: {type(error).__name__}: {error}")
    fixture = fixture_systems["ala2-amber14-obc2"]
    top, spec = md.Topology.from_openmm(fixture.topology), system_spec(fixture.system)
    x = _f64(fixture.conformers[:2])
    eager = NativePotential(spec, top).energy_terms(x)
    fast = NativePotential(spec, top, compile=True).energy_terms(x)
    assert set(eager) == set(fast)
    for key in eager:
        assert_close(fast[key], eager[key], **ENERGY_TOL)


def test_energy_without_groups_reads_no_labels(fixture_systems) -> None:
    """``energy`` at ``groups=-1`` sums every group, even one whose ``labels`` are empty."""
    fixture = fixture_systems["ala2-amber14-obc2"]
    collated = collate([system_spec(fixture.system)])
    pos = _f64(fixture.conformers[0])
    expected = energy(pos, collated)
    for name, (kernel_name, term) in list(collated.groups.items()):
        collated.groups[name] = (kernel_name, dataclasses.replace(term, labels={}))
    assert_close(energy(pos, collated), expected, rtol=0, atol=0)
