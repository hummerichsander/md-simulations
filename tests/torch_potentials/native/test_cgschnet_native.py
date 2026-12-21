"""The native CGSchNet kernel against ``CGSchNetPotential``, on the hermetic fake mlcg modules.

No mlcg and no data files: ``protein_neighbor_lists`` (which builds mlcg neighbour lists) is
replaced by a stub in the one test that compiles from an all-atom topology."""

import mdtraj as md
import pytest
import torch
from torch import Tensor, nn

from md_simulations.cgschnet import native as cgnative
from md_simulations.cgschnet.native import cgschnet_spec, cgschnet_spec_from_template
from md_simulations.cgschnet.potential import (
    CGSchNetCheckpoint,
    CGSchNetPotential,
    prune_empty_terms,
)
from md_simulations.config.base import CGSchNetConfig
from md_simulations.torch_potentials.native.batch import collate
from md_simulations.torch_potentials.native.energy import energy, energy_terms
from md_simulations.torch_potentials.native.registry import kernel
from md_simulations.torch_potentials.native.spec import UnsupportedForceError

from ...cgschnet.fakes import (
    _FakeAtomicData,
    _FakeBondPrior,
    _FakeExcludingSchNet,
    _FakeSchNet,
    _FakeSumOut,
    _topology,
)


def _models() -> dict[str, nn.Module]:
    """The model both systems share: SchNet and two priors."""
    return {
        "SchNet": _FakeSchNet(),
        "bonds": _FakeBondPrior("bonds"),
        "skip": _FakeBondPrior("skip", k=1.3, r0=0.8),
    }


def _pairs(n: int, step: int) -> Tensor:
    """``(2, n - step)`` pairs ``(i, i + step)``."""
    return torch.tensor([list(range(n - step)), list(range(step, n))])


def _template(n: int, with_skip: bool) -> _FakeAtomicData:
    """A one-frame template of ``n`` beads; ``skip`` pairs beads two apart when present."""
    neighbor_list = {}
    for name, step in (("bonds", 1), ("skip", 2)):
        if name == "skip" and not with_skip:
            continue
        mapping = _pairs(n, step)
        neighbor_list[name] = {
            "tag": name,
            "order": 2,
            "index_mapping": mapping,
            "rcut": None,
            "mapping_batch": torch.zeros(mapping.shape[1], dtype=torch.long),
        }
    return _FakeAtomicData(
        pos=torch.zeros(n, 3),
        atom_types=torch.arange(1, n + 1),
        n_atoms=torch.tensor([n]),
        neighbor_list=neighbor_list,
    )


def _potential(models: dict[str, nn.Module], n: int, with_skip: bool) -> CGSchNetPotential:
    """The reference ``CGSchNetPotential`` of one system, in float64 and kJ/mol = model units."""
    topology = md.Topology()
    residue = topology.add_residue("ALA", topology.add_chain())
    for _ in range(n):
        topology.add_atom("CA", md.element.carbon, residue)
    template = _template(n, with_skip)
    kept, template.neighbor_list, _ = prune_empty_terms(models, template.neighbor_list)
    return CGSchNetPotential(kept, template, topology, dtype=torch.float64, energy_to_kjmol=1.0)


def _spec(models: dict[str, nn.Module], n: int, with_skip: bool, **kwargs):
    """The native spec of one system, in the same units."""
    return cgschnet_spec_from_template(
        models, _template(n, with_skip), energy_to_kjmol=1.0, **kwargs
    )


@pytest.fixture
def systems() -> tuple[dict[str, nn.Module], list[Tensor]]:
    """Shared models and flat positions (nm) of a 6-bead system and a 4-bead one."""
    torch.manual_seed(0)
    models = _models()
    base = torch.arange(10, dtype=torch.float64).unsqueeze(-1).repeat(1, 3) * 0.15
    return models, [base[:6] + 0.02 * torch.randn(6, 3), base[6:] + 0.02 * torch.randn(4, 3)]


def test_heterogeneous_batch_matches_potential(systems) -> None:
    """Two systems of different size, the second without the ``skip`` term, equal one potential each."""
    models, (x0, x1) = systems
    collated = collate([_spec(models, 6, True), _spec(models, 4, False)])
    batched = energy(torch.cat([x0, x1]), collated)

    expected = torch.stack([_potential(models, 6, True)(x0), _potential(models, 4, False)(x1)])
    assert batched.shape == (2,)
    torch.testing.assert_close(batched, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("lacking_last", [True, False])
def test_missing_term_last_sample(systems, lacking_last: bool) -> None:
    """A prior that the last (or first) sample lacks still gives ``(B,)`` energies, zero for that sample's share."""
    models, (x0, x1) = systems
    full, bare = _spec(models, 6, True), _spec(models, 4, False)
    specs, xs = ([full, bare], [x0, x1]) if lacking_last else ([bare, full], [x1, x0])
    potentials = (
        [_potential(models, 6, True), _potential(models, 4, False)]
        if lacking_last
        else [_potential(models, 4, False), _potential(models, 6, True)]
    )

    batched = energy(torch.cat(xs), collate(specs))

    assert batched.shape == (2,)
    expected = torch.stack([p(x) for p, x in zip(potentials, xs)])
    torch.testing.assert_close(batched, expected, rtol=1e-12, atol=1e-12)


def test_no_grad_into_model(systems) -> None:
    """Backward through the energy reaches the positions and leaves the model's parameters untouched."""
    models, (x0, x1) = systems
    collated = collate([_spec(models, 6, True), _spec(models, 4, False)])
    pos = torch.cat([x0, x1]).requires_grad_(True)

    energy(pos, collated).sum().backward()

    assert pos.grad is not None and pos.grad.abs().sum() > 0
    parameters = [p for m in models.values() for p in m.parameters()]
    assert parameters and all(not p.requires_grad and p.grad is None for p in parameters)


def test_gradient_and_double_backward(systems) -> None:
    """The batched energy passes gradcheck and has a nonzero Hessian-vector product."""
    models, (x0, x1) = systems
    collated = collate([_spec(models, 6, True), _spec(models, 4, False)])
    pos = torch.cat([x0, x1]).requires_grad_(True)

    assert torch.autograd.gradcheck(lambda p: energy(p, collated), (pos,), atol=1e-6)

    probe = torch.randn(pos.shape, dtype=pos.dtype, generator=torch.Generator().manual_seed(0))
    gradient = torch.autograd.grad(energy(pos, collated).sum(), pos, create_graph=True)[0]
    hvp = torch.autograd.grad((gradient * probe).sum(), pos)[0]
    assert torch.isfinite(hvp).all() and hvp.abs().sum() > 0


def test_samples_are_independent(systems) -> None:
    """Moving one sample leaves the other's energy unchanged, which catches wrong index offsets."""
    models, (x0, x1) = systems
    collated = collate([_spec(models, 6, True), _spec(models, 4, False)])
    before = energy(torch.cat([x0, x1]), collated)
    after = energy(torch.cat([x0 + 0.3, x1]), collated)

    assert not torch.allclose(before[0], after[0])
    assert torch.equal(before[1], after[1])


def test_repeated_system_in_one_batch(systems) -> None:
    """The same spec twice (one key, one model) gives each copy its own energy."""
    models, (x0, _) = systems
    spec = _spec(models, 6, True)
    both = energy(torch.cat([x0, x0 + 0.1]), collate([spec, spec]))
    reference = _potential(models, 6, True)
    torch.testing.assert_close(both, torch.stack([reference(x0), reference(x0 + 0.1)]))


def test_source_maps_input_atoms_to_beads(systems) -> None:
    """Positions of more atoms than beads are read through ``source``."""
    models, _ = systems
    source = torch.tensor([0, 2, 3, 5, 6, 8])
    spec = _spec(models, 6, True, source=source, n_input=9)
    assert spec.n_input == 9 and spec.n_particles == 6

    atoms = torch.randn(9, 3, dtype=torch.float64)
    got = energy(atoms, collate([spec]))
    torch.testing.assert_close(got, _potential(models, 6, True)(atoms[source]).reshape(1))


def test_source_and_bead_count_are_checked(systems) -> None:
    """A source of the wrong length, or beads without a source for a larger input, raise."""
    models, _ = systems
    with pytest.raises(ValueError, match="source has 3 entries"):
        _spec(models, 6, True, source=torch.tensor([0, 1, 2]))
    with pytest.raises(ValueError, match="need a source"):
        _spec(models, 6, True, n_input=9)


def test_model_follows_the_position_dtype(systems) -> None:
    """A float32 batch runs in float32 and returns float32 energies close to float64."""
    models, (x0, x1) = systems
    pos = torch.cat([x0, x1])
    high = energy(pos, collate([_spec(models, 6, True), _spec(models, 4, False)]))

    collated = collate([_spec(models, 6, True), _spec(models, 4, False)], dtype=torch.float32)
    low = energy(pos.to(torch.float32), collated)

    assert low.dtype == torch.float32
    torch.testing.assert_close(low.to(torch.float64), high, rtol=1e-5, atol=1e-5)


def test_models_do_not_share_a_group(systems) -> None:
    """Two checkpoints' ``SchNet`` terms land in separate groups, since the key holds the model's id."""
    models, (x0, x1) = systems
    other = _models()
    collated = collate([_spec(models, 6, True), _spec(other, 4, False)])
    schnet_groups = [g for g, (_, t) in collated.groups.items() if t.meta["name"] == "SchNet"]
    assert len(schnet_groups) == 2

    got = energy(torch.cat([x0, x1]), collated)
    expected = torch.stack([_potential(models, 6, True)(x0), _potential(other, 4, False)(x1)])
    torch.testing.assert_close(got, expected, rtol=1e-12, atol=1e-12)


def test_kernel_is_registered_and_refuses_openmm_forces() -> None:
    """Importing the module registers ``cgschnet``; it compiles no OpenMM force."""
    assert kernel("cgschnet") is cgnative
    assert cgnative.FORCE_CLASSES == ()
    with pytest.raises(UnsupportedForceError, match="checkpoint"):
        cgnative.from_force(object(), object())


def test_cgschnet_spec_maps_all_atoms_to_beads(monkeypatch: pytest.MonkeyPatch) -> None:
    """``cgschnet_spec`` reads N CA CB C O out of an all-atom topology through ``source``."""
    topology = md.Topology()
    chain = topology.add_chain()
    for name, atoms in (("ALA", ("N", "H", "CA", "CB", "C", "O")), ("GLY", ("N", "CA", "C", "O"))):
        residue = topology.add_residue(name, chain)
        for atom in atoms:
            element = md.element.hydrogen if atom == "H" else md.element.carbon
            topology.add_atom(atom, element, residue)
    n_beads = 9  # ALA: N CA CB C O, GLY: N CA C O; the amide H is no bead

    def stub_lists(aa_topology, indices):
        """Bond neighbour lists on consecutive beads, standing in for mlcg's builder."""
        mapping = _pairs(len(indices), 1)
        return {
            "bonds": {
                "tag": "bonds",
                "order": 2,
                "index_mapping": mapping,
                "rcut": None,
                "mapping_batch": torch.zeros(mapping.shape[1], dtype=torch.long),
            }
        }

    monkeypatch.setattr(cgnative, "protein_neighbor_lists", stub_lists)
    models = {"SchNet": _FakeSchNet(), "bonds": _FakeBondPrior("bonds")}
    config = CGSchNetConfig(
        system="fake",
        output_subdir="fake/CGSchNet",
        input_pdb="cg.pdb",
        model_file="model.pt",
        configurations_file="configs.pt",
        model_energy_unit="kJ/mol",
    )
    ckpt = CGSchNetCheckpoint(
        config, _FakeSumOut(models), [_template(n_beads, False)], _topology(["ALA"], ("N",))
    )

    spec = cgschnet_spec(ckpt, topology)

    assert spec.n_input == topology.n_atoms == 10
    assert spec.n_particles == n_beads
    # Atoms: ALA N H CA CB C O, GLY N CA C O. Beads in mlcg's order, skipping the H.
    assert spec.source.tolist() == [0, 2, 3, 4, 5, 6, 7, 8, 9]

    atoms = torch.randn(10, 3, dtype=torch.float64)
    got = energy(atoms, collate([spec]))
    reference = _potential(models, n_beads, False)
    torch.testing.assert_close(got, reference(atoms[spec.source]).reshape(1))


def test_excluded_pairs_follow_each_sample(systems) -> None:
    """Each sample's ``excluded_pairs`` reach the radius-graph term in its own bead numbering."""
    _, (x0, x1) = systems
    models = {"SchNet": _FakeExcludingSchNet(), "bonds": _FakeBondPrior("bonds")}

    def spec(n: int):
        """A system whose bonded neighbours are excluded from the radius graph."""
        template = _template(n, False)
        template.excluded_pairs = {"excluded_order": 2, "index_mapping": _pairs(n, 1)}
        return cgschnet_spec_from_template(models, template, energy_to_kjmol=1.0)

    def expected(x: Tensor) -> Tensor:
        """The radius-graph energy of one system without its bonded pairs, plus its bonds."""
        n = x.shape[0]
        i, j = torch.triu_indices(n, n, 1)
        far = j - i > 1
        radial = torch.exp(-(x[i[far]] - x[j[far]]).norm(dim=-1) * 10.0).sum()
        return radial + _potential({"bonds": models["bonds"]}, n, False)(x)

    got = energy(torch.cat([x0, x1]), collate([spec(6), spec(4)]))
    torch.testing.assert_close(got, torch.stack([expected(x0), expected(x1)]))


def test_terms_are_labelled_by_their_position_before_pruning(systems) -> None:
    """A term is ``"<k>:cgschnet:<name>"``, ``k`` its place in the model, so a pruned prior leaves a gap."""
    models, (x0, x1) = systems
    full, bare = _spec(models, 6, True), _spec(models, 4, False)
    assert [str(t.label) for t in full.terms] == [
        "0:cgschnet:SchNet",
        "1:cgschnet:bonds",
        "2:cgschnet:skip",
    ]
    assert [str(t.label) for t in bare.terms] == ["0:cgschnet:SchNet", "1:cgschnet:bonds"]
    gap = _spec(
        {"SchNet": models["SchNet"], "skip": models["skip"], "bonds": models["bonds"]}, 4, False
    )
    assert [str(t.label) for t in gap.terms] == ["0:cgschnet:SchNet", "2:cgschnet:bonds"]

    collated = collate([full, bare])
    x = torch.cat([x0, x1])
    terms = energy_terms(x, collated)
    assert list(terms) == ["0:cgschnet:SchNet", "1:cgschnet:bonds", "2:cgschnet:skip"]
    torch.testing.assert_close(sum(terms.values()), energy(x, collated), rtol=1e-12, atol=1e-12)
    assert terms["2:cgschnet:skip"][1] == 0 and terms["2:cgschnet:skip"][0] != 0
