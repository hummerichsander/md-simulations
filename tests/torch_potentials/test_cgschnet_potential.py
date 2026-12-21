"""Hermetic tests for the native CGSchNet potential -- no mlcg, no data files.

The fakes here are not conveniences, they are the contract: production code must reach
an mlcg ``AtomicData`` through plain attribute access and ``copy.deepcopy`` only (never
``AtomicData(**kw)``, ``.clone()``, ``.to()`` or ``in``), and must survive a prior that
``scatter``s without ``dim_size``. If either assumption breaks, these tests fail long
before anything touches a 390 MB checkpoint.

The directory ``conftest`` already skips on a missing torch and defaults to float64."""

import copy
import importlib
import inspect
import logging
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import mdtraj as md
import pytest
import torch
from torch import Tensor, nn

import md_simulations.cgschnet.potential as potential_module
from md_simulations.cgschnet.potential import (
    CGSchNetCheckpoint,
    CGSchNetPotential,
    _check_backbone_embeddings,
    bead_permutation,
    prune_empty_terms,
    unwrap_energy_models,
)
from md_simulations.config.base import CGSchNetConfig
from md_simulations.torch_potentials.protocol import PotentialLike

from ..cgschnet.fakes import (
    _FakeBondPrior,
    _FakeExcludingSchNet,
    _FakeGradientsOut,
    _FakeSchNet,
    _FakeSumOut,
    _system,
    _topology,
)

MODEL_ORDER = ("N", "CA", "CB", "C", "O")
CALLER_ORDER = ("N", "CA", "C", "O", "CB")


@pytest.fixture
def potential() -> CGSchNetPotential:
    """A 6-bead potential with no permutation and float64 terms."""
    models, template = _system(6)
    return CGSchNetPotential(
        models,
        template,
        _topology(["ALA", "ALA"], MODEL_ORDER[:3]),
        dtype=torch.float64,
        energy_to_kjmol=1.0,
    )


@pytest.fixture
def coords() -> Tensor:
    """Four well-separated frames of 6 beads, in nm.

    :return: A ``(4, 6, 3)`` tensor."""
    torch.manual_seed(0)
    base = torch.arange(6, dtype=torch.float64).unsqueeze(-1).repeat(1, 3) * 0.15
    return base.unsqueeze(0) + 0.02 * torch.randn(4, 6, 3, dtype=torch.float64)


def test_satisfies_potential_like(potential: CGSchNetPotential) -> None:
    """The potential is structurally interchangeable with ``Potential``."""
    assert isinstance(potential, PotentialLike)
    assert potential.n_atoms == 6
    assert potential.terms == ("SchNet", "bonds")
    assert potential.permutation is None


def test_batched_matches_per_frame(potential: CGSchNetPotential, coords: Tensor) -> None:
    """A batched call equals looping over frames one at a time."""
    batched = potential(coords)
    assert batched.shape == (4,)
    per_frame = torch.stack([potential(frame) for frame in coords])
    assert torch.allclose(batched, per_frame)


def test_single_frame_returns_scalar(potential: CGSchNetPotential, coords: Tensor) -> None:
    """A ``(N, 3)`` input yields a 0-dim energy, not a length-1 vector."""
    assert potential(coords[0]).shape == torch.Size([])


def test_frames_are_independent(potential: CGSchNetPotential, coords: Tensor) -> None:
    """Perturbing one frame leaves the others' energies untouched, which catches off-by-one per-frame index offsets."""
    before = potential(coords)
    moved = coords.clone()
    moved[2] += 0.3
    after = potential(moved)

    assert not torch.allclose(before[2], after[2])
    assert torch.equal(before[[0, 1, 3]], after[[0, 1, 3]])


@pytest.mark.parametrize("chunk", [1, 2, 3, 4, 16])
def test_chunking_does_not_change_the_answer(
    potential: CGSchNetPotential, coords: Tensor, chunk: int
) -> None:
    """Every ``max_batch_frames`` gives the same energies."""
    reference = potential(coords)
    potential._max_batch_frames = chunk
    assert torch.allclose(potential(coords), reference)


def test_gradcheck(potential: CGSchNetPotential, coords: Tensor) -> None:
    """The energy's analytic gradient matches finite differences."""
    x = coords[:2].clone().requires_grad_(True)
    assert torch.autograd.gradcheck(potential, (x,), atol=1e-6)


def test_double_backward(potential: CGSchNetPotential, coords: Tensor) -> None:
    """Second derivatives exist -- the payoff of not going through the ASE bridge."""
    x = coords[:2].clone().requires_grad_(True)
    probe = torch.randn(x.shape, dtype=x.dtype, generator=torch.Generator().manual_seed(0))

    gradient = torch.autograd.grad(potential(x).sum(), x, create_graph=True)[0]
    hessian_vector = torch.autograd.grad((gradient * probe).sum(), x)[0]
    assert torch.isfinite(hessian_vector).all()
    assert hessian_vector.abs().sum() > 0


def test_works_under_no_grad(potential: CGSchNetPotential, coords: Tensor) -> None:
    """The potential is callable inside ``torch.no_grad()``."""
    with torch.no_grad():
        energy = potential(coords)
    assert energy.shape == (4,) and torch.isfinite(energy).all()
    assert not energy.requires_grad


def test_float32_input_round_trips(potential: CGSchNetPotential, coords: Tensor) -> None:
    """A float32 input returns a float32 energy close to the float64 answer."""
    energy = potential(coords.to(torch.float32))
    assert energy.dtype == torch.float32
    assert torch.allclose(energy.to(torch.float64), potential(coords), atol=1e-5)


def test_unitcell_is_rejected(potential: CGSchNetPotential, coords: Tensor) -> None:
    """A supplied box raises rather than being silently ignored."""
    with pytest.raises(NotImplementedError, match="non-periodic"):
        potential(coords, unitcell_lengths=torch.ones(3, dtype=torch.float64))
    with pytest.raises(NotImplementedError, match="non-periodic"):
        potential(coords, unitcell_angles=torch.full((3,), 90.0, dtype=torch.float64))


@pytest.mark.parametrize("shape", [(6,), (4, 5, 3), (4, 6, 2), (2, 4, 6, 3)])
def test_bad_shapes_are_rejected(potential: CGSchNetPotential, shape: tuple[int, ...]) -> None:
    """Malformed position shapes raise ``ValueError``."""
    with pytest.raises(ValueError):
        potential(torch.zeros(shape, dtype=torch.float64))


def test_to_moves_dtype_and_clears_the_cache(potential: CGSchNetPotential, coords: Tensor) -> None:
    """``to()`` re-casts the model and drops cached batches pinned to the old dtype."""
    reference = potential(coords)
    assert potential._batch_cache  # populated by the call above

    potential.to(dtype=torch.float32)
    assert not potential._batch_cache

    energy = potential(coords)
    assert torch.allclose(energy, reference, atol=1e-5)


def test_parameters_are_frozen(potential: CGSchNetPotential) -> None:
    """Model parameters do not require grad, so a caller's backward cannot touch them."""
    for module in potential._models.values():
        assert all(not p.requires_grad for p in module.parameters())


def test_masses_are_dropped(potential: CGSchNetPotential, coords: Tensor) -> None:
    """The integrator-only ``masses`` field is removed from the batch."""
    potential(coords)
    batch = potential._batch_cache[4]
    assert getattr(batch, "masses", None) is None


def test_static_batch_is_cached(potential: CGSchNetPotential, coords: Tensor) -> None:
    """Repeated calls at one frame count reuse the same scaffold object."""
    potential(coords)
    first = potential._batch_cache[4]
    potential(coords + 0.1)
    assert potential._batch_cache[4] is first


def test_batch_index_fields(potential: CGSchNetPotential, coords: Tensor) -> None:
    """The hand-built batch carries the fields mlcg's SchNet requires."""
    potential(coords)
    batch = potential._batch_cache[4]

    assert torch.equal(batch.batch, torch.arange(4).repeat_interleave(6))
    assert torch.equal(batch.ptr, torch.arange(5) * 6)
    assert torch.equal(batch.n_atoms, torch.full((4,), 6))
    assert batch.atom_types.shape == (24,)

    bonds = batch.neighbor_list["bonds"]
    assert bonds["index_mapping"].shape == (2, 4 * 5)
    assert torch.equal(bonds["mapping_batch"], torch.arange(4).repeat_interleave(5))
    # frame-major blocks, each offset by frame * n_atoms
    assert torch.equal(
        bonds["index_mapping"][:, 5:10],
        potential._template.neighbor_list["bonds"]["index_mapping"] + 6,
    )


def test_unwrap_strips_force_heads() -> None:
    """``unwrap_energy_models`` returns the bare inner modules."""
    models, _ = _system(6)
    unwrapped = unwrap_energy_models(_FakeSumOut(models))

    assert set(unwrapped) == {"SchNet", "bonds"}
    assert not any(isinstance(m, _FakeGradientsOut) for m in unwrapped.values())
    assert isinstance(unwrapped["SchNet"], _FakeSchNet)


def test_unwrap_rejects_a_non_checkpoint() -> None:
    """A module without a ``models`` mapping is rejected."""
    with pytest.raises(ValueError, match="models"):
        unwrap_energy_models(nn.Linear(1, 1))


def test_priors_only_checkpoint_is_its_priors(coords: Tensor) -> None:
    """A checkpoint without SchNet loads, and scores exactly its prior terms."""
    models, template = _system(6)
    full = CGSchNetPotential(
        models,
        copy.deepcopy(template),
        _topology(["ALA", "ALA"], MODEL_ORDER[:3]),
        dtype=torch.float64,
        energy_to_kjmol=1.0,
    )
    kept, neighbor_list, _ = prune_empty_terms(
        unwrap_energy_models(_FakeSumOut({"bonds": _FakeBondPrior("bonds")})),
        template.neighbor_list,
    )
    template.neighbor_list = neighbor_list
    priors_only = CGSchNetPotential(
        kept,
        template,
        _topology(["ALA", "ALA"], MODEL_ORDER[:3]),
        dtype=torch.float64,
        energy_to_kjmol=1.0,
    )

    assert priors_only.terms == ("bonds",)
    x = coords * 10.0
    bonds = (2.0 * ((x[:, 1:] - x[:, :-1]).norm(dim=-1) - 1.0) ** 2).sum(-1)
    torch.testing.assert_close(priors_only(coords), bonds)
    torch.testing.assert_close(full(coords) - priors_only(coords), 0.5 * x.pow(2).sum((-2, -1)))


def test_wrapped_model_is_unusable_but_unwrapped_is_not() -> None:
    """The premise of this module: the wrapped checkpoint fails under ``no_grad``."""
    models, template = _system(6)
    wrapped = _FakeSumOut(models)

    data = copy.deepcopy(template)
    data.batch = torch.zeros(6, dtype=torch.long)
    data.pos = torch.randn(6, 3, dtype=torch.float64)
    with pytest.raises(RuntimeError, match="does not require grad"):
        with torch.no_grad():
            wrapped(data)

    potential = CGSchNetPotential(
        unwrap_energy_models(wrapped),
        template,
        _topology(["ALA", "ALA"], MODEL_ORDER[:3]),
        dtype=torch.float64,
    )
    with torch.no_grad():
        assert torch.isfinite(potential(torch.randn(6, 3, dtype=torch.float64)))


def test_prune_drops_empty_terms() -> None:
    """Zero-interaction terms and their modules are removed."""
    models, template = _system(6, empty_term=True)
    kept_models, kept_nl, pruned = prune_empty_terms(models, template.neighbor_list)

    assert pruned == ["ghost"]
    assert set(kept_models) == {"SchNet", "bonds"}
    assert set(kept_nl) == {"bonds"}


def test_prune_requires_a_surviving_prior() -> None:
    """An all-empty neighbour list is an error, not a silent SchNet-only potential."""
    models, template = _system(6)
    template.neighbor_list["bonds"]["index_mapping"] = torch.zeros((2, 0), dtype=torch.long)
    with pytest.raises(ValueError, match="no prior term survived"):
        prune_empty_terms(models, template.neighbor_list)


def test_unpruned_empty_term_raises_rather_than_collapsing() -> None:
    """An empty term that escapes pruning is caught by the per-term shape check, since mlcg's scatter would collapse the sum to length 0."""
    models, template = _system(6, empty_term=True)
    potential = CGSchNetPotential(
        models,
        template,
        _topology(["ALA", "ALA"], MODEL_ORDER[:3]),
        dtype=torch.float64,
    )
    with pytest.raises(RuntimeError, match="empty interaction list"):
        potential(torch.randn(2, 6, 3, dtype=torch.float64))


def test_backbone_check_rejects_residue_dependent_types() -> None:
    """A backbone bead typed differently across residues is caught."""
    topology = _topology(["ALA", "ALA"], MODEL_ORDER)
    atom_types = torch.arange(topology.n_atoms)
    with pytest.raises(ValueError, match="several embedding indices"):
        _check_backbone_embeddings(topology, atom_types)


def test_backbone_check_exempts_caps() -> None:
    """ACE's carbonyl C and NME's amide N may carry types of their own."""
    topology = md.Topology()
    chain = topology.add_chain()
    for resname, names in (("ACE", ["C"]), ("ALA", ["N", "CA", "CB", "C"]), ("NME", ["N"])):
        residue = topology.add_residue(resname, chain)
        for name in names:
            topology.add_atom(name, md.element.carbon, residue)
    _check_backbone_embeddings(topology, torch.arange(topology.n_atoms))


def test_permutation_is_identity_when_orders_agree() -> None:
    """Matching topologies give the identity permutation."""
    topology = _topology(["ALA", "GLY", "TRP"], MODEL_ORDER)
    assert bead_permutation(topology, topology) == list(range(topology.n_atoms))


def test_permutation_direction() -> None:
    """``perm[j]`` is the caller index feeding model slot ``j``, the convention that keeps trp-cage energies right."""
    residues = ["ASP", "ALA", "GLY"]
    model_top = _topology(residues, MODEL_ORDER)
    caller_top = _topology(residues, CALLER_ORDER)

    perm = bead_permutation(model_top, caller_top)
    assert perm[:5] == [0, 1, 4, 2, 3]
    assert sorted(perm) == list(range(model_top.n_atoms))

    model_keys = [(a.residue.index, a.name) for a in model_top.atoms]
    caller_keys = [(a.residue.index, a.name) for a in caller_top.atoms]
    assert model_keys == [caller_keys[i] for i in perm]


def test_permutation_round_trip(coords: Tensor) -> None:
    """Permuting the input is equivalent to letting the potential do it."""
    residues = ["ASP", "ALA", "GLY"]
    model_top = _topology(residues, MODEL_ORDER)
    caller_top = _topology(residues, CALLER_ORDER)
    n_atoms = model_top.n_atoms
    perm = bead_permutation(model_top, caller_top)

    models, template = _system(n_atoms)
    shared = dict(dtype=torch.float64, energy_to_kjmol=1.0)
    identity = CGSchNetPotential(models, copy.deepcopy(template), model_top, None, **shared)
    permuted = CGSchNetPotential(models, copy.deepcopy(template), caller_top, perm, **shared)

    torch.manual_seed(1)
    x_caller = torch.randn(3, n_atoms, 3, dtype=torch.float64, requires_grad=True)
    x_model = x_caller.detach()[:, perm, :].clone().requires_grad_(True)

    e_caller = permuted(x_caller)
    e_model = identity(x_model)
    assert torch.allclose(e_caller, e_model)

    e_caller.sum().backward()
    e_model.sum().backward()
    assert torch.allclose(x_caller.grad[:, perm, :], x_model.grad)


def test_permutation_rejects_a_bead_count_mismatch() -> None:
    """Different bead counts raise."""
    with pytest.raises(ValueError, match="bead count mismatch"):
        bead_permutation(_topology(["ALA"], MODEL_ORDER), _topology(["ALA", "ALA"], MODEL_ORDER))


def test_permutation_rejects_a_missing_bead() -> None:
    """A bead the model expects but the caller lacks raises, naming it."""
    model_top = _topology(["ALA", "ALA"], MODEL_ORDER)
    caller_top = _topology(["ALA", "ALA"], ("N", "CA", "CB", "C", "OXT"))
    with pytest.raises(ValueError, match="'O'"):
        bead_permutation(model_top, caller_top)


def test_permutation_rejects_a_residue_name_mismatch() -> None:
    """The same bead names on a different sequence raise."""
    model_top = _topology(["ALA", "TRP"], MODEL_ORDER)
    caller_top = _topology(["ALA", "PHE"], MODEL_ORDER)
    with pytest.raises(ValueError, match="different systems"):
        bead_permutation(model_top, caller_top)


def test_permutation_rejects_duplicate_beads() -> None:
    """A caller topology with a repeated bead name in one residue raises."""
    topology = md.Topology()
    chain = topology.add_chain()
    residue = topology.add_residue("ALA", chain)
    for name in ("N", "CA", "CA"):
        topology.add_atom(name, md.element.carbon, residue)
    with pytest.raises(ValueError, match="duplicate bead"):
        bead_permutation(_topology(["ALA"], ("N", "CA", "CB")), topology)


def test_forces_match_manual_autograd(potential: CGSchNetPotential, coords: Tensor) -> None:
    """``forces()`` is exactly ``-dU/dx``."""
    positions = coords.clone().requires_grad_(True)
    expected = -torch.autograd.grad(potential(positions).sum(), positions)[0]
    torch.testing.assert_close(potential.forces(coords), expected)


def test_forces_accept_a_single_frame(potential: CGSchNetPotential, coords: Tensor) -> None:
    """A ``(N, 3)`` input gives ``(N, 3)`` forces, like ``__call__`` gives a scalar."""
    assert potential.forces(coords[0]).shape == coords[0].shape


@pytest.fixture
def fast(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Make the CPU potentials eligible for the fast path, with a recording fake in place of ``FastForces``.

    :return: ``counts`` (frame counts built), ``error`` (raised by a build) and ``scale`` (forces are
        multiplied by it, so ``2.0`` fails the check)."""
    log = SimpleNamespace(counts=[], error=None, scale=1.0)

    class FakeFastForces:
        """Model-order forces by autograd through the fake terms."""

        def __init__(self, models, template, positions, *, device, dtype) -> None:
            if log.error is not None:
                raise log.error
            log.counts.append(positions.shape[0])
            topology = SimpleNamespace(n_atoms=positions.shape[1])
            self._terms = CGSchNetPotential(
                models, template, topology, dtype=dtype, energy_to_kjmol=1.0
            )
            self._positions = positions

        def __call__(self, positions: Tensor) -> Tensor:
            x = positions.detach().clone().requires_grad_(True)
            with torch.enable_grad():
                return -log.scale * torch.autograd.grad(self._terms._energy(x).sum(), x)[0]

        def check(self, reference: Tensor) -> None:
            if not torch.allclose(self(self._positions), reference):
                raise RuntimeError("the fast forces deviate")

    monkeypatch.setattr(potential_module, "unsupported_reason", lambda device, dtype: None)
    monkeypatch.setattr(potential_module, "FastForces", FakeFastForces)
    return log


def _autograd_forces(potential: CGSchNetPotential, x: Tensor) -> Tensor:
    """``-dU/dx`` through ``__call__``, the reference for every fast-force test."""
    x = x.detach().requires_grad_(True)
    return -torch.autograd.grad(potential(x).sum(), x)[0]


def _reordered_potential(**kwargs) -> CGSchNetPotential:
    """A 15-bead potential on a reordered topology, with model energy in kcal/mol."""
    residues = ["ASP", "ALA", "GLY"]
    model_top, caller_top = _topology(residues, MODEL_ORDER), _topology(residues, CALLER_ORDER)
    models, template = _system(model_top.n_atoms)
    permutation = bead_permutation(model_top, caller_top)
    return CGSchNetPotential(
        models,
        template,
        caller_top,
        permutation,
        **{"dtype": torch.float64, "energy_to_kjmol": 4.184, **kwargs},
    )


def test_fast_forces_undo_the_permutation(fast: SimpleNamespace) -> None:
    """On a reordered topology the fast forces equal autograd's, in the caller's bead order and units."""
    potential = _reordered_potential()
    x = torch.randn(3, potential.n_atoms, 3, dtype=torch.float64)

    torch.testing.assert_close(potential.forces(x), _autograd_forces(potential, x))
    assert fast.counts == [3]


def test_fast_forces_chunk_by_frame_count(fast: SimpleNamespace) -> None:
    """Seven frames at ``max_batch_frames=3`` use the graphs of 3 and 1 frames, each built once."""
    potential = _reordered_potential(max_batch_frames=3)
    x = torch.randn(7, potential.n_atoms, 3, dtype=torch.float64)

    torch.testing.assert_close(potential.forces(x), _autograd_forces(potential, x))
    torch.testing.assert_close(potential.forces(x), _autograd_forces(potential, x))
    assert sorted(fast.counts) == [1, 3]

    single = potential.forces(x[0].float())
    assert single.shape == x[0].shape and single.dtype == torch.float32


def test_fast_forces_keep_the_fast_path_off_when_asked(fast: SimpleNamespace) -> None:
    """``fast_forces=False`` builds nothing and is plain autograd."""
    potential = _reordered_potential(fast_forces=False)
    x = torch.randn(2, potential.n_atoms, 3, dtype=torch.float64)

    torch.testing.assert_close(potential.forces(x), _autograd_forces(potential, x))
    assert fast.counts == []


@pytest.mark.parametrize("failure", ["build", "check"])
def test_automatic_falls_back_once(
    fast: SimpleNamespace, caplog: pytest.LogCaptureFixture, failure: str
) -> None:
    """A failed build or check warns once and uses autograd until ``to()``, which tries the fast path again."""
    potential = _reordered_potential()
    x = torch.randn(2, potential.n_atoms, 3, dtype=torch.float64)
    expected = _autograd_forces(potential, x)
    if failure == "build":
        fast.error = RuntimeError("no graph")
    else:
        fast.scale = 2.0

    with caplog.at_level(logging.WARNING, logger=potential_module.logger.name):
        for _ in range(2):
            torch.testing.assert_close(potential.forces(x), expected)
    assert len([r for r in caplog.records if "fast forces" in r.message]) == 1

    built = len(fast.counts)
    fast.error, fast.scale = None, 1.0
    potential.to(dtype=torch.float64)
    torch.testing.assert_close(potential.forces(x), expected)
    assert fast.counts[built:] == [2]


def test_automatic_builds_at_most_four_frame_counts(
    fast: SimpleNamespace, caplog: pytest.LogCaptureFixture
) -> None:
    """A fifth frame count uses autograd and logs once; the built counts stay fast."""
    potential = _reordered_potential()
    xs = [torch.randn(n, potential.n_atoms, 3, dtype=torch.float64) for n in range(1, 6)]

    with caplog.at_level(logging.WARNING, logger=potential_module.logger.name):
        for x in xs + xs:
            torch.testing.assert_close(potential.forces(x), _autograd_forces(potential, x))
    assert fast.counts == [1, 2, 3, 4]
    assert len([r for r in caplog.records if "at most 4" in r.message]) == 1


def test_required_fast_forces_have_no_frame_count_limit_and_raise_on_failure(
    fast: SimpleNamespace,
) -> None:
    """``fast_forces=True`` builds a fifth count and lets a failed build propagate."""
    potential = _reordered_potential(fast_forces=True)
    for n in range(1, 6):
        potential.forces(torch.randn(n, potential.n_atoms, 3, dtype=torch.float64))
    assert fast.counts == [1, 2, 3, 4, 5]

    fast.error = RuntimeError("no graph")
    with pytest.raises(RuntimeError, match="no graph"):
        potential.forces(torch.randn(6, potential.n_atoms, 3, dtype=torch.float64))


def test_required_fast_forces_raise_on_cpu() -> None:
    """``fast_forces=True`` names why the fast path cannot run on the CPU, at construction."""
    with pytest.raises(ValueError, match="not CUDA"):
        _reordered_potential(fast_forces=True)


def test_required_fast_forces_raise_in_to_before_moving(monkeypatch: pytest.MonkeyPatch) -> None:
    """``to()`` onto a target the fast path cannot serve raises and leaves the potential as it was."""
    monkeypatch.setattr(
        potential_module,
        "unsupported_reason",
        lambda device, dtype: None if dtype == torch.float32 else f"the dtype is {dtype}",
    )
    potential = _reordered_potential(fast_forces=True, dtype=torch.float32)

    with pytest.raises(ValueError, match="float64"):
        potential.to(dtype=torch.float64)
    assert potential._dtype == torch.float32
    assert potential._models["SchNet"].scale.dtype == torch.float32


def test_to_drops_the_fast_path(fast: SimpleNamespace) -> None:
    """``to()`` discards the built graphs, which pin the old device and dtype."""
    potential = _reordered_potential()
    x = torch.randn(2, potential.n_atoms, 3, dtype=torch.float64)
    potential.forces(x)
    assert potential._fast

    potential.to(dtype=torch.float64)
    assert not potential._fast
    potential.forces(x)
    assert fast.counts == [2, 2]


def _excluding_potential(**kwargs) -> CGSchNetPotential:
    """A 6-bead potential whose radius-graph term leaves out the bonded pairs, as mlcg 0.3.0 does."""
    models, template = _system(6)
    models["SchNet"] = _FakeExcludingSchNet()
    template.excluded_pairs = {
        "excluded_order": 2,
        "index_mapping": template.neighbor_list["bonds"]["index_mapping"].clone(),
    }
    return CGSchNetPotential(
        models,
        template,
        _topology(["ALA", "ALA"], MODEL_ORDER[:3]),
        dtype=torch.float64,
        energy_to_kjmol=1.0,
        **kwargs,
    )


@pytest.mark.parametrize("chunk", [64, 2])
def test_excluded_pairs_follow_each_frame(coords: Tensor, chunk: int) -> None:
    """A frame batch applies every frame's excluded pairs: energies and forces equal the frames alone."""
    potential = _excluding_potential(max_batch_frames=chunk)
    frames = coords[:3]
    assert not torch.allclose(frames[0], frames[1])
    alone = torch.stack([potential(frame) for frame in frames])
    torch.testing.assert_close(potential(frames), alone)
    torch.testing.assert_close(
        potential.forces(frames), torch.stack([potential.forces(frame) for frame in frames])
    )


def test_excluded_pairs_do_not_alias_the_template() -> None:
    """The batch holds offset copies of the excluded pairs; the one-frame template keeps its own."""
    potential = _excluding_potential()
    potential(torch.zeros(3, 6, 3, dtype=torch.float64) + torch.arange(6.0).view(1, 6, 1))
    pairs = potential._template.excluded_pairs["index_mapping"]
    batch = potential._static_batch(3).excluded_pairs
    assert pairs.shape == (2, 5)
    assert batch["index_mapping"].shape == (2, 15)
    assert batch["excluded_order"] == 2
    assert batch["index_mapping"][:, 5:10].tolist() == (pairs + 6).tolist()


def test_template_without_excluded_pairs_builds_no_such_field(
    potential: CGSchNetPotential, coords: Tensor
) -> None:
    """No ``excluded_pairs`` on the template, none on the batch."""
    potential(coords)
    assert not hasattr(potential._static_batch(4), "excluded_pairs")


def test_module_does_not_import_mlcg() -> None:
    """Importing the module must not pull in mlcg or torch-geometric; run in a subprocess, since this session may already have imported mlcg."""
    code = (
        "import sys, importlib;"
        "importlib.import_module('md_simulations.cgschnet.potential');"
        "importlib.import_module('md_simulations.cgschnet.fast_forces');"
        "assert 'mlcg' not in sys.modules, 'mlcg imported';"
        "assert 'torch_geometric' not in sys.modules, 'torch_geometric imported';"
        "print('ok')"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "ok" in result.stdout


def test_package_root_exports_cgschnet_potential() -> None:
    """``CGSchNetPotential`` is reachable from the package root."""
    package = importlib.import_module("md_simulations.torch_potentials")
    assert package.CGSchNetPotential is CGSchNetPotential
    assert "CGSchNetPotential" in package.__all__


def _bead_types(i: int) -> Tensor:
    """Embedding indices of configuration ``i``: residue-independent per bead name, offset by ``10 * i``."""
    return torch.tensor([1, 2, 3, 1, 2, 3]) + 10 * i


def _write_checkpoint(
    directory: Path, *, n_configurations: int = 2, with_schnet: bool = True, bare: bool = False
) -> None:
    """Write ``model.pt``, ``configs.pt`` and ``cg.pdb`` for a 6-bead fake system.

    Configuration ``i`` has ``atom_types`` starting at ``10 * i + 1``, so a copy is identifiable.

    :param n_configurations: How many configurations ``configs.pt`` holds; 0 writes one bare
        ``AtomicData`` instead of a list.
    :param with_schnet: Keep the ``SchNet`` term; ``False`` writes a priors-only checkpoint."""
    models, _ = _system(6)
    if not with_schnet:
        models.pop("SchNet")
    torch.save(_FakeSumOut(models), directory / "model.pt")

    configurations = []
    for i in range(max(n_configurations, 1)):
        _, template = _system(6)
        template.atom_types = _bead_types(i)
        configurations.append(template)
    torch.save(configurations if n_configurations else configurations[0], directory / "configs.pt")

    top = _topology(["ALA", "ALA"], MODEL_ORDER[:3])
    md.Trajectory(torch.zeros(1, 6, 3).numpy(), top).save_pdb(str(directory / "cg.pdb"))


def _checkpoint_config(**overrides) -> CGSchNetConfig:
    """A cgschnet config pointing at the files :func:`_write_checkpoint` writes."""
    return CGSchNetConfig(
        system="fake",
        output_subdir="fake/CGSchNet",
        input_pdb="cg.pdb",
        model_file="model.pt",
        configurations_file="configs.pt",
        **overrides,
    )


def test_checkpoint_loads_the_three_files(tmp_path: Path) -> None:
    """``load`` exposes the model, a configuration list, the bead topology and the energy unit."""
    _write_checkpoint(tmp_path)
    ckpt = CGSchNetCheckpoint.load(_checkpoint_config(), tmp_path)

    assert isinstance(ckpt.model, _FakeSumOut)
    assert len(ckpt.configurations) == 2
    assert ckpt.bead_topology.n_atoms == 6
    assert ckpt.energy_unit == "kcal/mol"


def test_checkpoint_wraps_a_bare_configuration_in_a_list(tmp_path: Path) -> None:
    """A ``configurations_file`` holding one ``AtomicData`` loads as a one-element list."""
    _write_checkpoint(tmp_path, n_configurations=0)
    ckpt = CGSchNetCheckpoint.load(_checkpoint_config(), tmp_path)
    assert isinstance(ckpt.configurations, list)
    assert len(ckpt.configurations) == 1


@pytest.mark.parametrize("missing", ["model.pt", "configs.pt", "cg.pdb"])
def test_checkpoint_names_a_missing_input(tmp_path: Path, missing: str) -> None:
    """Each of the three inputs is checked, and the error names the missing file."""
    _write_checkpoint(tmp_path)
    (tmp_path / missing).unlink()
    with pytest.raises(FileNotFoundError, match=missing):
        CGSchNetCheckpoint.load(_checkpoint_config(), tmp_path)


def test_checkpoint_energy_unit_follows_the_config(tmp_path: Path) -> None:
    """``energy_unit`` is the config's ``model_energy_unit``."""
    _write_checkpoint(tmp_path)
    ckpt = CGSchNetCheckpoint.load(_checkpoint_config(model_energy_unit="kJ/mol"), tmp_path)
    assert ckpt.energy_unit == "kJ/mol"


def test_template_defaults_to_the_config_replica(tmp_path: Path) -> None:
    """``template()`` is ``config.replica``; an explicit index overrides it."""
    _write_checkpoint(tmp_path)
    ckpt = CGSchNetCheckpoint.load(_checkpoint_config(replica=1), tmp_path)
    assert ckpt.template().atom_types[0].item() == 11
    assert ckpt.template(0).atom_types[0].item() == 1


def test_template_is_a_deep_copy(tmp_path: Path) -> None:
    """Mutating a template leaves the loaded configurations untouched."""
    _write_checkpoint(tmp_path)
    ckpt = CGSchNetCheckpoint.load(_checkpoint_config(), tmp_path)
    template = ckpt.template()
    template.neighbor_list.pop("bonds")
    assert "bonds" in ckpt.configurations[0].neighbor_list


@pytest.mark.parametrize("replica", [-1, 2])
def test_template_rejects_an_out_of_range_replica(tmp_path: Path, replica: int) -> None:
    """The replica index is bounds-checked, for the argument and for the config default."""
    _write_checkpoint(tmp_path)
    ckpt = CGSchNetCheckpoint.load(_checkpoint_config(), tmp_path)
    with pytest.raises(ValueError, match="out of range"):
        ckpt.template(replica)
    with pytest.raises(ValueError, match="out of range"):
        CGSchNetCheckpoint.load(_checkpoint_config(replica=replica), tmp_path).initial(1)


def test_initial_tiles_independent_copies(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """More replicas than configurations tile from ``config.replica``, each a distinct deep copy."""
    _write_checkpoint(tmp_path)
    ckpt = CGSchNetCheckpoint.load(_checkpoint_config(replica=1), tmp_path)

    with caplog.at_level(logging.WARNING):
        initial = ckpt.initial(5)

    assert [d.atom_types[0].item() for d in initial] == [11, 1, 11, 1, 11]
    assert len({id(d) for d in initial}) == 5
    assert len({id(d.neighbor_list) for d in initial}) == 5
    # Popping a neighbour-list key on one tile (as mlcg's prior specialization does) is
    # invisible to the others and to the loaded configurations.
    initial[0].neighbor_list.pop("bonds")
    assert "bonds" in initial[2].neighbor_list
    assert "bonds" in ckpt.configurations[1].neighbor_list
    assert "exceeds available configurations" in caplog.text


def test_initial_does_not_warn_without_tiling(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Asking for no more than the available configurations is silent."""
    _write_checkpoint(tmp_path)
    ckpt = CGSchNetCheckpoint.load(_checkpoint_config(), tmp_path)
    with caplog.at_level(logging.WARNING):
        assert len(ckpt.initial(2)) == 2
    # Only warnings count: an earlier test may leave this logger at INFO, so `load` logs above.
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_initial_rejects_no_replicas(tmp_path: Path) -> None:
    """``n < 1`` is an error rather than an empty list."""
    _write_checkpoint(tmp_path)
    ckpt = CGSchNetCheckpoint.load(_checkpoint_config(), tmp_path)
    with pytest.raises(ValueError, match="n_replicas"):
        ckpt.initial(0)


def test_terms_priors_only_pops_schnet(tmp_path: Path) -> None:
    """``terms()`` keeps ``SchNet``; ``priors_only`` leaves just the fixed prior."""
    _write_checkpoint(tmp_path)
    ckpt = CGSchNetCheckpoint.load(_checkpoint_config(), tmp_path)
    assert list(ckpt.terms()) == ["SchNet", "bonds"]
    assert list(ckpt.terms(priors_only=True)) == ["bonds"]
    assert "SchNet" in ckpt.terms()  # popping from one result does not touch the model


def test_terms_priors_only_needs_schnet(tmp_path: Path) -> None:
    """A model without a ``SchNet`` term cannot be split into prior and learned part."""
    _write_checkpoint(tmp_path, with_schnet=False)
    ckpt = CGSchNetCheckpoint.load(_checkpoint_config(), tmp_path)
    assert list(ckpt.terms()) == ["bonds"]
    with pytest.raises(ValueError, match="SchNet"):
        ckpt.terms(priors_only=True)


def test_from_config_builds_the_potential_from_the_checkpoint(tmp_path: Path) -> None:
    """``from_config`` agrees with a potential bound by hand to the same terms and template."""
    _write_checkpoint(tmp_path)
    config = _checkpoint_config(model_energy_unit="kJ/mol")
    top = _topology(["ALA", "ALA"], MODEL_ORDER[:3])
    built = CGSchNetPotential.from_config(config, tmp_path, top, device="cpu", dtype=torch.float64)

    models, template = _system(6)
    template.atom_types = _bead_types(0)
    by_hand = CGSchNetPotential(
        models, template, top, device="cpu", dtype=torch.float64, energy_to_kjmol=1.0
    )
    torch.manual_seed(0)
    xyz = torch.rand(3, 6, 3, dtype=torch.float64)
    assert torch.allclose(built(xyz), by_hand(xyz))


def test_engine_and_from_config_do_not_load_checkpoints_themselves() -> None:
    """Reading a checkpoint is the class's job: neither the engine nor ``from_config`` calls ``torch.load``."""
    from md_simulations.cgschnet import engine

    assert "torch.load" not in inspect.getsource(engine)
    assert "torch.load" not in inspect.getsource(CGSchNetPotential.from_config)
