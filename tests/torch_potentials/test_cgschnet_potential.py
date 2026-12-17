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

import mdtraj as md
import pytest
import torch
from torch import Tensor, nn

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

MODEL_ORDER = ("N", "CA", "CB", "C", "O")
CALLER_ORDER = ("N", "CA", "C", "O", "CB")


def _scatter_sum(src: Tensor, index: Tensor) -> Tensor:
    """Sum ``src`` into bins given by ``index``, sizing the output from the index.

    Faithfully reproduces mlcg's ``scatter(..., reduce="sum")`` call *without*
    ``dim_size``: an empty index yields a length-0 result, which is exactly the
    failure mode :func:`prune_empty_terms` exists to prevent.

    :return: The accumulated tensor, of length ``index.max() + 1`` (0 if empty)."""
    size = int(index.max()) + 1 if index.numel() else 0
    return torch.zeros(size, dtype=src.dtype, device=src.device).index_add(0, index, src)


class _FakeAtomicData:
    """Stand-in for ``mlcg.data.AtomicData`` exposing only plain attributes."""

    def __init__(
        self,
        pos: Tensor,
        atom_types: Tensor,
        n_atoms: Tensor,
        neighbor_list: dict,
        masses: Tensor | None = None,
    ) -> None:
        """Store the fields a potential is allowed to touch.

        :param pos: ``(N, 3)`` positions.
        :param atom_types: ``(N,)`` embedding indices.
        :param n_atoms: ``(1,)`` bead count."""
        self.pos = pos
        self.atom_types = atom_types
        self.n_atoms = n_atoms
        self.neighbor_list = neighbor_list
        self.masses = torch.ones(pos.shape[0]) if masses is None else masses
        self.out: dict = {}


class _FakeSchNet(nn.Module):
    """A smooth, batch-scattered energy term standing in for mlcg's SchNet."""

    name = "SchNet"

    def __init__(self) -> None:
        """Create the term with one parameter, so dtype casting is observable."""
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.5))

    def forward(self, data: _FakeAtomicData) -> _FakeAtomicData:
        """Accumulate a per-atom energy into per-frame totals via ``data.batch``."""
        per_atom = self.scale * (data.pos**2).sum(-1)
        data.out[self.name] = {"energy": _scatter_sum(per_atom, data.batch)}
        return data


class _FakeBondPrior(nn.Module):
    """A harmonic pair term reading its interactions from ``data.neighbor_list``."""

    def __init__(self, name: str, k: float = 2.0, r0: float = 1.0) -> None:
        """Bind the term to a neighbour-list key."""
        super().__init__()
        self.name = name
        self.register_buffer("k", torch.tensor(k))
        self.register_buffer("r0", torch.tensor(r0))

    def forward(self, data: _FakeAtomicData) -> _FakeAtomicData:
        """Sum ``k (r - r0)^2`` over this term's pairs, per frame."""
        term = data.neighbor_list[self.name]
        i, j = term["index_mapping"]
        distance = (data.pos[i] - data.pos[j]).pow(2).sum(-1).sqrt()
        energy = self.k * (distance - self.r0) ** 2
        data.out[self.name] = {"energy": _scatter_sum(energy, term["mapping_batch"])}
        return data


class _FakeGradientsOut(nn.Module):
    """Stand-in for ``mlcg.nn.gradients.GradientsOut``: a force head that detaches.

    Reproduces the two behaviours that make the real checkpoint uncallable -- an
    internal ``torch.autograd.grad`` (which raises under ``no_grad``) and
    ``data.pos = data.pos.detach()`` (which severs every later term)."""

    def __init__(self, model: nn.Module) -> None:
        """Wrap an energy module."""
        super().__init__()
        self.model = model
        self.name = model.name

    def forward(self, data: _FakeAtomicData) -> _FakeAtomicData:
        """Run the inner model, take its position gradient, then detach ``pos``."""
        data.pos.requires_grad_(True)
        data = self.model(data)
        energy = data.out[self.name]["energy"]
        data.out[self.name]["forces"] = -torch.autograd.grad(
            energy.sum(), data.pos, create_graph=self.training
        )[0]
        data.pos = data.pos.detach()
        return data


class _FakeSumOut(nn.Module):
    """Stand-in for ``mlcg.nn.gradients.SumOut``: a ``ModuleDict`` of wrapped terms."""

    def __init__(self, models: dict[str, nn.Module]) -> None:
        """Wrap each term in a force head, as the distributed checkpoint does."""
        super().__init__()
        self.targets = ["energy", "forces"]
        self.models = nn.ModuleDict({k: _FakeGradientsOut(v) for k, v in models.items()})

    def forward(self, data: _FakeAtomicData) -> _FakeAtomicData:
        """Run every wrapped term in sequence."""
        for module in self.models.values():
            data = module(data)
        return data


def _topology(residues: list[str], order: tuple[str, ...]) -> "md.Topology":
    """Build a CG bead topology with a fixed within-residue bead order.

    :param residues: Residue names, one per residue."""
    topology = md.Topology()
    chain = topology.add_chain()
    for index, name in enumerate(residues):
        residue = topology.add_residue(name, chain, resSeq=index + 1)
        for bead in order:
            if bead == "CB" and name == "GLY":
                continue
            topology.add_atom(bead, md.element.carbon, residue)
    return topology


def _system(n_atoms: int, empty_term: bool = False) -> tuple[dict, _FakeAtomicData]:
    """Build fake energy terms and a matching one-frame template.

    :return: ``(models, template)`` ready for :class:`CGSchNetPotential`."""
    pairs = torch.tensor([[i for i in range(n_atoms - 1)], [i + 1 for i in range(n_atoms - 1)]])
    neighbor_list = {
        "bonds": {
            "tag": "bonds",
            "order": 2,
            "index_mapping": pairs,
            "rcut": None,
            "mapping_batch": torch.zeros(pairs.shape[1], dtype=torch.long),
        }
    }
    models: dict[str, nn.Module] = {"SchNet": _FakeSchNet(), "bonds": _FakeBondPrior("bonds")}

    if empty_term:
        neighbor_list["ghost"] = {
            "tag": "ghost",
            "order": 2,
            "index_mapping": torch.zeros((2, 0), dtype=torch.long),
            "rcut": None,
            "mapping_batch": torch.zeros(0, dtype=torch.long),
        }
        models["ghost"] = _FakeBondPrior("ghost")

    template = _FakeAtomicData(
        pos=torch.zeros(n_atoms, 3),
        atom_types=torch.arange(1, n_atoms + 1),
        n_atoms=torch.tensor([n_atoms]),
        neighbor_list=neighbor_list,
    )
    return models, template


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


def test_module_does_not_import_mlcg() -> None:
    """Importing the module must not pull in mlcg or torch-geometric; run in a subprocess, since this session may already have imported mlcg."""
    code = (
        "import sys, importlib;"
        "importlib.import_module('md_simulations.cgschnet.potential');"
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
