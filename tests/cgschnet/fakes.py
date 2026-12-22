"""Fake mlcg modules for the hermetic CGSchNet potential tests.

Stand-ins for ``mlcg.data.AtomicData``, the SchNet and bond terms, the force heads
and the checkpoint wrapper, plus the bead topology, one-frame template and fake checkpoint builders.
Shared by the ``tests/cgschnet`` fixtures and the tests that need a checkpoint on disk."""

from pathlib import Path

import mdtraj as md
import torch
from torch import Tensor, nn

from md_simulations.cgschnet.potential import CGSchNetPotential
from md_simulations.config.base import CGSchNetConfig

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


class _FakeExcludingSchNet(nn.Module):
    """A radius-graph term that, like mlcg 0.3.0's SchNet, leaves out ``data.excluded_pairs``."""

    name = "SchNet"

    def forward(self, data):
        """Sum ``exp(-r)`` over every same-sample pair not in ``data.excluded_pairs``."""
        n = data.pos.shape[0]
        i, j = torch.triu_indices(n, n, 1)
        keep = data.batch[i] == data.batch[j]
        excluded = data.excluded_pairs["index_mapping"]
        low, high = excluded.min(0).values, excluded.max(0).values
        keep &= ~torch.isin(i * n + j, low * n + high)
        r = (data.pos[i[keep]] - data.pos[j[keep]]).norm(dim=-1)
        energy = data.pos.new_zeros(int(data.n_atoms.numel()))
        data.out[self.name] = {"energy": energy.index_add(0, data.batch[i[keep]], torch.exp(-r))}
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


def _six_bead_potential(*, excluding: bool = False, **kwargs) -> CGSchNetPotential:
    """A 6-bead potential in float64 and kJ/mol, with no permutation.

    :param excluding: Swap SchNet for a radius-graph term that leaves out the bonded pairs, as
        mlcg 0.3.0 does with ``excluded_pairs``."""
    models, template = _system(6)
    if excluding:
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


def _bead_types(i: int) -> Tensor:
    """Embedding indices of configuration ``i``: residue-independent per bead name, offset by ``10 * i``."""
    return torch.tensor([1, 2, 3, 1, 2, 3]) + 10 * i


def _write_checkpoint(
    directory: Path, *, n_configurations: int = 2, with_schnet: bool = True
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
