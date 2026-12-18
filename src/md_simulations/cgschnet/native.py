"""The CGSchNet model as a native batch kernel: specs whose terms are mlcg energy modules.

Each energy term of the model (``SchNet`` and every prior) is one ``TermSpec`` of the ``cgschnet``
kernel, so a batch of systems of different size, or with different prior terms, evaluates in one
:func:`~md_simulations.torch_potentials.native.energy.energy` pass next to OpenMM-derived terms.
The module is the kernel too: ``FORCE_CLASSES`` is empty (no OpenMM force compiles to it) and it
registers itself under ``"cgschnet"`` on import. ``CGSchNetPotential`` stays as it is; this is
checked against it.

The model rides in ``TermSpec.meta`` and the collation key includes its ``id``, so two checkpoints
never share a group. Its parameters are frozen at spec time, the prior neighbour lists travel as
``indices["atoms"]`` (offset by ``collate``, so the kernel only drops the samples that lack the
term) and the bead types as ``particle["atom_types"]``. Only torch is imported here; mlcg arrives
through the checkpoint."""

import copy
import sys
from collections.abc import Mapping
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional

from md_simulations.cgschnet.potential import CGSchNetCheckpoint, prune_empty_terms
from md_simulations.cgschnet.topology import protein_beads, protein_neighbor_lists
from md_simulations.torch_potentials.native.batch import Batch, CollatedTerm
from md_simulations.torch_potentials.native.registry import register_kernel
from md_simulations.torch_potentials.native.spec import (
    SystemSpec,
    TermLabel,
    TermSpec,
    UnsupportedForceError,
    term_key,
)
from md_simulations.units import KCALMOL_TO_KJMOL, NM_TO_ANG
from md_simulations.units import energy_to_kjmol as unit_to_kjmol

KERNEL = "cgschnet"
FORCE_CLASSES: tuple[str, ...] = ()
# The keys of a neighbour-list entry that ``collate`` and the kernel rebuild; the rest (``tag``,
# ``order``, ``rcut``, ...) is passed on to the mlcg module unchanged.
_BATCHED_KEYS = ("index_mapping", "mapping_batch")


def from_force(force: Any, system: Any) -> list[TermSpec]:
    """Refuse an OpenMM force: CGSchNet specs come from :func:`cgschnet_spec`.

    :raises UnsupportedForceError: always."""
    raise UnsupportedForceError("the cgschnet kernel compiles a checkpoint, not an OpenMM force")


def _make_term(
    name: str,
    module: nn.Module,
    template: Any,
    atom_types: Tensor,
    scale: float,
    mapping: Tensor | None,
    label: TermLabel,
) -> TermSpec:
    """One energy term of the model, with its interactions when it is a prior.

    A term without interactions (``SchNet``) builds its own radius graph, which leaves out the
    template's ``excluded_pairs`` (mlcg 0.3.0, ``excluded_order > 1``); those travel as
    ``pairs["excluded"]``, so ``collate`` offsets each sample's own pairs.

    :param mapping: ``(order, M)`` local bead indices of a prior's interactions, ``None`` for
        ``SchNet``.
    :param label: Names the term in ``energy_terms``."""
    extras, pairs, excluded_order = {}, {}, None
    if mapping is not None:
        entry = template.neighbor_list[name]
        extras = {k: v for k, v in entry.items() if k not in _BATCHED_KEYS}
    elif (excluded := getattr(template, "excluded_pairs", None)) is not None:
        excluded_order = int(torch.as_tensor(excluded["excluded_order"]).reshape(-1)[0])
        pairs = {"excluded": torch.as_tensor(excluded["index_mapping"]).to(torch.long).cpu()}
    key_meta = {
        "model": id(module),
        "name": name,
        "scale": scale,
        "extras": extras,
        "excluded_order": excluded_order,
    }
    return TermSpec(
        kernel=KERNEL,
        key=term_key(KERNEL, key_meta),
        indices={} if mapping is None else {"atoms": mapping.to(torch.long).cpu()},
        particle={"atom_types": atom_types.to(torch.long).cpu()},
        pairs=pairs,
        label=label,
        meta={
            "model": module,
            "name": name,
            "scale": scale,
            "extras": extras,
            "excluded_order": excluded_order,
            "template": template,
        },
    )


def cgschnet_spec_from_template(
    models: Mapping[str, nn.Module],
    template: Any,
    source: Tensor | np.ndarray | None = None,
    *,
    n_input: int | None = None,
    energy_to_kjmol: float = KCALMOL_TO_KJMOL,
) -> SystemSpec:
    """Compile the bare energy terms of a model, bound to one molecule's template, into a spec.

    Prior terms without interactions in this molecule are left out (mlcg's ``scatter`` would
    return no energy for them), and the model's parameters are frozen.

    Each term is labelled ``TermLabel(k, "cgschnet", name, 0)``, ``k`` its position in ``models``
    before pruning, so a prior keeps its label in a molecule where another is pruned.

    :param models: Term name to bare energy module (``CGSchNetCheckpoint.terms()``).
    :param template: Anything with ``atom_types``, ``n_atoms`` and ``neighbor_list`` (an mlcg
        ``AtomicData``): the molecule's beads and prior interactions, copied per evaluation.
    :param source: ``(n_beads,)`` input atom of each bead, ``None`` when the input positions are
        the beads.
    :param n_input: Atoms of the input positions; defaults to the bead count, or with a ``source``
        to one more than its largest entry.
    :param energy_to_kjmol: The model's energy unit expressed in kJ/mol.

    :raises ValueError: If no prior term has an interaction, or ``source`` and ``n_input`` disagree
        with the beads."""
    n_beads = int(template.atom_types.shape[0])
    kept, neighbor_list, _ = prune_empty_terms(dict(models), template.neighbor_list)
    for module in kept.values():
        module.eval()
        for parameter in module.parameters():
            parameter.requires_grad_(False)

    if source is None:
        source_tensor = None
        n_input = n_beads if n_input is None else n_input
        if n_input != n_beads:
            raise ValueError(f"{n_beads} beads need a source to read {n_input} input atoms")
    else:
        source_tensor = torch.as_tensor(np.asarray(source), dtype=torch.long).reshape(-1)
        if source_tensor.numel() != n_beads:
            raise ValueError(f"source has {source_tensor.numel()} entries for {n_beads} beads")
        n_input = int(source_tensor.max()) + 1 if n_input is None else n_input
        if source_tensor.numel() and int(source_tensor.max()) >= n_input:
            raise ValueError(f"source reaches atom {int(source_tensor.max())} of {n_input}")

    scaffold = copy.copy(template)
    scaffold.neighbor_list = neighbor_list
    position = {
        name: k for k, name in enumerate(models)
    }  # before pruning: a gap marks a pruned term
    terms = [
        _make_term(
            name,
            module,
            scaffold,
            template.atom_types,
            energy_to_kjmol,
            neighbor_list[name]["index_mapping"] if name in neighbor_list else None,
            TermLabel(position[name], "cgschnet", name, 0),
        )
        for name, module in kept.items()
    ]
    return SystemSpec(n_particles=n_beads, n_input=n_input, terms=terms, source=source_tensor)


def cgschnet_spec(ckpt: CGSchNetCheckpoint, aa_topology: "mdtraj.Topology") -> SystemSpec:  # noqa: F821
    """Compile a checkpoint for an all-atom protein topology: positions in are all atoms, in nm.

    The N CA CB C O beads and their types come from :func:`protein_beads`, the prior interactions
    from :func:`protein_neighbor_lists`, and ``source`` maps each bead to its all-atom index.

    :raises ValueError: On a residue that is not a standard amino acid, or if no prior term has an
        interaction."""
    indices, types, _ = protein_beads(aa_topology)
    scaffold = ckpt.template()
    scaffold.atom_types = types
    scaffold.n_atoms = torch.tensor([len(indices)], dtype=torch.long)
    scaffold.neighbor_list = protein_neighbor_lists(aa_topology, indices)
    return cgschnet_spec_from_template(
        ckpt.terms(),
        scaffold,
        indices,
        n_input=aa_topology.n_atoms,
        energy_to_kjmol=unit_to_kjmol(ckpt.energy_unit),
    )


def energy(pos: Tensor, term: CollatedTerm, batch: Batch) -> Tensor:
    """Energy of one model term for each sample of the batch, ``(B,)`` in kJ/mol.

    Only the samples that have the term enter the mlcg call, renumbered ``0..S-1``, so the term's
    own per-frame output (which mlcg sizes by its largest index) has exactly ``S`` entries.

    :param pos: Flat ``(ΣN, 3)`` bead positions in nm."""
    module, name = term.meta["model"], term.meta["name"]
    module.to(device=pos.device, dtype=pos.dtype)  # a no-op once it matches

    n_samples = batch.size
    rank = torch.full((n_samples,), -1, dtype=torch.long, device=pos.device)
    rank[term.samples] = torch.arange(term.samples.numel(), device=pos.device)
    bead_rank = rank[term.particle_batch]
    keep = bead_rank >= 0
    local = torch.cumsum(keep.to(torch.long), 0) - 1  # flat bead -> bead among the kept ones

    counts = batch.n_atoms[term.samples]
    data = copy.copy(term.meta["template"])
    data.pos = pos[keep] * NM_TO_ANG  # nm -> A; autograd carries the force conversion
    data.atom_types = term.particle["atom_types"][keep].to(torch.long)
    data.n_atoms = counts
    data.batch = bead_rank[keep]
    data.ptr = functional.pad(torch.cumsum(counts, 0), (1, 0))
    data.neighbor_list = {}
    if "atoms" in term.indices:
        data.neighbor_list[name] = {
            **term.meta["extras"],
            "index_mapping": local[term.indices["atoms"]],
            "mapping_batch": rank[term.term_batch],
        }
    if "excluded" in term.pairs:
        # The template's pairs are the first system's; each sample's own, renumbered, replace them.
        data.excluded_pairs = {
            "excluded_order": term.meta["excluded_order"],
            "index_mapping": local[term.pairs["excluded"]],
        }
    if getattr(data, "masses", None) is not None:
        del data.masses  # integrator-only, and its length would disagree with the batch
    data.out = {}

    per_sample = module(data).out[name]["energy"].reshape(-1)
    if per_sample.numel() != term.samples.numel():
        raise RuntimeError(
            f"term {name!r} returned {per_sample.numel()} energies for "
            f"{term.samples.numel()} samples; a sample without interactions must be left out of "
            "the spec (see prune_empty_terms)"
        )
    # Samples without the term stay zero (Finding 8: mlcg's scatter has no ``dim_size``).
    out = pos.new_zeros(n_samples)
    return out.index_add(0, term.samples, per_sample.to(pos.dtype) * term.meta["scale"])


register_kernel(KERNEL, sys.modules[__name__])
