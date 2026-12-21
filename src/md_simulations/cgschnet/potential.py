"""Batched, differentiable CG potential from a CGSchNet/mlcg checkpoint.

The model is already a torch module, so it gets a native :class:`PotentialLike` instead of an
ASE calculator. A thin wrapper is impossible for three reasons:

1. The pickled object is an ``mlcg.nn.gradients.SumOut`` over ~52 terms, each in a
   ``GradientsOut`` force head whose ``forward`` calls ``torch.autograd.grad`` and then
   ``data.pos = data.pos.detach()``. Calling it directly (a) raises ``element 0 of tensors does
   not require grad`` under ``torch.no_grad()``, (b) leaves every term after the first
   disconnected from the caller's positions, and (c) runs ~52 backward passes for an
   energy-only call. :func:`unwrap_energy_models` strips those shells.
2. Prior terms for residue types absent from the molecule have an empty ``index_mapping``, and
   mlcg's ``QuarticBonds`` still ``scatter``s without ``dim_size``, so an empty term returns a
   length-0 energy that collapses the running sum. :func:`prune_empty_terms` drops them (18 of
   51 for trp-cage); mlcg's ``specialize_priors`` is unusable for :meth:`CGSchNetPotential.__call__`
   because it bakes the frame count into the model. :meth:`CGSchNetPotential.forces` does use it,
   through :class:`FastForces`, one build per frame count.
3. The prior ``index_mapping`` arrays index bead *positions*, so a caller whose CG topology
   orders beads differently gets silently wrong energies. :func:`bead_permutation` derives the
   reordering and :class:`CGSchNetPotential` applies it as an autograd op.

The model is native Angstrom + kcal/mol and non-periodic, so a unit cell is rejected. Only
``torch`` is imported here; mlcg arrives via ``torch.load`` in :meth:`CGSchNetCheckpoint.load`
and inside :class:`FastForces`."""

import copy
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor, nn

from md_simulations.cgschnet.fast_forces import FastForces, unsupported_reason
from md_simulations.units import KCALMOL_TO_KJMOL, NM_TO_ANG, energy_to_kjmol

if TYPE_CHECKING:
    from md_simulations.config import CGSchNetConfig

logger = logging.getLogger(__name__)
_DEFAULT_LOGGER = logger

# Key mlcg's models write their energy under in ``data.out[name]``.
_ENERGY_KEY = "energy"
# The one term that is not a prior: it has no neighbour-list entry of its own and
# rebuilds its 15 A radius graph from ``data.pos`` on every forward.
_SCHNET_KEY = "SchNet"
# Backbone beads whose embedding index must be residue-independent; used as a cheap,
# permutation-independent check that input_pdb and configurations_file agree.
_BACKBONE_BEADS = ("N", "C", "O")
# Capping groups are outside that vocabulary: a model fit on a capped peptide may type the
# ACE carbonyl C and the NME amide N apart from the residues' own.
_CAP_RESIDUES = ("ACE", "NME")

_DTYPES: dict[str, torch.dtype] = {"float32": torch.float32, "float64": torch.float64}
# Automatic mode builds this many fast-force graphs (one per frame count); each costs seconds and GPU memory.
_MAX_FAST_BUILDS = 4


def bead_permutation(
    bead_topology: "mdtraj.Topology",  # noqa: F821
    topology: "mdtraj.Topology",  # noqa: F821
) -> list[int]:
    """Index array reordering the caller's beads into the model's bead order.

    Beads are matched on ``(residue.index, atom.name)``, so ``result[j]`` is the index in
    *topology* of the bead in model slot ``j``. There is no identity fallback: the priors index
    bead positions, so an unresolvable topology must fail loudly.

    :param bead_topology: The model's own CG topology (``config.input_pdb``).
    :return: A permutation of ``range(n_atoms)``; ``list(range(n))`` if the orders agree.
    :raises ValueError: On an atom-count, duplicate-key, unmatched-bead or residue-name
        mismatch, naming the offending bead."""
    if bead_topology.n_atoms != topology.n_atoms:
        raise ValueError(
            f"bead count mismatch: the model's topology has {bead_topology.n_atoms} beads, "
            f"the supplied topology has {topology.n_atoms}."
        )

    caller: dict[tuple[int, str], int] = {}
    for i, atom in enumerate(topology.atoms):
        key = (atom.residue.index, atom.name)
        if key in caller:
            raise ValueError(
                f"duplicate bead {atom.name!r} in residue {atom.residue.index} of the supplied "
                "topology; bead matching needs (residue index, atom name) to be unique."
            )
        caller[key] = i

    permutation: list[int] = []
    for atom in bead_topology.atoms:
        key = (atom.residue.index, atom.name)
        if (index := caller.get(key)) is None:
            raise ValueError(
                f"the supplied topology has no bead {atom.name!r} in residue {atom.residue.index} "
                f"({atom.residue.name}), which the model's topology expects."
            )
        matched = topology.atom(index).residue.name
        if matched != atom.residue.name:
            raise ValueError(
                f"residue {atom.residue.index} is {atom.residue.name!r} in the model's topology "
                f"but {matched!r} in the supplied one; these are different systems."
            )
        permutation.append(index)

    return permutation


def unwrap_energy_models(model: nn.Module) -> dict[str, nn.Module]:
    """Strip mlcg's ``GradientsOut`` force heads, keeping the bare energy modules.

    Already-bare children pass through; a priors-only checkpoint (no SchNet term) is accepted.

    :return: Term name -> bare energy module, in the checkpoint's order.
    :raises ValueError: If ``model`` has no ``models`` mapping, or it is empty."""
    if (children := getattr(model, "models", None)) is None:
        raise ValueError(
            f"expected a checkpoint with a 'models' mapping (mlcg SumOut), got "
            f"{type(model).__name__}."
        )

    unwrapped = {name: getattr(child, "model", child) for name, child in children.items()}
    if not unwrapped:
        raise ValueError("the checkpoint's 'models' mapping is empty.")
    return unwrapped


def prune_empty_terms(
    models: dict[str, nn.Module], neighbor_list: dict[str, dict[str, Any]]
) -> tuple[dict[str, nn.Module], dict[str, dict[str, Any]], list[str]]:
    """Drop prior terms with no interactions in this molecule, and terms without a neighbour list.

    :return: ``(kept_models, kept_neighbor_list, pruned_names)``, the last sorted.
    :raises ValueError: If no prior term survives."""
    kept_nl = {
        name: term for name, term in neighbor_list.items() if term["index_mapping"].shape[1] > 0
    }
    kept_models = {
        name: module for name, module in models.items() if name == _SCHNET_KEY or name in kept_nl
    }
    pruned = sorted(set(models) - set(kept_models))

    if not set(kept_models) - {_SCHNET_KEY}:
        raise ValueError(
            "no prior term survived pruning; the configuration's neighbor_list is empty for "
            f"every term in the checkpoint ({sorted(models)[:5]}...)."
        )
    return kept_models, kept_nl, pruned


class CGSchNetCheckpoint:
    """A CGSchNet checkpoint as a config names it: model, starting configurations, bead topology.

    The one place a ``model_file`` / ``configurations_file`` / ``input_pdb`` triple is read; the
    engine, :meth:`CGSchNetPotential.from_config`, the prior-force dataset step and the embedding
    extraction all start from it. Only ``torch`` is imported here; mlcg arrives via
    ``torch.load``."""

    def __init__(
        self,
        config: "CGSchNetConfig",
        model: nn.Module,
        configurations: Any,
        bead_topology: "mdtraj.Topology",  # noqa: F821
        *,
        logger: logging.Logger | None = None,
    ) -> None:
        """Bind already-loaded parts; :meth:`load` is the usual way in.

        :param configurations: One mlcg ``AtomicData`` or a sequence of them."""
        self.config = config
        self.model = model
        self.configurations: list[Any] = (
            list(configurations) if isinstance(configurations, (list, tuple)) else [configurations]
        )
        self.bead_topology = bead_topology
        self._logger = logger or _DEFAULT_LOGGER

    @classmethod
    def load(
        cls,
        config: "CGSchNetConfig",
        data_root: Path,
        *,
        model_device: str | torch.device = "cpu",
        logger: logging.Logger | None = None,
    ) -> "CGSchNetCheckpoint":
        """Read the model, the configurations and the bead topology a config names.

        :param model_device: Where the model is loaded. Configurations always load on the CPU.
            A ~390 MB pickle loaded straight onto a GPU that holds a training run can OOM, so a
            caller that wants CPU says so by default and only the engine asks for the device.
        :raises FileNotFoundError: If any of the three inputs is missing."""
        import mdtraj as md

        log = logger or _DEFAULT_LOGGER
        model_path = config.resolve(data_root, config.model_file)
        configs_path = config.resolve(data_root, config.configurations_file)
        bead_pdb = config.resolve(data_root, config.input_pdb)
        for path, role in (
            (model_path, "model_file (the re-exported model + prior checkpoint)"),
            (configs_path, "configurations_file (atom types and prior neighbour lists)"),
            (bead_pdb, "input_pdb (the model's coarse-grained bead order)"),
        ):
            if not path.exists():
                raise FileNotFoundError(f"{role} not found: {path}")

        log.info(f"Loading CG model:       {model_path}")
        model = torch.load(str(model_path), map_location=model_device, weights_only=False)
        log.info(f"Loading configurations: {configs_path}")
        configurations = torch.load(str(configs_path), map_location="cpu", weights_only=False)
        return cls(config, model, configurations, md.load_topology(str(bead_pdb)), logger=log)

    @property
    def energy_unit(self) -> str:
        """The model's energy unit, ``"kcal/mol"`` or ``"kJ/mol"``."""
        return self.config.model_energy_unit

    def template(self, replica: int | None = None) -> Any:
        """A deep copy of one starting configuration, ``config.replica`` by default.

        :raises ValueError: If ``replica`` is outside the available configurations."""
        replica = self._checked(self.config.replica if replica is None else replica)
        return copy.deepcopy(self.configurations[replica])

    def _checked(self, replica: int) -> int:
        """``replica`` if it indexes a configuration, else a ``ValueError``."""
        if not 0 <= replica < len(self.configurations):
            raise ValueError(
                f"replica {replica} out of range for {len(self.configurations)} configurations."
            )
        return replica

    def initial(self, n: int) -> list[Any]:
        """``n`` independent starting configurations, tiled from ``config.replica``.

        Each is a deep copy even when tiling repeats a configuration: mlcg's prior specialization
        deepcopies the whole list (preserving aliasing) and pops neighbour-list keys per element,
        so a shared reference would be popped twice and raise ``KeyError``. The loaded
        configurations are also never mutated in place.

        :raises ValueError: If ``n < 1`` or ``config.replica`` is out of range."""
        if n < 1:
            raise ValueError(f"n_replicas must be >= 1 (got {n}).")
        available = len(self.configurations)
        start = self._checked(self.config.replica)
        if n > available:
            self._logger.warning(
                f"n_replicas ({n}) exceeds available configurations ({available}); some starting "
                "structures are reused (decorrelated only by independent random velocities)."
            )
        return [self.template((start + i) % available) for i in range(n)]

    def terms(self, *, priors_only: bool = False) -> dict[str, nn.Module]:
        """The bare energy terms (see :func:`unwrap_energy_models`).

        :param priors_only: Drop the trainable ``SchNet`` term, leaving the fixed prior.
        :raises ValueError: If ``priors_only`` is set and the model has no ``SchNet`` term."""
        terms = unwrap_energy_models(self.model)
        if priors_only:
            if terms.pop(_SCHNET_KEY, None) is None:
                raise ValueError(
                    f"model has no {_SCHNET_KEY!r} term; cannot separate prior from learned part."
                )
        return terms


class CGSchNetPotential:
    """Batched, differentiable CG energy of a CGSchNet/mlcg model (nm in, kJ/mol out).

    Deliberately **not** an ``nn.Module``: the ~390 MB of parameters must not land in a caller's
    ``state_dict()``, checkpoints or optimizer param groups. Construction is an expensive
    unpickle; build it once and reuse it."""

    def __init__(
        self,
        energy_models: dict[str, nn.Module],
        template: Any,
        topology: "mdtraj.Topology",  # noqa: F821
        permutation: list[int] | None = None,
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
        max_batch_frames: int = 64,
        energy_to_kjmol: float = KCALMOL_TO_KJMOL,
        fast_forces: bool | None = None,
    ) -> None:
        """Bind pruned energy terms and a static system to a topology.

        :param template: One mlcg ``AtomicData`` supplying ``atom_types``, ``neighbor_list`` and
            ``n_atoms``; its ``pos`` and ``masses`` are unused.
        :param permutation: Caller -> model bead order, or ``None`` for identity.
        :param max_batch_frames: Frames per mlcg forward; the frame axis is chunked.
        :param energy_to_kjmol: The model's energy unit expressed in kJ/mol.
        :param fast_forces: How :meth:`forces` is evaluated. ``None`` takes mlcg's fused kernels and a
            CUDA graph where they apply (CUDA, float32) and falls back to autograd, with one warning,
            if building them fails; ``True`` requires them and raises instead; ``False`` always uses autograd.
        :raises ValueError: On a bad ``max_batch_frames``, or ``fast_forces=True`` where the fast path
            cannot run."""
        if max_batch_frames < 1:
            raise ValueError(f"max_batch_frames must be >= 1 (got {max_batch_frames}).")
        if fast_forces and (reason := unsupported_reason(torch.device(device), dtype)) is not None:
            raise ValueError(f"fast_forces=True is not possible: {reason}.")

        self._topology = topology
        self._n_atoms = topology.n_atoms
        self._max_batch_frames = max_batch_frames
        self._energy_to_kjmol = energy_to_kjmol
        self._device = torch.device(device)
        self._dtype = dtype

        # Match mlcg's own Simulation._attach_model: inference mode, params frozen so
        # a caller's backward pass cannot accumulate grads into 390 MB of weights.
        self._models = {}
        for name, module in energy_models.items():
            module = module.to(device=self._device, dtype=dtype).eval()
            for parameter in module.parameters():
                parameter.requires_grad_(False)
            self._models[name] = module

        self._template = self._prepare_template(template)
        # Normalized so an identity reordering is indistinguishable from none at all --
        # both mean "the caller's bead order is already the model's".
        if permutation is not None and list(permutation) == list(range(self._n_atoms)):
            permutation = None
        self._permutation = None if permutation is None else list(permutation)
        self._perm_index = (
            None
            if self._permutation is None
            else torch.as_tensor(self._permutation, dtype=torch.long, device=self._device)
        )
        self._batch_cache: dict[int, Any] = {}
        self._fast_forces = fast_forces
        self._fast: dict[int, FastForces] = {}
        self._fast_off = False
        self._fast_overflow_logged = False

    @classmethod
    def from_config(
        cls,
        config: "CGSchNetConfig",
        data_root: Path,
        topology: "mdtraj.Topology",  # noqa: F821
        *,
        device: str | torch.device | None = None,
        dtype: str | torch.dtype | None = None,
        max_batch_frames: int = 64,
        fast_forces: bool | None = None,
    ) -> "CGSchNetPotential":
        """Build the potential from a cgschnet simulation config.

        Reads ``model_file``, ``configurations_file`` (the source of ``atom_types`` and the prior
        neighbour lists) and ``input_pdb`` (the model's bead order).

        :param dtype: Dtype override, a torch dtype or ``"float32"``/``"float64"``; defaults to
            ``config.dtype``.
        :param fast_forces: See :class:`CGSchNetPotential`.
        :raises FileNotFoundError: If any of the three inputs is missing.
        :raises ValueError: On a bead-count, permutation or embedding inconsistency."""
        ckpt = CGSchNetCheckpoint.load(config, data_root, logger=logger)
        template = ckpt.template()

        n_beads = int(template.n_atoms.reshape(-1)[0])
        if n_beads != topology.n_atoms:
            raise ValueError(
                f"the configuration has {n_beads} beads but the supplied topology has "
                f"{topology.n_atoms}; these are different systems."
            )

        bead_topology = ckpt.bead_topology
        permutation = bead_permutation(bead_topology, topology)
        _check_backbone_embeddings(bead_topology, template.atom_types)
        if permutation != list(range(n_beads)):
            logger.info(
                f"Reordering beads to the model's order (from {config.input_pdb}): "
                f"first indices {permutation[:5]}"
            )

        models, neighbor_list, pruned = prune_empty_terms(ckpt.terms(), template.neighbor_list)
        template.neighbor_list = neighbor_list
        if pruned:
            logger.info(f"Pruned {len(pruned)} zero-interaction prior terms: {', '.join(pruned)}")

        if dtype is None:
            dtype = config.dtype
        if isinstance(dtype, str):
            if dtype not in _DTYPES:
                raise ValueError(f"unsupported dtype {dtype!r}; expected one of {sorted(_DTYPES)}.")
            dtype = _DTYPES[dtype]

        return cls(
            models,
            template,
            topology,
            permutation,
            device=config.device if device is None else device,
            dtype=dtype,
            max_batch_frames=max_batch_frames,
            energy_to_kjmol=energy_to_kjmol(ckpt.energy_unit),
            fast_forces=fast_forces,
        )

    @property
    def n_atoms(self) -> int:
        """Number of coarse-grained beads in the bound system."""
        return self._n_atoms

    @property
    def topology(self) -> "mdtraj.Topology":  # noqa: F821
        """The bound mdtraj ``Topology`` (the caller's bead order)."""
        return self._topology

    @property
    def terms(self) -> tuple[str, ...]:
        """Names of the energy terms that survived pruning."""
        return tuple(self._models)

    @property
    def permutation(self) -> list[int] | None:
        """Caller -> model bead order, or ``None`` if the orders already agree."""
        return self._permutation

    def to(
        self, device: str | torch.device | None = None, dtype: torch.dtype | None = None
    ) -> "CGSchNetPotential":
        """Move the model and static system to another device and/or dtype, in place; returns ``self``.

        Drops the fast-force graphs, and with them an automatic fall-back.

        :raises ValueError: If ``fast_forces=True`` and the fast path cannot run on the target; nothing is moved."""
        new_device = self._device if device is None else torch.device(device)
        new_dtype = self._dtype if dtype is None else dtype
        if self._fast_forces and (reason := unsupported_reason(new_device, new_dtype)) is not None:
            raise ValueError(f"fast_forces=True is not possible: {reason}.")
        self._device, self._dtype = new_device, new_dtype

        for name, module in self._models.items():
            self._models[name] = module.to(device=self._device, dtype=self._dtype)
        self._template = self._prepare_template(self._template)
        if self._perm_index is not None:
            self._perm_index = self._perm_index.to(self._device)
        self._batch_cache.clear()  # cached batches pin the old device/dtype
        self._fast.clear()
        self._fast_off = self._fast_overflow_logged = False
        return self

    def __call__(
        self,
        positions: Tensor,
        unitcell_lengths: Tensor | None = None,
        unitcell_angles: Tensor | None = None,
    ) -> Tensor:
        """Return the differentiable potential energy at ``positions``.

        :param positions: ``(N, 3)`` or ``(F, N, 3)`` bead positions in nanometre, in the bound
            topology's bead order. Set ``requires_grad=True`` to recover forces as
            ``-positions.grad``.
        :param unitcell_lengths: Must be ``None`` -- the model is non-periodic.
        :param unitcell_angles: Must be ``None`` -- the model is non-periodic.
        :return: Scalar energy in kJ/mol for ``(N, 3)`` input, else ``(F,)``; differentiable twice.
        :raises NotImplementedError: If a unit cell is supplied.
        :raises ValueError: On a malformed ``positions`` shape."""
        if unitcell_lengths is not None or unitcell_angles is not None:
            raise NotImplementedError(
                "the CGSchNet model is non-periodic (every prior neighbour list has "
                "rcut=None), so a unit cell cannot be honoured; pass unitcell_lengths=None."
            )
        self._check_shape(positions)

        in_device, in_dtype = positions.device, positions.dtype
        single_frame = positions.dim() == 2
        x = positions.unsqueeze(0) if single_frame else positions

        x = x.to(device=self._device, dtype=self._dtype)
        if self._perm_index is not None:
            x = x.index_select(-2, self._perm_index)
        x = x * NM_TO_ANG  # nm -> A; autograd turns this into the force conversion

        chunks = [
            self._energy(x[start : start + self._max_batch_frames])
            for start in range(0, x.shape[0], self._max_batch_frames)
        ]
        energy = (chunks[0] if len(chunks) == 1 else torch.cat(chunks)) * self._energy_to_kjmol

        energy = energy.to(device=in_device, dtype=in_dtype)
        return energy.squeeze(0) if single_frame else energy

    def forces(self, positions: Tensor) -> Tensor:
        """Return ``-dU/dx`` at ``positions``, detached.

        Takes the fast path (see ``fast_forces``) where it applies, one :class:`FastForces` per frame
        count of the ``max_batch_frames`` chunks; otherwise a plain autograd pass through
        :meth:`__call__`. Use :meth:`__call__` where the forces must be differentiated again.

        :param positions: ``(N, 3)`` or ``(F, N, 3)`` bead positions in nanometre.
        :return: Forces in kJ/mol/nm, shaped like ``positions``.
        :raises ValueError: On a malformed ``positions`` shape. With ``fast_forces=True`` a failed
            build or a disagreement with autograd propagates instead of falling back."""
        if self._fast_forces is not False and not self._fast_off:
            if (forces := self._forces_fast(positions)) is not None:
                return forces
        positions = positions.detach().requires_grad_(True)
        return -torch.autograd.grad(self(positions).sum(), positions)[0]

    def _forces_fast(self, positions: Tensor) -> Tensor | None:
        """Return :meth:`forces` through :class:`FastForces`, or ``None`` where automatic mode declines.

        Declines off CUDA or float32, after a failed build (once, with a warning, until :meth:`to`) and
        for a call that needs a fifth frame count; ``fast_forces=True`` raises where it would decline."""
        strict = self._fast_forces is True
        if not strict and unsupported_reason(self._device, self._dtype) is not None:
            return None
        self._check_shape(positions)

        in_device, in_dtype = positions.device, positions.dtype
        single_frame = positions.dim() == 2
        x = positions.detach().unsqueeze(0) if single_frame else positions.detach()
        x = x.to(device=self._device, dtype=self._dtype)
        if self._perm_index is not None:
            x = x.index_select(-2, self._perm_index)
        chunks = (x * NM_TO_ANG).split(self._max_batch_frames)

        new_counts = {chunk.shape[0] for chunk in chunks} - self._fast.keys()
        if not strict and len(self._fast) + len(new_counts) > _MAX_FAST_BUILDS:
            if not self._fast_overflow_logged:
                logger.warning(
                    f"The fast forces are built for at most {_MAX_FAST_BUILDS} frame counts and "
                    f"{sorted(self._fast)} exist; other counts use autograd. Set max_batch_frames to "
                    "the replica count to keep to one."
                )
                self._fast_overflow_logged = True
            return None
        try:
            fast = [self._fast_for(chunk) for chunk in chunks]
        except Exception as exc:
            if strict:
                raise
            self._fast.clear()
            self._fast_off = True
            logger.warning(
                f"The fast forces failed to build ({type(exc).__name__}: {exc}); using autograd "
                "for forces until the potential is moved with to()."
            )
            return None

        # The replayed graph has no autograd to derive the conversion from.
        forces = torch.cat([f(chunk) for f, chunk in zip(fast, chunks, strict=True)])
        forces = forces * (NM_TO_ANG * self._energy_to_kjmol)
        if self._perm_index is not None:
            forces = forces.index_select(-2, self._perm_index.argsort())
        forces = forces.to(device=in_device, dtype=in_dtype)
        return forces.squeeze(0) if single_frame else forces

    def _fast_for(self, positions: Tensor) -> FastForces:
        """Return the :class:`FastForces` for ``positions.shape[0]`` frames, building and checking it once.

        :param positions: ``(F, N, 3)`` in Angstrom, model bead order; the build is captured at them.
        :raises RuntimeError: If the new build disagrees with the autograd forces at ``positions``."""
        if (fast := self._fast.get(positions.shape[0])) is None:
            fast = FastForces(
                self._models, self._template, positions, device=self._device, dtype=self._dtype
            )
            x = positions.detach().requires_grad_(True)
            with torch.enable_grad():
                fast.check(-torch.autograd.grad(self._energy(x).sum(), x)[0])
            self._fast[positions.shape[0]] = fast
        return fast

    def _check_shape(self, positions: Tensor) -> None:
        """Raise ``ValueError`` unless ``positions`` is ``(N, 3)`` or ``(F, N, 3)`` for the bound topology."""
        if positions.dim() not in (2, 3):
            raise ValueError(f"positions must be (N, 3) or (F, N, 3), got {tuple(positions.shape)}")
        if positions.shape[-2:] != (self._n_atoms, 3):
            raise ValueError(
                f"positions must end in ({self._n_atoms}, 3) to match the bound topology, "
                f"got {tuple(positions.shape)}"
            )

    def _energy(self, positions: Tensor) -> Tensor:
        """Sum the surviving energy terms over ``(F, N, 3)`` positions in Angstrom; returns ``(F,)`` energies.

        :raises RuntimeError: If a term returns a non-per-frame energy (a zero-interaction term
            that escaped pruning)."""
        n_frames = positions.shape[0]
        data = self._static_batch(n_frames)
        data.pos = positions.reshape(-1, 3)
        data.out = {}

        total = None
        for name, module in self._models.items():
            data = module(data)
            energy = data.out[name][_ENERGY_KEY].reshape(-1)
            if energy.shape != (n_frames,):
                raise RuntimeError(
                    f"term {name!r} returned an energy of shape "
                    f"{tuple(data.out[name][_ENERGY_KEY].shape)} for {n_frames} frames; "
                    "an empty interaction list would do this (see prune_empty_terms)."
                )
            total = energy if total is None else total + energy
        return total

    def _static_batch(self, n_frames: int) -> Any:
        """Return the position-independent batch scaffold for ``n_frames`` frames, cached per count.

        Reuse is safe because SchNet rebuilds its radius graph from ``pos`` on every forward. It is
        assembled by hand to keep torch-geometric's ``collate`` out of module scope."""
        if (cached := self._batch_cache.get(n_frames)) is not None:
            return cached

        n_atoms, device = self._n_atoms, self._device
        frames = torch.arange(n_frames, device=device)

        data = copy.deepcopy(self._template)
        data.atom_types = self._template.atom_types.repeat(n_frames)
        data.n_atoms = torch.full((n_frames,), n_atoms, dtype=torch.long, device=device)
        # SchNet needs `batch` (it scatters energies by it and reads data.batch[-1]).
        data.batch = frames.repeat_interleave(n_atoms)
        data.ptr = torch.arange(n_frames + 1, device=device) * n_atoms

        offsets = (frames * n_atoms).view(1, n_frames, 1)
        neighbor_list = {}
        for name, term in self._template.neighbor_list.items():
            index_mapping = term["index_mapping"]
            order, n_interactions = index_mapping.shape
            neighbor_list[name] = {
                **term,
                # (order, M) -> (order, F*M), frame-major to match mapping_batch below.
                "index_mapping": (index_mapping.unsqueeze(1) + offsets).reshape(
                    order, n_frames * n_interactions
                ),
                "mapping_batch": frames.repeat_interleave(n_interactions),
            }
        data.neighbor_list = neighbor_list

        # mlcg 0.3.0's SchNet drops these bead pairs from its radius graph; as for the neighbour
        # lists, each frame needs its own offset copy or only frame 0 is excluded.
        if (excluded := getattr(self._template, "excluded_pairs", None)) is not None:
            pairs = excluded["index_mapping"]
            data.excluded_pairs = {
                **excluded,
                "index_mapping": (pairs.unsqueeze(1) + offsets).reshape(2, -1),
            }

        # Integrator-only, and its length would disagree with the batched fields.
        if getattr(data, "masses", None) is not None:
            del data.masses

        self._batch_cache[n_frames] = data
        return data

    def _prepare_template(self, template: Any) -> Any:
        """Move a configuration's static tensors to this potential's device, keeping integer dtypes."""
        template.atom_types = template.atom_types.to(self._device)
        template.n_atoms = template.n_atoms.to(self._device)
        template.neighbor_list = {
            name: {
                key: value.to(self._device) if isinstance(value, Tensor) else value
                for key, value in term.items()
            }
            for name, term in template.neighbor_list.items()
        }
        if (excluded := getattr(template, "excluded_pairs", None)) is not None:
            template.excluded_pairs = {
                key: value.to(self._device) if isinstance(value, Tensor) else value
                for key, value in excluded.items()
            }
        return template


def _check_backbone_embeddings(
    bead_topology: "mdtraj.Topology",  # noqa: F821
    atom_types: Tensor,
) -> None:
    """Assert the backbone beads' embedding indices are residue-independent.

    ``N``/``C``/``O`` each map to one index regardless of residue, so a mismatch catches an
    ``input_pdb`` and ``configurations_file`` describing different systems. ``ACE``/``NME`` are exempt.

    :raises ValueError: If a backbone bead name maps to more than one index."""
    for name in _BACKBONE_BEADS:
        indices = [
            i
            for i, atom in enumerate(bead_topology.atoms)
            if atom.name == name and atom.residue.name not in _CAP_RESIDUES
        ]
        if not indices:
            continue
        distinct = sorted({int(atom_types[i]) for i in indices})
        if len(distinct) > 1:
            raise ValueError(
                f"bead {name!r} maps to several embedding indices {distinct} across residues; "
                "input_pdb and configurations_file most likely describe different systems."
            )
