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
   mlcg's priors ``scatter`` without ``dim_size``, so an empty term returns a length-0 energy
   that collapses the running sum. :func:`prune_empty_terms` drops them (18 of 51 for
   trp-cage); mlcg's ``specialize_priors`` is unusable because it bakes the frame count into
   the model. :func:`_patch_scatter_dim_size` supplies the missing argument, which also removes
   a per-term host synchronisation and makes ``force_mode="cuda-graph"`` possible.
3. The prior ``index_mapping`` arrays index bead *positions*, so a caller whose CG topology
   orders beads differently gets silently wrong energies. :func:`bead_permutation` derives the
   reordering and :class:`CGSchNetPotential` applies it as an autograd op.

The model is native Angstrom + kcal/mol and non-periodic, so a unit cell is rejected. Only
``torch`` is imported here; mlcg arrives via ``torch.load`` in :meth:`CGSchNetPotential.from_config`."""

import copy
import logging
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import torch
from torch import Tensor, nn

from md_simulations.torch_potentials.bridge import KCALMOL_TO_KJMOL, NM_TO_ANG

if TYPE_CHECKING:
    from md_simulations.config import CGSchNetConfig

logger = logging.getLogger(__name__)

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

#: How :meth:`CGSchNetPotential.forces` is evaluated.
ForceMode = Literal["eager", "compile", "cuda-graph"]

# mlcg modules whose module-level ``scatter`` name is rebound by _patch_scatter_dim_size.
_SCATTER_MODULES = (
    "mlcg.nn.schnet",
    "mlcg.nn.prior.harmonic",
    "mlcg.nn.prior.repulsion",
    "mlcg.nn.prior.fourier_series",
    "mlcg.nn.prior.polynomial",
    "mlcg.nn.prior.restricted_bending",
)
# Number of structures the term currently being evaluated scatters into, or None outside
# our own forward. A single-element list rather than a global so the patched scatter can
# read it without a `global` declaration.
_FRAME_COUNT: list[int | None] = [None]
_SCATTER_PATCHED = False


def _patch_scatter_dim_size() -> None:
    """Give mlcg's ``scatter`` calls the ``dim_size`` they omit. Idempotent.

    mlcg reduces per-interaction energies with ``scatter(y, mapping_batch, dim=0, reduce="sum")``
    and never passes ``dim_size``, so torch-geometric derives it as ``int(index.max()) + 1``: a
    device-to-host sync on every term. That (1) makes CUDA-graph capture impossible
    (``cudaErrorStreamCaptureUnsupported``; with ``dim_size`` the prior stack replays ~8x faster)
    and (2) is the missing argument behind the empty-term bug (module docstring, point 2).

    It only fills a ``dim_size`` left as ``None`` while :func:`_scatter_frames` has set the frame
    count; outside our own forward the stock behaviour is untouched, which matters because the
    patch is process-wide."""
    global _SCATTER_PATCHED
    if _SCATTER_PATCHED:
        return

    import importlib

    import torch_geometric.utils

    original = torch_geometric.utils.scatter

    def scatter(src, index, dim=0, dim_size=None, reduce="sum"):
        if dim_size is None:
            dim_size = _FRAME_COUNT[0]
        return original(src, index, dim=dim, dim_size=dim_size, reduce=reduce)

    patched = []
    for name in _SCATTER_MODULES:
        try:
            module = importlib.import_module(name)
        except ImportError:  # an mlcg release without that prior
            continue
        if hasattr(module, "scatter"):
            module.scatter = scatter
            patched.append(name)
    _SCATTER_PATCHED = True
    logger.debug(f"Patched scatter(dim_size=...) into {len(patched)} mlcg modules")


@contextmanager
def _scatter_frames(n_frames: int):
    """Make the patched ``scatter`` use ``n_frames`` as its ``dim_size``."""
    previous = _FRAME_COUNT[0]
    _FRAME_COUNT[0] = n_frames
    try:
        yield
    finally:
        _FRAME_COUNT[0] = previous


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
        force_mode: ForceMode = "eager",
    ) -> None:
        """Bind pruned energy terms and a static system to a topology.

        :param template: One mlcg ``AtomicData`` supplying ``atom_types``, ``neighbor_list`` and
            ``n_atoms``; its ``pos`` and ``masses`` are unused.
        :param permutation: Caller -> model bead order, or ``None`` for identity.
        :param max_batch_frames: Frames per mlcg forward; the frame axis is chunked.
        :param energy_to_kjmol: The model's energy unit expressed in kJ/mol.
        :raises ValueError: On a bad ``max_batch_frames``, an unknown ``force_mode``, or
            ``"cuda-graph"`` with the SchNet term present."""
        if max_batch_frames < 1:
            raise ValueError(f"max_batch_frames must be >= 1 (got {max_batch_frames}).")
        if force_mode not in ("eager", "compile", "cuda-graph"):
            raise ValueError(
                f"unknown force_mode {force_mode!r}; expected 'eager', 'compile' or 'cuda-graph'."
            )
        if force_mode == "cuda-graph" and _SCHNET_KEY in energy_models:
            # Refused rather than attempted-and-caught on purpose: SchNet rebuilds its radius
            # graph inside the forward, and mlcg's torch_neighbor_list branches on
            # `if torch.any(pbc)` -- a Python branch on a GPU tensor -- before reaching
            # radius_graph's data-dependent output size. Capture therefore cannot succeed, and a
            # failed capture leaves the CUDA context in an error state that outlives this call.
            raise ValueError(
                "force_mode='cuda-graph' cannot be used with the SchNet term: its radius graph "
                "is rebuilt from positions on every forward, which a CUDA graph cannot capture. "
                "Use force_mode='compile' for the full model, or 'cuda-graph' for a priors-only "
                "checkpoint."
            )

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
        self._force_mode: ForceMode = force_mode
        self._graphs: dict[int, tuple[Tensor, Tensor, Any]] = {}
        self._compiled_forces: Any = None
        _patch_scatter_dim_size()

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
        force_mode: ForceMode = "eager",
    ) -> "CGSchNetPotential":
        """Build the potential from a cgschnet simulation config.

        Reads ``model_file``, ``configurations_file`` (the source of ``atom_types`` and the prior
        neighbour lists) and ``input_pdb`` (the model's bead order).

        :param dtype: Dtype override, a torch dtype or ``"float32"``/``"float64"``; defaults to
            ``config.dtype``.
        :raises FileNotFoundError: If any of the three inputs is missing.
        :raises ValueError: On a bead-count, permutation or embedding inconsistency."""
        import mdtraj as md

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

        logger.info(f"Loading CG model:       {model_path}")
        # map_location='cpu' then .to(device): loading a ~390 MB pickle straight onto
        # the GPU can OOM a device that is already holding a training run.
        model = torch.load(str(model_path), map_location="cpu", weights_only=False)

        logger.info(f"Loading configurations: {configs_path}")
        configurations = torch.load(str(configs_path), map_location="cpu", weights_only=False)
        if not isinstance(configurations, (list, tuple)):
            configurations = [configurations]
        if not 0 <= config.replica < len(configurations):
            raise ValueError(
                f"replica {config.replica} out of range for {len(configurations)} configurations."
            )
        template = copy.deepcopy(configurations[config.replica])

        n_beads = int(template.n_atoms.reshape(-1)[0])
        if n_beads != topology.n_atoms:
            raise ValueError(
                f"the configuration has {n_beads} beads but the supplied topology has "
                f"{topology.n_atoms}; these are different systems."
            )

        bead_topology = md.load_topology(str(bead_pdb))
        permutation = bead_permutation(bead_topology, topology)
        _check_backbone_embeddings(bead_topology, template.atom_types)
        if permutation != list(range(n_beads)):
            logger.info(
                f"Reordering beads to the model's order (from {bead_pdb.name}): "
                f"first indices {permutation[:5]}"
            )

        models, neighbor_list, pruned = prune_empty_terms(
            unwrap_energy_models(model), template.neighbor_list
        )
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
            energy_to_kjmol=KCALMOL_TO_KJMOL if config.model_energy_unit == "kcal/mol" else 1.0,
            force_mode=force_mode,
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
        """Move the model and static system to another device and/or dtype, in place; returns ``self``."""
        if device is not None:
            self._device = torch.device(device)
        if dtype is not None:
            self._dtype = dtype

        for name, module in self._models.items():
            self._models[name] = module.to(device=self._device, dtype=self._dtype)
        self._template = self._prepare_template(self._template)
        if self._perm_index is not None:
            self._perm_index = self._perm_index.to(self._device)
        self._batch_cache.clear()  # cached batches pin the old device/dtype
        self._graphs.clear()  # a captured graph pins the old device, dtype and buffers
        self._compiled_forces = None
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
        if positions.dim() not in (2, 3):
            raise ValueError(f"positions must be (N, 3) or (F, N, 3), got {tuple(positions.shape)}")
        if positions.shape[-2:] != (self._n_atoms, 3):
            raise ValueError(
                f"positions must end in ({self._n_atoms}, 3) to match the bound topology, "
                f"got {tuple(positions.shape)}"
            )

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

    @property
    def force_mode(self) -> ForceMode:
        """How :meth:`forces` is evaluated."""
        return self._force_mode

    def forces(self, positions: Tensor) -> Tensor:
        """Return ``-dU/dx`` at ``positions``, by the configured ``force_mode``.

        At a few beads the model is kernel-launch bound (~315 launches per call for four priors
        on six beads), so the mode matters more than system size. RTX 4060, ala2, batch 1:
        eager 2.75 ms priors-only / 5.40 ms full; compile 3.4 ms full (several s warmup);
        cuda-graph 0.33 ms priors-only (8.4x), refused for the full model (see ``__init__``).

        ``"compile"`` wraps the eager path in ``torch.compile(mode="reduce-overhead")``, compiles
        once per frame count, and differs from eager by float32 rounding (~5e-3 kJ/mol/nm).
        ``"cuda-graph"`` captures the fused forward and backward once per frame count (forces
        bit-identical); ``max_batch_frames`` is ignored, so a batch too large for the device
        fails here where eager would have chunked it. Both accelerated modes return a fresh,
        **non-differentiable** copy, because each replays into buffers the next call overwrites.

        :param positions: ``(N, 3)`` or ``(F, N, 3)`` bead positions in nanometre.
        :return: Forces in kJ/mol/nm, shaped like ``positions``.
        :raises RuntimeError: If a CUDA-graph capture fails despite the constructor's check."""
        if self._force_mode == "cuda-graph":
            return self._graphed_forces(positions)
        if self._force_mode == "compile":
            if self._compiled_forces is None:
                self._compiled_forces = torch.compile(
                    self._eager_forces, mode="reduce-overhead", dynamic=False
                )
            # The batch scaffold must be built *outside* the compiled region. Left to be
            # created on the first compiled call, its tensors are allocated in inductor's CUDA
            # graph pool, cached in _batch_cache, and then fed back as inputs to the next call
            # -- by which time the pool has overwritten them ("accessing tensor output of
            # CUDAGraphs that has been overwritten by a subsequent run").
            self._warm_batch_cache(1 if positions.dim() == 2 else positions.shape[0])
            # "reduce-overhead" runs the compiled graph through inductor's CUDA graph trees,
            # which recycle output buffers between invocations. Without marking the step and
            # copying out, a force tensor the caller is still holding is silently overwritten
            # by the next call -- or, if it is read after two more calls, raises
            # "accessing tensor output of CUDAGraphs that has been overwritten".
            torch.compiler.cudagraph_mark_step_begin()
            return self._compiled_forces(positions).clone()
        return self._eager_forces(positions)

    def _warm_batch_cache(self, n_frames: int) -> None:
        """Build the static batch scaffolds this frame count will chunk into."""
        for start in range(0, n_frames, self._max_batch_frames):
            self._static_batch(min(self._max_batch_frames, n_frames - start))

    def _eager_forces(self, positions: Tensor) -> Tensor:
        """Forces by a plain autograd pass through :meth:`__call__`."""
        positions = positions.detach().requires_grad_(True)
        return -torch.autograd.grad(self(positions).sum(), positions)[0]

    def _graphed_forces(self, positions: Tensor) -> Tensor:
        """Forces by replaying a captured CUDA graph, capturing on first use."""
        key = 1 if positions.dim() == 2 else positions.shape[0]
        if (entry := self._graphs.get(key)) is None:
            entry = self._capture(positions)
            self._graphs[key] = entry

        static_positions, static_forces, graph = entry
        static_positions.data.copy_(positions.reshape(static_positions.shape))
        graph.replay()
        forces = static_forces.clone().to(device=positions.device, dtype=positions.dtype)
        return forces.reshape(positions.shape)

    def _capture(self, positions: Tensor) -> tuple[Tensor, Tensor, Any]:
        """Capture the fused forward and backward for this batch shape, warming up on a side stream.

        :param positions: A representative batch; only its shape and device are kept.
        :return: ``(static_positions, static_forces, graph)``.
        :raises RuntimeError: If capture fails, with the likely cause named."""
        static_positions = (
            positions.detach()
            .clone()
            .to(device=self._device, dtype=self._dtype)
            .requires_grad_(True)
        )

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._fused_forces(static_positions)
        torch.cuda.current_stream().wait_stream(stream)

        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(graph):
                static_forces = self._fused_forces(static_positions)
        except RuntimeError as exc:
            raise RuntimeError(
                f"CUDA graph capture of {sorted(self._models)} failed ({exc}). A term that "
                "branches on tensor values, allocates a data-dependent shape, or synchronises "
                "with the host cannot be captured; use force_mode='compile' instead."
            ) from exc
        logger.info(f"Captured a CUDA graph for {static_positions.shape[0]} frame(s)")
        return static_positions, static_forces, graph

    def _fused_forces(self, static_positions: Tensor) -> Tensor:
        """Forward and backward on the graph's own static input buffer."""
        return -torch.autograd.grad(self(static_positions).sum(), static_positions)[0]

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
            with _scatter_frames(n_frames):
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
