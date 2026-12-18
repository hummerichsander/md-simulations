"""``NativePotential``: one compiled ``SystemSpec`` behind the ``PotentialLike`` interface.

The spec is collated once per frame count, device and dtype and the batch is kept, so a trajectory
of ``F`` frames is one ``energy`` pass (and repeated calls with ``F`` frames collate nothing). Like
the rest of ``native/`` this imports no openmm."""

from collections import OrderedDict
from typing import Literal

import torch
from torch import Tensor

from md_simulations.torch_potentials.native.batch import CollatedSystem, collate, plain_tensors
from md_simulations.torch_potentials.native.energy import energy, energy_terms
from md_simulations.torch_potentials.native.spec import SystemSpec

# Frame counts whose collated batch is kept; the oldest is dropped beyond this.
_CACHE_SIZE = 8


class NativePotential:
    """Differentiable potential energy of one system compiled to native torch terms.

    Positions go in as ``(N, 3)`` or ``(F, N, 3)`` nm and energies come out in kJ/mol,
    differentiable twice (once with ``compile=True``). By default it follows the device and dtype of
    the positions; :meth:`to` pins them."""

    def __init__(
        self,
        spec: SystemSpec,
        topology: "mdtraj.Topology",  # noqa: F821
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
        compile: bool = False,
        precision: Literal["double", "mixed"] = "double",
    ) -> None:
        """Bind a compiled ``spec`` to the mdtraj ``Topology`` of its input atoms.

        :param device: Device to evaluate on, or ``None`` to follow the positions.
        :param dtype: Floating dtype to evaluate in, or ``None`` to follow the positions.
        :param compile: Evaluate through ``torch.compile`` (an experiment; see ``energy``). Forces by a
            backward pass work, a second derivative raises ``RuntimeError``.
        :param precision: ``"double"`` evaluates everything in the evaluation dtype. ``"mixed"``
            evaluates the four pair kernels (``nonbonded``, ``custom_nonbonded``, ``custom_gb``,
            ``custom_hbond``) in float32 from float64 distances and accumulates their energies, and
            through autograd's gathers the forces, in float64, as OpenMM's mixed mode; the other
            kernels stay float64. Fixed per instance, so it is not part of the batch cache key; it
            needs a float64 evaluation dtype and its error is stated in ``docs/potentials.md``
            (parity at decision 5's tolerances holds for ``"double"`` only).
        :raises ValueError: If the topology's atom count is not ``spec.n_input``, ``precision`` is
            not ``"double"`` or ``"mixed"``, or ``precision="mixed"`` meets a dtype other than
            float64."""
        if topology.n_atoms != spec.n_input:
            raise ValueError(
                f"the spec takes {spec.n_input} input atoms, the topology has {topology.n_atoms}"
            )
        if precision not in ("double", "mixed"):
            raise ValueError(f"precision must be 'double' or 'mixed', got {precision!r}")
        self._precision = precision
        if dtype is not None:
            self._check_dtype(dtype)
        self._spec = spec
        self._topology = topology
        self._device = None if device is None else torch.device(device)
        self._dtype = dtype
        self._compile = compile
        self._cache: OrderedDict[tuple[int, torch.device, torch.dtype], CollatedSystem] = (
            OrderedDict()
        )

    @property
    def n_atoms(self) -> int:
        """Number of input atoms of the bound system."""
        return self._spec.n_input

    @property
    def topology(self) -> "mdtraj.Topology":  # noqa: F821
        """The bound mdtraj ``Topology``."""
        return self._topology

    @property
    def spec(self) -> SystemSpec:
        """The compiled spec, with the parameters of every term."""
        return self._spec

    def to(
        self, device: str | torch.device | None = None, dtype: torch.dtype | None = None
    ) -> "NativePotential":
        """Pin the device and/or dtype of the evaluation, in place; returns ``self``.

        Inputs are cast to them and the energy is cast back to the input's. The collated batches
        are dropped, since they live on the old device and dtype."""
        if device is not None:
            self._device = torch.device(device)
        if dtype is not None:
            self._check_dtype(dtype)
            self._dtype = dtype
        self._cache.clear()
        return self

    def __call__(
        self,
        positions: Tensor,
        unitcell_lengths: Tensor | None = None,
        unitcell_angles: Tensor | None = None,
    ) -> Tensor:
        """Return the differentiable potential energy at ``positions``.

        :param positions: ``(N, 3)`` or ``(F, N, 3)`` in nanometre, in the bound topology's atom
            order. Set ``requires_grad=True`` to recover forces as ``-positions.grad``.
        :param unitcell_lengths: Must be ``None``: the native terms are non-periodic.
        :param unitcell_angles: Must be ``None``: the native terms are non-periodic.
        :return: Scalar energy in kJ/mol for ``(N, 3)`` input, else ``(F,)``; differentiable twice.
        :raises NotImplementedError: If a unit cell is supplied.
        :raises ValueError: On a malformed ``positions`` shape."""
        self._check_cell(unitcell_lengths, unitcell_angles)
        x, collated, single_frame, in_device, in_dtype = self._prepare(positions)
        e = energy(x, collated, compile=self._compile).to(device=in_device, dtype=in_dtype)
        return e.squeeze(0) if single_frame else e

    def energy_terms(self, positions: Tensor, groups: int | set[int] = -1) -> dict[str, Tensor]:
        """Return the energy split by the OpenMM force it came from, ``{str(TermLabel): energy}``.

        The entries sum to :meth:`__call__` and are shaped like its result, scalar for ``(N, 3)``
        input and ``(F,)`` for ``(F, N, 3)``, differentiable like it. Only forces that compile to a
        term have an entry (``CMMotionRemover`` and empty forces do not; OpenMM gives them 0). The
        forces of one term are the caller's: ``torch.autograd.grad(terms[k].sum(), x,
        retain_graph=True)`` per entry.

        :param positions: As :meth:`__call__`.
        :param groups: Force groups to include as ``build_calculator`` reads them: ``-1`` for all, an
            int bitmask or a set of indices; a force counts by its ``TermLabel.group``.
        :raises ValueError: On a malformed ``positions`` shape or a group outside 0 to 31."""
        x, collated, single_frame, in_device, in_dtype = self._prepare(positions)
        terms = energy_terms(x, collated, compile=self._compile, groups=groups)
        return {
            key: (
                e.to(device=in_device, dtype=in_dtype).squeeze(0)
                if single_frame
                else e.to(device=in_device, dtype=in_dtype)
            )
            for key, e in terms.items()
        }

    def forces(self, positions: Tensor) -> Tensor:
        """Return ``-dU/dx`` at ``positions`` by a plain autograd pass through :meth:`__call__`.

        :param positions: ``(N, 3)`` or ``(F, N, 3)`` in nanometre.
        :return: Forces in kJ/mol/nm, shaped like ``positions``."""
        positions = positions.detach().requires_grad_(True)
        return -torch.autograd.grad(self(positions).sum(), positions)[0]

    @staticmethod
    def _check_cell(unitcell_lengths: Tensor | None, unitcell_angles: Tensor | None) -> None:
        """Raise ``NotImplementedError`` when a unit cell is supplied."""
        if unitcell_lengths is not None or unitcell_angles is not None:
            raise NotImplementedError(
                "the native potential is non-periodic, so a unit cell cannot be honoured; "
                "pass unitcell_lengths=None."
            )

    def _prepare(
        self, positions: Tensor
    ) -> tuple[Tensor, CollatedSystem, bool, torch.device, torch.dtype]:
        """Check ``positions`` and return them flat on the evaluation device and dtype.

        :return: The flat positions, the collated batch, whether the input was a single frame, and
            the input's device and dtype."""
        if positions.dim() not in (2, 3):
            raise ValueError(f"positions must be (N, 3) or (F, N, 3), got {tuple(positions.shape)}")
        if positions.shape[-2:] != (self.n_atoms, 3):
            raise ValueError(
                f"positions must end in ({self.n_atoms}, 3) to match the bound topology, "
                f"got {tuple(positions.shape)}"
            )
        in_device, in_dtype = positions.device, positions.dtype
        single_frame = positions.dim() == 2
        x = positions.unsqueeze(0) if single_frame else positions
        device = in_device if self._device is None else self._device
        dtype = in_dtype if self._dtype is None else self._dtype
        self._check_dtype(dtype)
        x = x.to(device=device, dtype=dtype)
        collated = self._collated(x.shape[0], device, dtype)
        return x.reshape(-1, 3), collated, single_frame, in_device, in_dtype

    def _check_dtype(self, dtype: torch.dtype) -> None:
        """Raise ``ValueError`` when ``precision="mixed"`` is asked to evaluate in anything but float64."""
        if self._precision == "mixed" and dtype != torch.float64:
            raise ValueError(
                f"precision='mixed' evaluates in float64 and casts the pair kernels itself, "
                f"got dtype {dtype}; use precision='double' for another dtype"
            )

    def _collated(self, n_frames: int, device: torch.device, dtype: torch.dtype) -> CollatedSystem:
        """``n_frames`` copies of the spec, collated; cached per frame count, device and dtype."""
        key = (n_frames, device, dtype)
        if (cached := self._cache.get(key)) is not None:
            self._cache.move_to_end(key)
            return cached
        with (
            plain_tensors()
        ):  # a first call under inference_mode must not leave inference tensors behind
            collated = collate(
                [self._spec] * n_frames,
                device=device,
                dtype=dtype,
                pair_dtype=torch.float32 if self._precision == "mixed" else None,
            )
        self._cache[key] = collated
        if len(self._cache) > _CACHE_SIZE:
            self._cache.popitem(last=False)
        return collated
