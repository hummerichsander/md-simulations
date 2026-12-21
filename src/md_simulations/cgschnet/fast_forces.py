"""Fast forces of a CGSchNet model for MD: condensed priors, mlcg's fused kernels and a CUDA graph.

:class:`CGSchNetPotential` evaluates forces by autograd through ~34 separate energy terms. For
MD, which needs first derivatives only, mlcg offers three speed-ups, bundled here for one fixed
frame count: the prior terms of one type are condensed into one static term
(``condense_all_priors_for_simulation``), every module with a flash path runs its fused kernel,
and the whole force evaluation is replayed as a CUDA graph. The graph's input buffers are fixed,
so a :class:`FastForces` serves exactly one frame count.

It works in the model's own bead order and units (Angstrom in, model energy per Angstrom out),
and owns copies of everything it changes, so the potential's modules are left as they were.
Only ``torch`` is imported at module scope; mlcg arrives inside :class:`FastForces`."""

import copy
import logging
import time
from typing import Any

import torch
from torch import Tensor, nn

logger = logging.getLogger(__name__)

_SCHNET_KEY = "SchNet"
# The same tolerance as the regression test against mlcg's own forces.
_CHECK_RTOL = 1e-3


def unsupported_reason(device: torch.device, dtype: torch.dtype) -> str | None:
    """Name what rules the fast path out, or ``None`` if it can run.

    :param device: The device the potential runs on.
    :param dtype: The dtype the potential runs in."""
    if device.type != "cuda":
        return f"the device is {device}, not CUDA"
    if dtype != torch.float32:
        return f"the dtype is {dtype}, not float32"
    return None


class FastForces:
    """Model forces for a fixed frame count, through condensed priors, fused kernels and a CUDA graph.

    Deliberately **not** an ``nn.Module``, like :class:`CGSchNetPotential`: it holds a second copy
    of the model."""

    def __init__(
        self,
        models: dict[str, nn.Module],
        template: Any,
        positions: Tensor,
        *,
        device: str | torch.device,
        dtype: torch.dtype,
    ) -> None:
        """Condense the priors, fuse the kernels and capture the graph at ``positions``.

        :param models: Pruned bare energy terms by name, as :attr:`CGSchNetPotential._models`.
        :param template: One mlcg ``AtomicData`` supplying ``atom_types`` and the prior neighbour lists.
        :param positions: ``(F, N, 3)`` bead positions in Angstrom, in the model's bead order. They fix
            the frame count and serve as the representative input of the capture.
        :raises ValueError: If ``positions`` is not ``(F, N, 3)`` with ``F >= 1``."""
        if positions.dim() != 3 or positions.shape[0] < 1 or positions.shape[-1] != 3:
            raise ValueError(
                f"positions must be (F, N, 3) with F >= 1, got {tuple(positions.shape)}"
            )

        self._device = torch.device(device)
        self._dtype = dtype
        self._shape = tuple(positions.shape)
        self._positions = positions.detach().to(device=self._device, dtype=dtype).clone()

        start = time.perf_counter()
        with torch.inference_mode(False), torch.enable_grad():
            self._model, self._data, self.graphed = self._build(models, template)
        logger.info(
            f"FastForces for {self.n_frames} frames built in {time.perf_counter() - start:.1f} s; "
            f"CUDA graph: {'yes' if self.graphed else 'no'}."
        )

    @property
    def n_frames(self) -> int:
        """The frame count this build serves."""
        return self._shape[0]

    def __call__(self, positions: Tensor) -> Tensor:
        """Return the forces at ``positions``, a fresh tensor the next call does not overwrite.

        :param positions: ``(F, N, 3)`` bead positions in Angstrom, in the model's bead order.
        :return: Forces in model energy per Angstrom, ``(F, N, 3)`` on this build's device and dtype.
        :raises ValueError: If ``positions`` has another shape than the build's."""
        if tuple(positions.shape) != self._shape:
            raise ValueError(
                f"positions must be {self._shape} like the build, got {tuple(positions.shape)}"
            )
        self._data.pos = (
            positions.detach().to(device=self._device, dtype=self._dtype).reshape(-1, 3).clone()
        )
        self._data.out = {}
        with torch.enable_grad():
            out = self._model(self._data).out
        return out["forces"].detach().reshape(self._shape).clone()

    def check(self, reference: Tensor) -> None:
        """Compare the forces at the build positions with ``reference``.

        :param reference: ``(F, N, 3)`` forces at the build positions from the current path, in the
            same units and order.
        :raises RuntimeError: If a force is not finite or the deviation exceeds ``1e-3 * max|reference|``."""
        fast = self(self._positions)
        reference = reference.detach().to(device=fast.device, dtype=fast.dtype)
        if not torch.isfinite(fast).all():
            raise RuntimeError("the fast forces contain non-finite values.")
        deviation = float((fast - reference).abs().max())
        limit = _CHECK_RTOL * float(reference.abs().max())
        if deviation > limit:
            raise RuntimeError(
                f"the fast forces deviate from the current path by {deviation:.3e}, above the "
                f"limit {limit:.3e} (1e-3 of the largest reference force)."
            )

    def _build(self, models: dict[str, nn.Module], template: Any) -> tuple[Any, Any, bool]:
        """Return ``(model, data, graphed)`` for the collated frames of this build."""
        from mlcg.nn import GradientsOut, SumOut
        from mlcg.nn.flash_models import GraphedModel, optimize_for_inference
        from mlcg.simulation.specialize_prior import condense_all_priors_for_simulation
        from torch_geometric.data.collate import collate

        priors = SumOut(
            nn.ModuleDict(
                {
                    name: GradientsOut(copy.deepcopy(module).cpu())
                    for name, module in models.items()
                    if name != _SCHNET_KEY
                }
            )
        )
        # One object repeated F times raises KeyError: condensing pops a neighbour-list key per element.
        frames = [_cpu_frame(template, pos) for pos in self._positions]
        model, frames = condense_all_priors_for_simulation(priors, frames)
        if (schnet := models.get(_SCHNET_KEY)) is not None:
            model.models[_SCHNET_KEY] = GradientsOut(copy.deepcopy(schnet))
        model = model.to(device=self._device, dtype=self._dtype).eval().requires_grad_(False)

        data, _, _ = collate(type(frames[0]), data_list=frames, increment=True, add_batch=True)
        data = data.to(self._device)
        data.pos = data.pos.to(dtype=self._dtype)

        model, _ = optimize_for_inference(
            model, data, optimize={"flash": True, "compile": False, "cuda_graph": True}
        )
        return model, data, isinstance(model, GraphedModel)


def _cpu_frame(template: Any, pos: Tensor) -> Any:
    """Copy ``template`` onto the CPU with positions ``pos``, tensors of its neighbour lists included."""
    frame = copy.deepcopy(template)
    frame.pos = pos.detach().cpu().clone()
    frame.atom_types = frame.atom_types.cpu()
    frame.n_atoms = frame.n_atoms.cpu()
    frame.neighbor_list = {
        name: {k: v.cpu() if isinstance(v, Tensor) else v for k, v in term.items()}
        for name, term in frame.neighbor_list.items()
    }
    if (excluded := getattr(frame, "excluded_pairs", None)) is not None:
        frame.excluded_pairs = {
            k: v.cpu() if isinstance(v, Tensor) else v for k, v in excluded.items()
        }
    return frame
