"""Virtual sites of an OpenMM ``System``: read as linear weights of their parents, placed in torch.

Only the average sites (``TwoParticleAverageSite``, ``ThreeParticleAverageSite``) are linear in
their parents' positions, which makes placement a gather and a weighted sum that stays twice
differentiable; ``OutOfPlaneSite`` and ``LocalCoordinatesSite`` raise ``UnsupportedForceError``.
The ``System`` is read by duck typing, so this module imports no openmm."""

from collections.abc import Sequence
from typing import Any

import torch
from torch import Tensor

from md_simulations.torch_potentials.native.geometry import take
from md_simulations.torch_potentials.native.spec import UnsupportedForceError

_WIDTH = 3  # parents per site; a two-particle site pads with a zero weight


def virtual_site_data(system: Any) -> dict[str, Tensor] | None:
    """Placement data of the virtual sites of ``system``, or ``None`` when it has none.

    :return: ``index`` ``(V,)`` local particle of each site, ``parents`` ``(V, 3)`` local particles
        and ``weights`` ``(V, 3)`` float64, so that ``x[index] = sum(weights * x[parents])``.
    :raises UnsupportedForceError: For a site that is not a (two or three particle) average of
        its parents, or one whose parent is itself a virtual site."""
    n = system.getNumParticles()
    index: list[int] = []
    parents: list[list[int]] = []
    weights: list[list[float]] = []
    for i in range(n):
        if not system.isVirtualSite(i):
            continue
        site = system.getVirtualSite(i)
        name = type(site).__name__
        if name not in ("TwoParticleAverageSite", "ThreeParticleAverageSite"):
            raise UnsupportedForceError(f"virtual site {name} of particle {i} is not supported")
        p = [site.getParticle(k) for k in range(site.getNumParticles())]
        w = [site.getWeight(k) for k in range(site.getNumParticles())]
        for parent in p:
            if system.isVirtualSite(parent):
                raise UnsupportedForceError(
                    f"virtual site {i} depends on virtual site {parent}; only real parents are supported"
                )
        index.append(i)
        parents.append(p + [p[0]] * (_WIDTH - len(p)))
        weights.append(w + [0.0] * (_WIDTH - len(w)))
    if not index:
        return None
    return {
        "index": torch.tensor(index, dtype=torch.long),
        "parents": torch.tensor(parents, dtype=torch.long),
        "weights": torch.tensor(weights, dtype=torch.float64),
    }


def collate_virtual_sites(
    sites: Sequence[dict[str, Tensor] | None],
    ptr: Sequence[int],
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float64,
) -> dict[str, Tensor] | None:
    """Concatenate each sample's placement data, offsetting particle indices by ``ptr``.

    :param sites: ``virtual_site_data`` of each sample, ``None`` for one without sites.
    :param ptr: Start of each sample in the flat particle layout (at least ``len(sites)`` entries).
    :return: One dict in the layout of ``virtual_site_data`` over the whole batch, or ``None`` when
        no sample has a site."""
    present = [(b, s) for b, s in enumerate(sites) if s is not None]
    if not present:
        return None
    return {
        "index": torch.cat([s["index"] + ptr[b] for b, s in present]).to(device),
        "parents": torch.cat([s["parents"] + ptr[b] for b, s in present]).to(device),
        "weights": torch.cat([s["weights"] for _, s in present]).to(device=device, dtype=dtype),
    }


def place_virtual_sites(x: Tensor, sites: dict[str, Tensor] | None) -> Tensor:
    """Replace the rows of ``x`` ``(ΣN, 3)`` that are virtual sites by the weighted sum of their parents.

    Out of place, so the result stays differentiable (twice) through the parents' rows."""
    if sites is None:
        return x
    placed = (sites["weights"].unsqueeze(-1) * take(x, sites["parents"])).sum(dim=1)
    return x.index_put((sites["index"],), placed)
