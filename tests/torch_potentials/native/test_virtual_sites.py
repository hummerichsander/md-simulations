"""``virtual_sites``: average sites read as linear weights of their parents, collated and placed in torch."""

import numpy as np
import pytest
import torch

from md_simulations.torch_potentials.native import UnsupportedForceError, collate, system_spec
from md_simulations.torch_potentials.native.virtual_sites import (
    collate_virtual_sites,
    place_virtual_sites,
    virtual_site_data,
)

openmm = pytest.importorskip("openmm", reason="requires the 'simulate' extra")


def _system(*sites) -> openmm.System:
    """Three real particles (0 to 2), then one virtual site per ``(kind, *args)`` of ``sites``."""
    system = openmm.System()
    for _ in range(3):
        system.addParticle(1.0)
    for k, (make, *args) in enumerate(sites):
        system.addParticle(0.0)
        system.setVirtualSite(3 + k, make(*args))
    return system


def _average_sites() -> openmm.System:
    """A two-particle and a three-particle average site over particles 0 to 2."""
    return _system(
        (openmm.TwoParticleAverageSite, 0, 1, 0.3, 0.7),
        (openmm.ThreeParticleAverageSite, 0, 1, 2, 0.2, 0.3, 0.5),
    )


def _openmm_positions(system: openmm.System, pos: np.ndarray) -> np.ndarray:
    """Every particle's position after OpenMM places the virtual sites from the real ones in ``pos``."""
    context = openmm.Context(
        system, openmm.VerletIntegrator(0.001), openmm.Platform.getPlatformByName("Reference")
    )
    context.setPositions(pos)
    context.computeVirtualSites()
    return np.asarray(context.getState(getPositions=True).getPositions(asNumpy=True)._value)


def test_virtual_site_data_reads_each_average_as_padded_weights() -> None:
    """Two- and three-particle sites give ``index``, ``(V, 3)`` parents and float64 weights, padded with a zero weight."""
    data = virtual_site_data(_average_sites())
    assert data["index"].tolist() == [3, 4]
    assert data["parents"].tolist() == [[0, 1, 0], [0, 1, 2]]
    assert data["weights"].dtype == torch.float64
    torch.testing.assert_close(
        data["weights"], torch.tensor([[0.3, 0.7, 0.0], [0.2, 0.3, 0.5]], dtype=torch.float64)
    )


def test_a_site_is_placed_where_openmm_places_it_and_differentiably() -> None:
    """``place_virtual_sites`` equals OpenMM's placement, and the site's gradient reaches its parents by their weights."""
    system = _average_sites()
    pos = np.random.default_rng(0).normal(size=(5, 3))
    x = torch.tensor(pos, requires_grad=True)
    placed = place_virtual_sites(x, virtual_site_data(system))
    np.testing.assert_allclose(placed.detach().numpy(), _openmm_positions(system, pos), atol=1e-12)

    (g,) = torch.autograd.grad(placed[3, 0], x)
    torch.testing.assert_close(
        g[:, 0], torch.tensor([0.3, 0.7, 0.0, 0.0, 0.0], dtype=torch.float64)
    )


def test_a_system_without_sites_has_none_and_places_nothing() -> None:
    """No site anywhere gives ``None`` through every layer, and placing with ``None`` returns the positions."""
    system = _system()
    assert virtual_site_data(system) is None
    assert collate_virtual_sites([None, None], [0, 3, 6]) is None
    x = torch.zeros(3, 3)
    assert place_virtual_sites(x, None) is x
    collated = collate([system_spec(system)] * 2)
    assert collated.virtual_sites is None


def test_collation_offsets_each_samples_sites_and_skips_samples_without() -> None:
    """Sites of the samples that have them are concatenated with their indices offset by that sample's start."""
    data = virtual_site_data(_average_sites())
    merged = collate_virtual_sites([data, None, data], [0, 5, 8, 13])
    assert merged["index"].tolist() == [3, 4, 11, 12]
    assert merged["parents"].tolist() == [[0, 1, 0], [0, 1, 2], [8, 9, 8], [8, 9, 10]]
    assert merged["weights"].shape == (4, 3)


def test_a_site_that_is_not_a_plain_average_raises() -> None:
    """An out-of-plane site and a site built on another site both raise ``UnsupportedForceError``."""
    out_of_plane = _system((openmm.OutOfPlaneSite, 0, 1, 2, 0.1, 0.2, 0.3))
    with pytest.raises(UnsupportedForceError, match="OutOfPlaneSite"):
        virtual_site_data(out_of_plane)

    nested = _system(
        (openmm.TwoParticleAverageSite, 0, 1, 0.5, 0.5),
        (openmm.TwoParticleAverageSite, 2, 3, 0.5, 0.5),
    )
    with pytest.raises(UnsupportedForceError, match="depends on virtual site 3"):
        virtual_site_data(nested)
