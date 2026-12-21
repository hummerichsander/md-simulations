"""The helper the CGSchNet example scripts share hands a chain its inputs in the caller's bead order."""

import sys
from pathlib import Path

import pytest
import torch
from cgschnet_fakes import _FakeAtomicData, _topology

from md_simulations.cgschnet.potential import CGSchNetCheckpoint
from md_simulations.config import load_config

REPO = Path(__file__).resolve().parents[2]
EXAMPLES = REPO / "examples" / "torch_potentials"
FIXTURE = REPO / "tests" / "fixtures" / "trpcage-cgschnet.yaml"

sys.path.insert(0, str(EXAMPLES))
import benchmark_cgschnet_forces as bench  # noqa: E402
import cgschnet_chain  # noqa: E402

RESIDUES = ["ASP", "ALA", "GLY"]
MODEL_ORDER = ("N", "CA", "CB", "C", "O")
CALLER_ORDER = ("N", "CA", "C", "O", "CB")


@pytest.fixture
def checkpoint(monkeypatch):
    """Serve a three-residue checkpoint, whose bead ``j`` sits at ``10 j`` A and stores the mass ``j + 1`` kcal/mol ps^2/A^2.

    :return: The model-order bead topology; ``CGSchNetCheckpoint.load`` is replaced to serve it."""
    model_top = _topology(RESIDUES, MODEL_ORDER)
    n = model_top.n_atoms
    configurations = [
        _FakeAtomicData(
            pos=(10.0 * torch.arange(n, dtype=torch.float32) + 1000.0 * k)[:, None].expand(n, 3),
            atom_types=torch.arange(n),
            n_atoms=torch.tensor([n]),
            neighbor_list={},
            masses=torch.arange(1, n + 1, dtype=torch.float32),
        )
        for k in range(2)
    ]
    monkeypatch.setattr(
        CGSchNetCheckpoint,
        "load",
        classmethod(lambda cls, config, root, **kw: cls(config, None, configurations, model_top)),
    )
    return model_top


def test_chain_inputs_follow_the_caller_order(checkpoint):
    """Bead ``i`` of the caller's topology gets its own position and mass, not its model slot's."""
    caller_top = _topology(RESIDUES, CALLER_ORDER)
    positions, masses = cgschnet_chain.chain_inputs(
        load_config(FIXTURE), Path("."), caller_top, n_frames=1
    )

    model_slot = {(a.residue.index, a.name): j for j, a in enumerate(checkpoint.atoms)}
    for i, atom in enumerate(caller_top.atoms):
        j = model_slot[atom.residue.index, atom.name]
        assert positions[0, i, 0].item() == pytest.approx(0.1 * 10.0 * j)
        assert masses[i].item() == pytest.approx((j + 1) * 418.4)
    assert masses.tolist() != sorted(masses.tolist())


def test_chain_inputs_shapes_and_units(checkpoint):
    """Frames come out in nm with one starting configuration each, masses in amu."""
    positions, masses = cgschnet_chain.chain_inputs(
        load_config(FIXTURE), Path("."), checkpoint, n_frames=2
    )
    n = checkpoint.n_atoms
    assert positions.shape == (2, n, 3)
    assert masses.shape == (n,)
    assert positions[1, 0, 0].item() - positions[0, 0, 0].item() == pytest.approx(100.0)
    assert positions[0, 1, 0].item() == pytest.approx(1.0)


def test_chain_inputs_reject_a_topology_of_other_beads(checkpoint):
    """A topology that does not hold the model's beads fails loudly instead of being matched by index."""
    with pytest.raises(ValueError, match="bead"):
        cgschnet_chain.chain_inputs(
            load_config(FIXTURE), Path("."), _topology(["ASP", "ALA"], MODEL_ORDER), n_frames=1
        )


def test_deviations_are_relative_to_the_reference():
    """The RMS and the largest deviation are each scaled by the reference's own measure."""
    reference = torch.tensor([[3.0, 0.0], [0.0, 4.0]])
    forces = reference + torch.tensor([[0.0, 0.0], [0.0, 0.4]])
    rms, largest = bench.deviations(forces, reference)
    assert largest == pytest.approx(0.4 / 4.0)
    assert rms == pytest.approx((0.4**2 / 4) ** 0.5 / (25 / 4) ** 0.5)
