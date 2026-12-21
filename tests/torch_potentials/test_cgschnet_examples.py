"""The CGSchNet example scripts: the shared chain inputs, the benchmark deviations and the sampling statistics."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from md_simulations.cgschnet.potential import CGSchNetCheckpoint
from md_simulations.config import load_config
from md_simulations.units import R_KJMOL

from ..cgschnet.fakes import _FakeAtomicData, _topology

REPO = Path(__file__).resolve().parents[2]
EXAMPLES = REPO / "examples" / "torch_potentials"
FIXTURE = REPO / "tests" / "fixtures" / "trpcage-cgschnet.yaml"

sys.path.insert(0, str(EXAMPLES))
import benchmark_cgschnet_forces as bench  # noqa: E402
import cgschnet_chain  # noqa: E402
import compare_cgschnet_sampling as sampling  # noqa: E402

RESIDUES = ["ASP", "ALA", "GLY"]
MODEL_ORDER = ("N", "CA", "CB", "C", "O")
CALLER_ORDER = ("N", "CA", "C", "O", "CB")


@pytest.fixture
def checkpoint(monkeypatch):
    """Serve a three-residue checkpoint, whose bead ``j`` sits at ``10 j`` A and weighs ``12 + j`` amu, stored in kcal/mol ps^2/A^2.

    :return: The model-order bead topology; ``CGSchNetCheckpoint.load`` is replaced to serve it."""
    model_top = _topology(RESIDUES, MODEL_ORDER)
    n = model_top.n_atoms
    configurations = [
        _FakeAtomicData(
            pos=(10.0 * torch.arange(n, dtype=torch.float32) + 1000.0 * k)[:, None].expand(n, 3),
            atom_types=torch.arange(n),
            n_atoms=torch.tensor([n]),
            neighbor_list={},
            masses=(12.0 + torch.arange(n, dtype=torch.float64)) / 418.4,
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
        assert masses[i].item() == pytest.approx(12.0 + j)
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


R, T, K = 32, 100, 3


def synthetic(rng, shift=0.0, replica_sd=0.5):
    """Draw one arm: every observable is a replica offset plus frame noise, ``(R, T)`` or ``(R, T, K)`` for the angles.

    :param shift: Added to the energy, in units of its total standard deviation.
    :param replica_sd: Spread of the replica offsets, the part of the variance that frames share."""
    arm = {}
    for name in sampling.SCALARS:
        offsets = replica_sd * rng.standard_normal((R, 1))
        arm[name] = offsets + rng.standard_normal((R, T))
    arm["energy"] = arm["energy"] + shift * np.hypot(replica_sd, 1.0)
    for name in sampling.ANGLES:
        arm[name] = rng.uniform(-np.pi, np.pi, (R, T, K))
    return arm


def test_equal_distributions_pass():
    """Three arms drawn from one distribution pass every observable."""
    rng = np.random.default_rng(0)
    arms = [synthetic(rng) for _ in range(3)]
    report = sampling.compare(*arms)
    assert report["passed"], report


def test_a_mean_shifted_by_one_standard_deviation_fails():
    """A fast arm whose energy mean sits one standard deviation off fails the z and the divergence."""
    rng = np.random.default_rng(0)
    current_a, current_b = synthetic(rng), synthetic(rng)
    report = sampling.compare(synthetic(rng, shift=1.0), current_a, current_b)
    assert not report["passed"]
    assert not report["z"]["energy"]["passed"]
    assert not report["divergence"]["energy"]["passed"]
    assert report["z"]["end_to_end"]["passed"]


def test_errors_use_replicas():
    """Fully correlated frames count once per replica: the error is the spread of the replica means."""
    values = np.linspace(-1.0, 1.0, R)
    frozen = np.repeat(values[:, None], T, axis=1)
    assert sampling.standard_error(sampling.replica_means(frozen)) == pytest.approx(
        values.std(ddof=1) / np.sqrt(R)
    )

    rng = np.random.default_rng(1)
    offsets = rng.standard_normal((R, 1))
    fast = np.repeat(offsets, T, axis=1) + 0.1
    current = np.repeat(rng.standard_normal((R, 1)), T, axis=1)
    assert sampling.z_score(fast, current, current) < 4.0


def test_divergence_is_judged_against_replica_shuffles():
    """Frozen chains from one distribution pass, though their frames make a large divergence; a shift fails."""
    rng = np.random.default_rng(2)
    edges = sampling.shared_edges([np.array([-4.0, 4.0])], 50)

    def frozen(shift=0.0):
        return np.repeat(rng.standard_normal((R, 1)) + shift, T, axis=1)

    divergence, p = sampling.permutation_test(
        frozen(), frozen(), frozen(), edges, permutations=200, rng=rng
    )
    assert divergence > 0.1
    assert p > 0.01

    _, p = sampling.permutation_test(
        frozen(shift=2.0), frozen(), frozen(), edges, permutations=200, rng=rng
    )
    assert p < 0.01


def test_a_chain_that_blows_up_raises():
    """Non-finite positions abort the run and name the replica."""
    x = torch.zeros(3, 4, 3)
    sampling.require_finite(x, 10)
    x[1, 2, 0] = float("inf")
    with pytest.raises(FloatingPointError, match=r"\[1\]"):
        sampling.require_finite(x, 10)


def test_observer_reads_geometry_and_kinetic_temperature():
    """A chain along x with every bead at speed 1 nm/ps has a known end-to-end distance and temperature."""
    topology = _topology(RESIDUES, CALLER_ORDER)
    n = topology.n_atoms
    masses = np.full(n, 2.0)
    x = np.zeros((2, n, 3))
    x[:, :, 0] = np.arange(n) * 0.1
    v = np.zeros((2, n, 3))
    v[:, :, 1] = 1.0
    observer = sampling.Observer(topology, masses)
    out = observer(x, v, np.array([1.0, 2.0]))

    ca = [a.index for a in topology.atoms if a.name == "CA"]
    assert out["end_to_end"] == pytest.approx(0.1 * (ca[-1] - ca[0]))
    assert out["temperature"] == pytest.approx(2.0 * n / (3 * n * R_KJMOL))
    assert out["phi"].shape == out["psi"].shape == (2, len(RESIDUES) - 1)
    assert out["energy"].tolist() == [1.0, 2.0]
