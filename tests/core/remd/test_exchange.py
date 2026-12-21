import math

import numpy as np
import pytest

from md_simulations.core.remd.exchange import (
    ExchangeStats,
    attempt_swaps,
    attempted_pairs,
    geometric_ladder,
    swap_probability,
)


def test_geometric_ladder_endpoints() -> None:
    """The ladder starts and ends exactly at the given temperatures with a constant ratio."""
    ladder = geometric_ladder(300.0, 500.0, 5)
    assert ladder[0] == 300.0 and ladder[-1] == 500.0
    ratios = [b / a for a, b in zip(ladder, ladder[1:])]
    assert ratios == pytest.approx([ratios[0]] * 4)


def test_parity_alternates_and_replica_at_stays_a_permutation() -> None:
    """Even and odd pairs are attempted in turn; every swap permutes the replicas."""
    betas = [1.0, 0.8, 0.6, 0.4, 0.2]
    assert attempted_pairs(0, 5) == [0, 2]
    assert attempted_pairs(1, 5) == [1, 3]

    # strictly falling energies: every attempted swap is downhill.
    energies = [4.0, 3.0, 2.0, 1.0, 0.0]
    rng = np.random.default_rng(0)
    replica_at, accepted = attempt_swaps(energies, betas, [0, 1, 2, 3, 4], 0, rng)
    assert (replica_at, accepted) == ([1, 0, 3, 2, 4], [0, 2])
    replica_at, accepted = attempt_swaps(energies, betas, replica_at, 1, rng)
    assert (replica_at, accepted) == ([1, 3, 0, 4, 2], [1, 3])

    rng = np.random.default_rng(1)
    replica_at, parity = list(range(5)), 0
    for _ in range(200):
        energies = list(rng.normal(size=5) * 3)
        replica_at, _ = attempt_swaps(energies, betas, replica_at, parity, rng)
        parity = 1 - parity
        assert sorted(replica_at) == list(range(5))


def test_swap_probability_hand_computed() -> None:
    """A swap that lowers the joint weight is accepted with exp((beta_i - beta_j)(u_i - u_j))."""
    # (2 - 1) * (1 - 3) = -2
    assert swap_probability(2.0, 1.0, 1.0, 3.0) == pytest.approx(math.exp(-2.0))


def test_downhill_swaps_always_accept_and_never_overflow() -> None:
    """The colder slot holding the higher energy swaps with certainty, however large the gap."""
    assert swap_probability(2.0, 1.0, 5.0, 3.0) == 1.0
    assert swap_probability(1.0, 0.0, 1e9, 0.0) == 1.0
    assert swap_probability(1.0, 0.0, 0.0, 1e9) == 0.0


def test_round_trips_on_a_scripted_sequence() -> None:
    """Only lowest, highest, lowest counts as a trip, and the stats survive a serialisation round trip."""
    stats = ExchangeStats(3)
    stats.touch_ends([0, 1, 2])
    for arrangement, trips in [
        ([1, 0, 2], 0),
        ([1, 2, 0], 0),  # replica 0 reaches the top coming from the bottom
        ([0, 2, 1], 1),  # ... and is back at the bottom
        ([1, 0, 2], 2),  # replica 1 sat at the bottom, went to the top, and is back
    ]:
        stats.touch_ends(arrangement)
        assert stats.round_trips == trips

    stats = ExchangeStats(3)
    stats.touch_ends([0, 1, 2])
    for arrangement in ([2, 1, 0], [0, 1, 2]):
        stats.touch_ends(arrangement)
    # replica 2 started on top: its trip to the bottom is half a trip. Replica 0 made a full one.
    assert stats.round_trips == 1
    assert ExchangeStats.from_dict(stats.to_dict()) == stats


def test_a_ladder_needs_two_temperatures() -> None:
    """A ladder of one temperature is refused."""
    with pytest.raises(ValueError, match="at least 2"):
        geometric_ladder(300.0, 500.0, 1)
