"""Pure bookkeeping of temperature replica exchange: ladder, swap criterion, statistics.

Nothing here touches OpenMM. Neighbours swap with probability
``min(1, exp((beta_i - beta_j) * (u_i - u_j)))``, which keeps detailed balance if velocities are
rescaled by ``sqrt(T_new / T_old)``. Even and odd pairs are attempted alternately."""

import math
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

Label = Literal["up", "down"] | None


def geometric_ladder(t_min: float, t_max: float, n: int) -> list[float]:
    """Build a geometric temperature ladder (roughly constant swap rate) of ``n >= 2`` temperatures.

    :return: The ladder, with exactly ``t_min`` and ``t_max`` as its ends."""
    if n < 2:
        raise ValueError("a ladder needs at least 2 temperatures")
    ladder = [t_min * (t_max / t_min) ** (k / (n - 1)) for k in range(n)]
    ladder[-1] = t_max
    return ladder


def swap_probability(beta_i: float, beta_j: float, u_i: float, u_j: float) -> float:
    """Metropolis probability of exchanging the configurations at two temperatures."""
    log_p = (beta_i - beta_j) * (u_i - u_j)
    # exp of a non-positive number cannot overflow, and underflows to 0.
    return 1.0 if log_p >= 0.0 else math.exp(log_p)


def attempted_pairs(parity: int, n: int) -> list[int]:
    """List the lower index ``k`` of every pair ``(k, k + 1)`` attempted at a parity (0 even, 1 odd)."""
    return list(range(parity, n - 1, 2))


def attempt_swaps(
    energies: list[float],
    betas: list[float],
    replica_at: list[int],
    parity: int,
    rng: np.random.Generator,
) -> tuple[list[int], list[int]]:
    """Attempt the neighbour swaps of one parity.

    One uniform number is drawn per attempted pair, so a seeded run consumes the same random
    stream whatever the energies are.

    :param energies: ``energies[k]`` is the potential energy of the configuration at temperature ``k``.
    :param replica_at: ``replica_at[k]`` is the replica currently at temperature ``k``.
    :return: The new ``replica_at`` and the accepted pairs, each by its lower index ``k``."""
    new_replica_at = list(replica_at)
    accepted = []
    for k in attempted_pairs(parity, len(betas)):
        p = swap_probability(betas[k], betas[k + 1], energies[k], energies[k + 1])
        if rng.random() < p:
            new_replica_at[k], new_replica_at[k + 1] = new_replica_at[k + 1], new_replica_at[k]
            accepted.append(k)
    return new_replica_at, accepted


@dataclass
class ExchangeStats:
    """Swap acceptance per neighbour pair and replica round trips.

    A round trip is a replica that touched the lowest temperature, then the highest, reaching the
    lowest again."""

    n: int
    attempts: list[int] = field(default_factory=list)
    accepted: list[int] = field(default_factory=list)
    labels: dict[int, Label] = field(default_factory=dict)
    round_trips: int = 0

    def __post_init__(self) -> None:
        if not self.attempts:
            self.attempts = [0] * (self.n - 1)
            self.accepted = [0] * (self.n - 1)

    def touch_ends(self, replica_at: list[int]) -> None:
        """Update labels and the round-trip count from the replicas at the two ends."""
        if self.labels.get(replica_at[-1]) == "up":
            self.labels[replica_at[-1]] = "down"
        lowest = replica_at[0]
        if self.labels.get(lowest) == "down":
            self.round_trips += 1
        self.labels[lowest] = "up"

    def record(self, parity: int, accepted: list[int], replica_at: list[int]) -> None:
        """Record one exchange attempt."""
        for k in attempted_pairs(parity, self.n):
            self.attempts[k] += 1
        for k in accepted:
            self.accepted[k] += 1
        self.touch_ends(replica_at)

    def acceptance(self, k: int) -> float:
        """Running acceptance of the pair ``(k, k + 1)``; 0 before any attempt."""
        return self.accepted[k] / self.attempts[k] if self.attempts[k] else 0.0

    def to_dict(self) -> dict:
        """Serialise to JSON-compatible types."""
        return {
            "n": self.n,
            "attempts": self.attempts,
            "accepted": self.accepted,
            "labels": {str(r): label for r, label in self.labels.items()},
            "round_trips": self.round_trips,
        }

    @classmethod
    def from_dict(cls, state: dict) -> "ExchangeStats":
        """Restore from :meth:`to_dict`."""
        return cls(
            n=state["n"],
            attempts=list(state["attempts"]),
            accepted=list(state["accepted"]),
            labels={int(r): label for r, label in state["labels"].items()},
            round_trips=state["round_trips"],
        )
