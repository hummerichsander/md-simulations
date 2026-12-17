"""Forces that change the dynamics but contribute no potential energy, so they compile to no term."""

from typing import Any

from torch import Tensor

from md_simulations.torch_potentials.native.batch import Batch, CollatedTerm
from md_simulations.torch_potentials.native.spec import TermSpec

FORCE_CLASSES: tuple[str, ...] = (
    "CMMotionRemover",
    "MonteCarloBarostat",
    "MonteCarloAnisotropicBarostat",
    "AndersenThermostat",
)


def from_force(force: Any, system: Any) -> list[TermSpec]:
    """Compile nothing: these forces have no energy."""
    return []


def energy(pos: Tensor, term: CollatedTerm, batch: Batch) -> Tensor:
    """Zero energy per sample (never called, since ``from_force`` makes no term)."""
    return pos.new_zeros(batch.size)
