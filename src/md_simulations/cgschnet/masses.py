"""The unit of the bead masses in a configurations file, and the mlcg time unit that follows from it.

mlcg fixes length and energy by the model but leaves one of mass and time free. Our datasets
(``cgschnet/priors.py``) store masses in amu, which makes mlcg's time unit sqrt(amu A^2 / energy),
48.89 fs for kcal/mol. The transferable checkpoint's configurations store them in the model's energy
unit times ps^2/A^2 (a carbon is 12 / 418.4 for kcal/mol), which makes it exactly 1 ps. Neither mlcg's
``AtomicData`` nor the files record which, so the config's ``masses_unit`` states it, and otherwise it
is read off the magnitudes: only one of the two readings may give plausible bead masses.

Stdlib only; masses are any array with ``min``/``max`` (torch or numpy)."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

from md_simulations.units import mlcg_mass_to_amu, mlcg_time_unit_ps

MassUnit = Literal["amu", "model"]

# Bead masses in amu that a CG model can carry: a hydrogen up to a bead of several residues.
# Beads past 1000 amu stored in model units can read as plausible amu, so such a model states its unit.
PLAUSIBLE_BEAD_AMU: tuple[float, float] = (0.5, 1000.0)


@dataclass(frozen=True)
class MassConvention:
    """How stored bead masses relate to amu and to mlcg's time unit.

    :param unit: ``"amu"``, or ``"model"`` for the model's energy unit times ps^2/A^2.
    :param energy_unit: The model's energy unit, ``"kcal/mol"`` or ``"kJ/mol"``."""

    unit: MassUnit
    energy_unit: str

    @classmethod
    def infer(
        cls, masses: Sequence[Any], energy_unit: str, declared: MassUnit | None = None
    ) -> "MassConvention":
        """The convention of *masses*: *declared* if given, else the one reading that is plausible.

        :param masses: The stored masses, one array per configuration.
        :param declared: The unit the config states (``masses_unit``); ``None`` infers it.
        :raises ValueError: If no masses are given, or the magnitudes fit both readings or neither."""
        if declared is not None:
            return cls(declared, energy_unit)
        if not masses or any(m is None for m in masses):
            raise ValueError(
                "the configurations carry no bead masses, which mlcg's Langevin needs."
            )
        lo = min(float(m.min()) for m in masses)
        hi = max(float(m.max()) for m in masses)
        low, high = PLAUSIBLE_BEAD_AMU
        fits = [
            convention
            for convention in (cls("amu", energy_unit), cls("model", energy_unit))
            if low <= lo * convention.amu_per_unit and hi * convention.amu_per_unit <= high
        ]
        if len(fits) == 1:
            return fits[0]
        verdict = "both" if fits else "neither of"
        raise ValueError(
            f"stored bead masses span {lo:.4g} to {hi:.4g}, which fit {verdict} amu and "
            f"{energy_unit} ps^2/A^2 (bead masses of {low:g} to {high:g} amu); state the unit "
            "with `masses_unit: amu` or `masses_unit: model` in the config."
        )

    @classmethod
    def of_checkpoint(cls, checkpoint: Any) -> "MassConvention":
        """The convention of a ``CGSchNetCheckpoint``'s configurations, honouring its config."""
        return cls.infer(
            [getattr(c, "masses", None) for c in checkpoint.configurations],
            checkpoint.energy_unit,
            checkpoint.config.masses_unit,
        )

    @property
    def amu_per_unit(self) -> float:
        """One stored mass unit in amu."""
        return 1.0 if self.unit == "amu" else mlcg_mass_to_amu(self.energy_unit)

    @property
    def mlcg_time_unit_ps(self) -> float:
        """mlcg's time unit in ps for these masses."""
        return mlcg_time_unit_ps(self.energy_unit, self.amu_per_unit)

    def to_amu(self, masses: Any) -> Any:
        """*masses* as stored, converted to amu."""
        return masses * self.amu_per_unit

    def mlcg_time_units(self, timestep: float, friction: float) -> tuple[float, float]:
        """Convert a timestep in ps and a friction in 1/ps to mlcg's time unit.

        :return: ``(dt, friction)`` in mlcg's units."""
        return timestep / self.mlcg_time_unit_ps, friction * self.mlcg_time_unit_ps

    def __str__(self) -> str:
        """The unit spelled out, e.g. ``kcal/mol ps^2/A^2``."""
        return "amu" if self.unit == "amu" else f"{self.energy_unit} ps^2/A^2"
