"""Where a run's files live: the one place that names them.

Every engine writes, and every reader finds, the same run directory. ``RunLayout`` holds its file
names and its replica folders, so no other module spells one out. Stdlib only, so numpy-only prep
code and the core config layer can import it."""

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

FORCES_FILE = "forces.npy"


@dataclass(frozen=True)
class RunLayout:
    """The files of one run directory.

    :param output_dir: The folder holding the files.
    :param suffix: Inserted before the extension of the per-replica files, e.g. ``_01`` for
        ``trajectory_01.dcd`` (a CGSchNet replica). ``summary``, ``facts`` and ``exchanges``
        never take it."""

    output_dir: Path
    suffix: str = ""

    @property
    def trajectory(self) -> Path:
        """The DCD trajectory."""
        return self.output_dir / f"trajectory{self.suffix}.dcd"

    @property
    def energies(self) -> Path:
        """The potential-energy CSV."""
        return self.output_dir / f"energies{self.suffix}.csv"

    @property
    def forces(self) -> Path:
        """The per-frame force array."""
        return self.output_dir / f"forces{self.suffix}.npy"

    @property
    def initial(self) -> Path:
        """The structure before the first step."""
        return self.output_dir / f"initial_structure{self.suffix}.pdb"

    @property
    def final(self) -> Path:
        """The structure after the last step."""
        return self.output_dir / f"final_structure{self.suffix}.pdb"

    @property
    def summary(self) -> Path:
        """The human-readable run summary."""
        return self.output_dir / "simulation_summary.txt"

    @property
    def facts(self) -> Path:
        """The machine-readable run facts."""
        return self.output_dir / "run_facts.json"

    @property
    def exchanges(self) -> Path:
        """The replica-exchange log."""
        return self.output_dir / "exchanges.csv"

    @property
    def checkpoint_dir(self) -> Path:
        """The folder of a replica-exchange checkpoint."""
        return self.output_dir / "checkpoint"

    def replica(self, k: int, names: list[str]) -> "RunLayout":
        """Layout of replica *k*: this one for the target (``k == 0``), else its own folder.

        :param names: The folder name of every replica."""
        if k == 0:
            return self
        return RunLayout(self.output_dir / names[k], self.suffix)

    def outputs(self, extra: Iterable[str] = ()) -> list[Path]:
        """The files an engine references from its tracked run, plus *extra* names in the folder."""
        files = [
            self.trajectory,
            self.energies,
            self.forces,
            self.initial,
            self.final,
            self.summary,
        ]
        return files + [self.output_dir / name for name in extra]
