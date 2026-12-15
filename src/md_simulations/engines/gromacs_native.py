import shutil
import subprocess
from pathlib import Path

from md_simulations.config import GromacsNativeConfig
from md_simulations.core.summary import write_gromacs_native_summary
from md_simulations.engines.base import Engine, run_config
from md_simulations.run_layout import RunLayout
from md_simulations.tracking import record_outputs


def _parse_mdp(path: Path) -> dict[str, str]:
    """Parse a GROMACS ``.mdp`` file into a lower-cased key/value dict, dropping ``;`` comments."""
    params: dict[str, str] = {}
    for line in path.read_text().splitlines():
        line = line.split(";", 1)[0].strip()
        if not line or "=" not in line:
            continue
        key, value = line.split("=", 1)
        params[key.strip().lower()] = value.strip()
    return params


class GromacsNativeEngine(Engine):
    """Native GROMACS MD via ``gmx grompp`` + ``gmx mdrun``; needs a ``gmx`` binary on PATH."""

    config: GromacsNativeConfig

    def _save_initial_frame(self, gro: Path, output_dir: Path) -> int | None:
        """Write the input GRO's starting frame to ``initial_structure.pdb`` with mdtraj (no ``gmx`` call).

        :return: The atom count, or None if the conversion failed."""
        import mdtraj as md

        try:
            frame = md.load(str(gro))
            initial = RunLayout(output_dir).initial
            frame.save_pdb(str(initial))
            self.logger.info(f"Saving initial structure → {initial}")
            return frame.n_atoms
        except Exception as e:
            self.logger.warning(f"Could not write initial_structure.pdb from {gro}: {e}")
            return None

    def _gmx(self, *cmd: str, cwd: Path) -> None:
        """Run a ``gmx`` subcommand, streaming output and raising on failure."""
        full = [self.config.gmx, *cmd]
        self.logger.info(f"$ {' '.join(full)}  (cwd={cwd})")
        subprocess.run(full, cwd=cwd, check=True)

    def run(self) -> Path:
        """Run grompp and mdrun as one tracked run."""
        cfg = self.config
        if shutil.which(cfg.gmx) is None:
            raise RuntimeError(
                f"GROMACS binary '{cfg.gmx}' not found on PATH. "
                "Load it first (e.g. `module load gromacs/...`)."
            )

        output_dir = cfg.output_dir(self.data_root)
        output_dir.mkdir(parents=True, exist_ok=True)
        with self.tracker.start(
            root=output_dir,
            group=cfg.tracking_group,
            name=cfg.tracking_name,
            tags=[cfg.engine],
            config=run_config(cfg, output_dir),
        ) as run:
            self.simulate(output_dir)
            layout = RunLayout(output_dir)
            gmx_outputs = ("md.xtc", "md.trr", "md.edr", "md.gro", "md.log")
            record_outputs(
                run, [output_dir / name for name in gmx_outputs] + [layout.initial, layout.summary]
            )
        return output_dir

    def simulate(self, output_dir: Path) -> None:
        """Preprocess and run the simulation with ``gmx``."""
        cfg = self.config
        gro = cfg.resolve(self.data_root, cfg.input_gro)
        top = cfg.resolve(self.data_root, cfg.top)
        mdp = cfg.resolve(self.data_root, cfg.mdp)
        tpr = output_dir / "topol.tpr"

        # Save the starting frame and a parameter summary up front, before the run.
        n_atoms = self._save_initial_frame(gro, output_dir)
        write_gromacs_native_summary(output_dir, cfg, _parse_mdp(mdp), n_atoms, self.logger)

        grompp = ["grompp", "-f", str(mdp), "-c", str(gro), "-p", str(top), "-o", str(tpr)]
        if cfg.index is not None:
            grompp += ["-n", str(cfg.resolve(self.data_root, cfg.index))]
        self.logger.info("Preprocessing with grompp...")
        self._gmx(*grompp, cwd=output_dir)

        self.logger.info(f"Running mdrun for up to {cfg.num_steps:,} steps (nsteps from mdp)...")
        mdrun = ["mdrun", "-s", str(tpr), "-deffnm", "md", *cfg.mdrun_extra]
        self._gmx(*mdrun, cwd=output_dir)

        self.logger.info("Simulation completed successfully!")
        self.logger.info(f"Output files: {output_dir}")
