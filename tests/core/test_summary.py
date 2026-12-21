import copy
from pathlib import Path

import openmm
import openmm.app as app
import openmm.unit as unit
import pytest

from md_simulations.config.base import AmberConfig, GromacsNativeConfig
from md_simulations.core.summary import write_gromacs_native_summary, write_simulation_summary
from md_simulations.core.system import BuiltSystem
from md_simulations.run_layout import RunLayout


def _read_sections(path: Path) -> dict[str, dict[str, str]]:
    """Parse a rendered summary back into ``{section: {key: value}}``."""
    sections: dict[str, dict[str, str]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("[") and line.endswith("]"):
            sections[line[1:-1]] = current = {}
        elif ":" in line and not line.startswith((" ", "=")):
            key, _, value = line.partition(":")
            current[key] = value.strip()
    return sections


@pytest.fixture
def config() -> AmberConfig:
    """An explicit-solvent AMBER config; the summary only reads its declared rows."""
    return AmberConfig(system="ala2", output_subdir="x", input_pdb="a.pdb")


def test_every_row_the_config_declares_is_written(
    simulation: app.Simulation, config: AmberConfig, tmp_path: Path
) -> None:
    """Each non-empty declared row is found again under its section and key."""
    path = write_simulation_summary(tmp_path, config, simulation)
    written = _read_sections(path)

    for section, rows in config.summary_sections().items():
        for key, value in rows:
            if value is not None:
                assert written[section][key] == value


def test_facts_are_read_back_from_the_built_system(
    simulation: app.Simulation, config: AmberConfig, tmp_path: Path
) -> None:
    """Particles, degrees of freedom, constraints, ensemble, box and nonbonded method come from the system."""
    written = _read_sections(write_simulation_summary(tmp_path, config, simulation))

    assert written["System"]["Particles"] == "50"
    assert written["System"]["Degrees of freedom"] == "147"
    assert written["System"]["Constraints"] == "0"
    assert written["System"]["Periodic"] == "yes"
    assert written["System"]["Initial box"] == "3 x 3 x 3 nm"
    assert written["Ensemble & integrator"]["Ensemble"] == "NVT"
    assert written["Nonbonded"]["Method"] == "CutoffPeriodic"
    assert "Frozen particles" not in written["System"]


def test_a_barostat_and_frozen_particles_are_reported(
    argon_system: BuiltSystem, config: AmberConfig, tmp_path: Path
) -> None:
    """A system with a Monte Carlo barostat is NPT, and massless particles are counted as frozen."""
    system = copy.deepcopy(argon_system.system)
    system.addForce(openmm.MonteCarloBarostat(1.0 * unit.bar, 300.0 * unit.kelvin))
    system.setParticleMass(0, 0.0)
    built = BuiltSystem(
        argon_system.topology, system, argon_system.positions, argon_system.box_vectors
    )
    simulation = built.simulation(300.0, friction=1.0, timestep=0.002, platform="Reference")

    written = _read_sections(write_simulation_summary(tmp_path, config, simulation))

    assert written["Ensemble & integrator"]["Ensemble"] == "NPT"
    assert written["Ensemble & integrator"]["Barostat"] == "Monte Carlo, 1.0 bar"
    assert written["System"]["Frozen particles"].startswith("1 ")


def test_run_facts_round_trip_through_the_run_layout(
    simulation: app.Simulation, config: AmberConfig, tmp_path: Path
) -> None:
    """``run_facts.json`` holds the engine, the config's temperature, the constraint and particle counts."""
    write_simulation_summary(tmp_path, config, simulation)

    assert RunLayout(tmp_path).read_facts() == {
        "engine": "amber",
        "temperature": config.temperature,
        "n_constraints": 0,
        "n_particles": 50,
    }

    write_simulation_summary(tmp_path, config, simulation, temperature=350.0)
    assert RunLayout(tmp_path).read_facts()["temperature"] == 350.0


def test_extra_sections_are_appended_and_empty_rows_dropped(
    simulation: app.Simulation, config: AmberConfig, tmp_path: Path
) -> None:
    """A caller's extra section follows the standard ones; a row valued ``None`` is not printed."""
    extra = {"Replica exchange": [("Replicas", "4"), ("Ladder", None)]}
    written = _read_sections(
        write_simulation_summary(tmp_path, config, simulation, extra_sections=extra)
    )

    assert written["Replica exchange"] == {"Replicas": "4"}
    assert list(written)[-1] == "Replica exchange"


def test_an_implicit_solvent_summary_has_no_water_rows(
    simulation: app.Simulation, tmp_path: Path
) -> None:
    """GB runs report the implicit solvent and leave out the water model and the padding."""
    config = AmberConfig(
        system="cln",
        output_subdir="x",
        input_pdb="a.pdb",
        implicit_solvent=True,
        forcefield=["amber14-all.xml", "implicit/gbn2.xml"],
    )
    system_rows = _read_sections(write_simulation_summary(tmp_path, config, simulation))["System"]

    assert system_rows["Implicit solvent"] == "yes (GB)"
    assert "Water model" not in system_rows
    assert "Solvent padding" not in system_rows


def test_the_native_gromacs_summary_reads_the_mdp_parameters(tmp_path: Path) -> None:
    """Rows come from the mdp keys, and the facts carry the reference temperature from ``ref-t``."""
    config = GromacsNativeConfig(
        system="water", output_subdir="x", input_gro="a.gro", top="a.top", mdp="a.mdp"
    )
    mdp = {"integrator": "md", "dt": "0.002", "nsteps": "500", "ref-t": "300"}
    path = write_gromacs_native_summary(tmp_path, config, mdp, n_atoms=1200)
    written = _read_sections(path)

    assert written["System"]["Atoms"] == "1,200"
    assert written["Ensemble & integrator"]["Integrator"] == "md"
    assert written["Ensemble & integrator"]["Timestep"] == "2 fs"
    assert written["Production"]["Steps"] == "500"
    assert RunLayout(tmp_path).read_facts() == {
        "engine": "gromacs_native",
        "temperature": 300.0,
        "n_constraints": None,
        "n_particles": 1200,
    }
