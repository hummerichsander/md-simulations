import logging
from datetime import datetime, timezone
from pathlib import Path

import openmm
import openmm.app as app
import openmm.unit as unit

from md_simulations.config.base import SimulationConfig, fmt_nm, fmt_time
from md_simulations.core.tracking import degrees_of_freedom

SUMMARY_FILENAME = "simulation_summary.txt"

_NONBONDED_METHODS = {
    0: "NoCutoff",
    1: "CutoffNonPeriodic",
    2: "CutoffPeriodic",
    3: "Ewald",
    4: "PME",
    5: "LJPME",
}


def _render(title: str, sections: dict[str, list[tuple[str, str]]]) -> str:
    """Render titled key/value sections into a fixed-width text block.

    :param title: Title shown in the header banner.
    :param sections: Mapping of section name to a list of (key, value) pairs.
    :return: The formatted summary text."""
    bar = "=" * 62
    lines = [bar, f" Simulation summary — {title}", bar]
    for section, rows in sections.items():
        rows = [(k, v) for k, v in rows if v is not None]
        if not rows:
            continue
        lines.append("")
        lines.append(f"[{section}]")
        width = max(len(k) for k, _ in rows)
        for k, v in rows:
            lines.append(f"{(k + ':').ljust(width + 2)}{v}")
    lines.append("")
    lines.append(bar)
    lines.append("")
    return "\n".join(lines)


def _now() -> str:
    """Return the current UTC time as an ISO-8601 string.

    :return: Timestamp like ``2026-07-15T13:20:00Z``."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _inspect_system(simulation: app.Simulation) -> dict:
    """Read ensemble/nonbonded facts back from a built OpenMM simulation.

    :param simulation: The simulation to introspect.
    :return: Dict of discovered facts (best-effort; missing keys omitted)."""
    system = simulation.system
    info: dict = {
        "n_particles": system.getNumParticles(),
        "n_constraints": system.getNumConstraints(),
        "n_frozen": sum(
            system.getParticleMass(i).value_in_unit(unit.dalton) == 0.0
            for i in range(system.getNumParticles())
        ),
        "dof": degrees_of_freedom(system),
    }

    barostat = None
    nonbonded = None
    for i in range(system.getNumForces()):
        force = system.getForce(i)
        if isinstance(force, (openmm.MonteCarloBarostat, openmm.MonteCarloAnisotropicBarostat)):
            barostat = force
        elif isinstance(force, openmm.NonbondedForce):
            nonbonded = force

    if barostat is not None:
        info["ensemble"] = "NPT"
        try:
            info["pressure_bar"] = barostat.getDefaultPressure().value_in_unit(unit.bar)
        except openmm.OpenMMException:  # a barostat the Context cannot report; the row says "?"
            pass
    else:
        info["ensemble"] = "NVT"

    if nonbonded is not None:
        info["nonbonded_method"] = _NONBONDED_METHODS.get(nonbonded.getNonbondedMethod())
        try:
            info["cutoff_nm"] = nonbonded.getCutoffDistance().value_in_unit(unit.nanometer)
        except openmm.OpenMMException:  # no cutoff set for this method; the row is omitted
            pass

    try:
        if system.usesPeriodicBoundaryConditions():
            box = simulation.context.getState().getPeriodicBoxVectors(asNumpy=True)
            box = box.value_in_unit(unit.nanometer)
            info["box_nm"] = (box[0][0], box[1][1], box[2][2])
    except openmm.OpenMMException:  # the Context cannot report a box; the row is omitted
        pass

    return info


def write_simulation_summary(
    output_dir: Path,
    config: SimulationConfig,
    simulation: app.Simulation,
    logger: logging.Logger | None = None,
    extra_sections: dict[str, list[tuple[str, str | None]]] | None = None,
) -> Path:
    """Write a concise, publication-oriented parameter summary for an OpenMM run.

    Combines the declared config with facts read back from the built system
    (particle count, ensemble, nonbonded method, box). Written early in the run
    so it is available as soon as the job starts.

    :param output_dir: Run output directory.
    :param config: The engine-specific config model.
    :param simulation: The built simulation (positions/box already set).
    :param logger: Optional logger for a confirmation message.
    :param extra_sections: Further titled key/value sections appended after the standard ones.
    :return: Path to the written summary file."""
    _log = logger or logging.getLogger(__name__)
    info = _inspect_system(simulation)
    declared = config.summary_sections()

    box = info.get("box_nm")
    box_str = f"{box[0]:.3g} x {box[1]:.3g} x {box[2]:.3g} nm" if box else None
    ensemble = info.get("ensemble", "NVT")

    sections: dict[str, list[tuple[str, str | None]]] = {
        "Provenance": [
            ("Generated", _now()),
            ("Software", f"OpenMM {openmm.version.version}"),
            *declared["Provenance"],
        ],
        "System": [
            *declared["System"],
            ("Particles", f"{info['n_particles']:,}"),
            (
                "Frozen particles",
                f"{info['n_frozen']:,} (mass 0; the run samples the conditional of the rest)"
                if info["n_frozen"]
                else None,
            ),
            ("Degrees of freedom", f"{info['dof']:,}"),
            ("Constraints", f"{info['n_constraints']:,}"),
            ("Periodic", "yes" if box else "no"),
            ("Initial box", box_str),
        ],
        "Ensemble & integrator": [
            ("Ensemble", ensemble),
            *declared["Ensemble & integrator"],
            (
                "Barostat",
                f"Monte Carlo, {info.get('pressure_bar', '?')} bar" if ensemble == "NPT" else None,
            ),
        ],
        "Nonbonded": [
            ("Method", info.get("nonbonded_method")),
            ("Cutoff", fmt_nm(info.get("cutoff_nm"))),
            *declared["Nonbonded"],
        ],
        "Production": declared["Production"],
    }

    sections |= extra_sections or {}

    path = output_dir / SUMMARY_FILENAME
    path.write_text(_render(f"{config.system} ({config.engine})", sections), encoding="utf-8")
    _log.info(f"Wrote simulation summary → {path}")
    return path


def write_gromacs_native_summary(
    output_dir: Path,
    config,
    mdp_params: dict[str, str],
    n_atoms: int | None,
    logger: logging.Logger | None = None,
) -> Path:
    """Write a parameter summary for a native GROMACS run.

    Pulls run parameters from the parsed ``.mdp`` file rather than an OpenMM
    system, since GROMACS owns the integration.

    :param output_dir: Run output directory.
    :param config: The gromacs_native config model.
    :param mdp_params: Parsed mdp key/value pairs (lower-cased keys).
    :param n_atoms: Atom count of the input structure, if known.
    :param logger: Optional logger for a confirmation message.
    :return: Path to the written summary file."""
    _log = logger or logging.getLogger(__name__)

    def mdp(*keys: str) -> str | None:
        for k in keys:
            if k in mdp_params:
                return mdp_params[k]
        return None

    dt = mdp("dt")
    nsteps = mdp("nsteps")
    total_ns = None
    if dt and nsteps:
        try:
            total_ns = float(dt) * float(nsteps) / 1000.0
        except ValueError:
            pass

    sections: dict[str, list[tuple[str, str]]] = {
        "Provenance": [
            ("Generated", _now()),
            ("Software", f"GROMACS (external: {config.gmx})"),
            ("Engine", config.engine),
            ("System", config.system),
        ],
        "System": [
            ("Coordinates", config.input_gro),
            ("Topology", config.top),
            ("MDP", config.mdp),
            ("Atoms", f"{n_atoms:,}" if n_atoms is not None else None),
        ],
        "Ensemble & integrator": [
            ("Integrator", mdp("integrator")),
            ("Timestep", f"{float(dt) * 1000:.4g} fs" if dt else None),
            ("Thermostat", mdp("tcoupl")),
            ("Temperature", mdp("ref-t", "ref_t")),
            ("Barostat", mdp("pcoupl")),
            ("Pressure", mdp("ref-p", "ref_p")),
            ("Constraints", mdp("constraints")),
        ],
        "Nonbonded": [
            ("Cutoff scheme", mdp("cutoff-scheme", "cutoff_scheme")),
            ("Coulomb", mdp("coulombtype")),
            ("rcoulomb", mdp("rcoulomb")),
            ("rvdw", mdp("rvdw")),
        ],
        "Production": [
            ("Steps", f"{int(nsteps):,}" if nsteps and nsteps.isdigit() else nsteps),
            ("Simulated time", fmt_time(total_ns) if total_ns is not None else None),
            ("Extra mdrun flags", " ".join(config.mdrun_extra) or None),
            ("Outputs", "md.xtc/trr, md.edr, md.log, initial_structure.pdb"),
        ],
    }

    path = output_dir / SUMMARY_FILENAME
    path.write_text(_render(f"{config.system} ({config.engine})", sections), encoding="utf-8")
    _log.info(f"Wrote simulation summary → {path}")
    return path
