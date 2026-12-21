import math
from pathlib import Path
from typing import Annotated, Any, ClassVar, Literal

from pydantic import BaseModel, Field, model_validator

from md_simulations.run_layout import RunLayout


class TrackingConfig(BaseModel):
    """Where a simulation is logged by the tracker."""

    # The group the run goes into; the system by default, a replica set below it otherwise.
    group: str | None = None
    name: str | None = None


def _multiples(*values: int) -> bool:
    """Whether the smaller of each pair of *values* divides the larger."""
    return all(max(a, b) % min(a, b) == 0 for a in values for b in values)


class ReplicaExchangeConfig(BaseModel):
    """Temperature replica exchange (T-REMD) with the target temperature at the bottom.

    The ladder is either ``temperatures`` or built geometrically from ``temperature`` up to ``t_max``
    with ``n_replicas`` rungs. The parent's ``output_freq`` applies to the target temperature; the
    others write as set by ``other_output``."""

    temperatures: list[float] | None = None
    t_max: float | None = None
    n_replicas: int | None = None
    # Steps between exchange attempts.
    exchange_interval: int = Field(gt=0)
    other_output: Literal["none", "energies", "full"] = "energies"
    # Defaults to the parent's output_freq.
    other_output_freq: int | None = Field(default=None, gt=0)
    # Seeds the exchange RNG; the integrators are seeded seed + 1 + replica index.
    seed: int | None = None
    checkpoint_interval: int | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def _check(self) -> "ReplicaExchangeConfig":
        """Require exactly one ladder form, a sane ladder and a checkpoint interval on the grid."""
        geometric = (self.t_max, self.n_replicas)
        if self.temperatures is not None:
            if any(v is not None for v in geometric):
                raise ValueError("give either `temperatures` or `t_max` + `n_replicas`, not both")
            if len(self.temperatures) < 2:
                raise ValueError("replica exchange needs at least 2 temperatures")
            if any(a >= b for a, b in zip(self.temperatures, self.temperatures[1:])):
                raise ValueError("`temperatures` must be strictly ascending")
        else:
            if any(v is None for v in geometric):
                raise ValueError("give either `temperatures` or both `t_max` and `n_replicas`")
            if self.n_replicas < 2:  # type: ignore[operator]
                raise ValueError("replica exchange needs at least 2 replicas")
        if self.checkpoint_interval and self.checkpoint_interval % self.exchange_interval:
            raise ValueError("`checkpoint_interval` must be a multiple of `exchange_interval`")
        return self


class FrozenAtomsConfig(BaseModel):
    """Atoms held immobile during dynamics, so the run samples the conditional of the rest.

    Frozen by setting their mass to zero, which removes them from the equations of motion exactly
    (a stiff restraint leaves a thermal smear). OpenMM refuses a constraint on a massless particle, so
    a build whose constraints touch a frozen atom is rejected at freeze time (for a frozen all-atom
    backbone that means ``constraints: none`` and a small timestep). Give exactly one of ``names`` or
    ``indices``."""

    # Atom names to freeze, matched against the *built* topology, e.g. ["N", "CA", "CB", "C", "O"].
    names: list[str] | None = None
    # Zero-based atom indices into the built topology.
    indices: list[int] | None = None
    # Guards a name selection against a topology that is not the one it was written for.
    expect_count: int | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def _check(self) -> "FrozenAtomsConfig":
        """Check that exactly one selection form is given."""
        if (self.names is None) == (self.indices is None):
            raise ValueError("give exactly one of `names` or `indices`")
        if self.names is not None and not self.names:
            raise ValueError("`names` must not be empty")
        if self.indices is not None:
            if not self.indices:
                raise ValueError("`indices` must not be empty")
            if min(self.indices) < 0:
                raise ValueError("`indices` must be non-negative")
            if len(set(self.indices)) != len(self.indices):
                raise ValueError("`indices` must not repeat")
        return self


def fmt_nm(value: float | None) -> str | None:
    """Format an optional length in nanometres for a run summary."""
    return None if value is None else f"{value} nm"


def fmt_time(ns: float) -> str:
    """Format a duration given in nanoseconds for a run summary (ps, ns, or ns and µs)."""
    if ns >= 1000:
        return f"{ns:.4g} ns ({ns / 1000:.4g} µs)"
    if ns >= 1:
        return f"{ns:.4g} ns"
    return f"{ns * 1000:.4g} ps"


class _Common(BaseModel):
    """Fields shared by every engine configuration."""

    system: str
    output_subdir: str
    data_root: str | None = None

    num_steps: int = 10_000_000
    output_freq: int = 1_000
    report_interval: int = 100
    temperature: float = 300.0
    friction: float = 1.0
    timestep: float = 0.002
    integrator: Literal["langevin", "langevin_middle"] = "langevin"
    minimize_energy: bool = True
    # Atoms to hold immobile; the run then samples the conditional distribution of the others.
    frozen_atoms: FrozenAtomsConfig | None = None
    # forces.npy is the force-matching training data; runs that are not producing it can skip it.
    write_forces: bool = True
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"

    replica_exchange: ReplicaExchangeConfig | None = None

    tracking: TrackingConfig = Field(default_factory=TrackingConfig)

    # Engines that drive their own integration cannot run through the OpenMM replica-exchange driver.
    supports_replica_exchange: ClassVar[bool] = True

    @model_validator(mode="before")
    @classmethod
    def _reject_beamtime_block(cls, data: Any) -> Any:
        """Reject the old ``beamtime:`` block, which the models would otherwise ignore."""
        if isinstance(data, dict) and "beamtime" in data:
            raise ValueError("the beamtime: block is now tracking:")
        return data

    @model_validator(mode="after")
    def _check_replica_exchange(self) -> "_Common":
        """Check the replica-exchange block against the temperature, step counts and engine."""
        rex = self.replica_exchange
        if rex is None:
            return self
        if not self.supports_replica_exchange:
            raise ValueError(f"replica_exchange is not supported by the {self.engine} engine")  # type: ignore[attr-defined]
        if rex.temperatures is not None:
            if not math.isclose(rex.temperatures[0], self.temperature):
                raise ValueError(
                    f"the lowest replica_exchange temperature ({rex.temperatures[0]}) must equal "
                    f"`temperature` ({self.temperature})"
                )
        elif rex.t_max <= self.temperature:  # type: ignore[operator]
            raise ValueError(f"`t_max` must exceed `temperature` ({self.temperature})")
        freqs = [self.output_freq, rex.exchange_interval]
        if rex.other_output != "none":
            freqs.append(rex.other_output_freq or self.output_freq)
        if not _multiples(*freqs):
            raise ValueError(
                "`exchange_interval`, `output_freq` and `other_output_freq` must be multiples of "
                f"one another, got {freqs}"
            )
        if self.num_steps % rex.exchange_interval:
            raise ValueError("`num_steps` must be a multiple of `exchange_interval`")
        return self

    @property
    def tracking_group(self) -> str:
        """The tracking group of the run: ``tracking.group``, else the system."""
        return self.tracking.group or self.system

    @property
    def tracking_name(self) -> str:
        """The tracking run name: ``tracking.name``, else the last part of ``output_subdir``."""
        return self.tracking.name or Path(self.output_subdir).name

    def resolve(self, data_root: Path | None, path: str) -> Path:
        """Resolve *path* against *data_root* (absolute paths pass through).

        :param data_root: ``None`` when no root was given (scoring a caller's topology).
        :raises ValueError: If *path* is relative and there is no data root."""
        p = Path(path)
        if p.is_absolute():
            return p
        if data_root is None:
            raise ValueError(
                f"No data root to resolve {path!r} against: pass data_root, set MD_DATA_ROOT, "
                "set data_root in md-workspace.yaml or in the config, or give an absolute path."
            )
        return data_root / p

    def input_paths(self) -> dict[str, tuple[str, Literal["file", "dir"]]]:
        """Return the input paths this config sets, as ``{field: (value, "file" | "dir")}``.

        A field is an input when its ``json_schema_extra`` carries ``{"input": "file" | "dir"}``; unset
        optional ones are left out."""
        found: dict[str, tuple[str, Literal["file", "dir"]]] = {}
        for name, info in type(self).model_fields.items():
            extra = info.json_schema_extra
            kind = extra.get("input") if isinstance(extra, dict) else None
            value = getattr(self, name, None)
            if kind in ("file", "dir") and value:
                found[name] = (value, kind)
        return found

    def output_dir(self, data_root: Path) -> Path:
        """Return the output directory ``<data_root>/<output_subdir>``."""
        return self.resolve(data_root, self.output_subdir)

    def summary_sections(self) -> dict[str, list[tuple[str, str | None]]]:
        """Return the run-summary rows this config declares, by section.

        Rows with a ``None`` value are dropped when rendered; facts read back from the built system are
        added by :func:`md_simulations.core.summary.write_simulation_summary`."""
        integrator = "LangevinMiddle" if self.integrator == "langevin_middle" else "Langevin"
        total_ns = self.num_steps * self.timestep / 1000.0
        frames = self.num_steps // self.output_freq if self.output_freq else 0
        frame_ps = self.output_freq * self.timestep
        layout = RunLayout(Path())
        outputs = [layout.trajectory.name, layout.energies.name]
        if self.write_forces:
            outputs.append(layout.forces.name)
        outputs += [layout.initial.name, layout.final.name]
        return {
            "Provenance": [("Engine", self.engine), ("System", self.system)],  # type: ignore[attr-defined]
            "System": [],
            "Ensemble & integrator": [
                ("Integrator", f"{integrator} (Langevin thermostat)"),
                ("Temperature", f"{self.temperature} K"),
                ("Friction", f"{self.friction} ps^-1"),
                ("Timestep", f"{self.timestep * 1000:.4g} fs"),
            ],
            "Nonbonded": [],
            "Production": [
                ("Steps", f"{self.num_steps:,}"),
                ("Simulated time", fmt_time(total_ns)),
                ("Output interval", f"{self.output_freq:,} steps ({frame_ps:.4g} ps)"),
                ("Trajectory frames", f"{frames:,}"),
                ("Outputs", ", ".join(outputs)),
            ],
        }


class AmberConfig(_Common):
    """All-atom AMBER simulation, explicit solvent (PME) or implicit GB."""

    engine: Literal["amber"] = "amber"
    input_pdb: str = Field(..., json_schema_extra={"input": "file"})
    forcefield: list[str] = Field(
        default_factory=lambda: ["amber14-all.xml", "amber14/tip3pfb.xml"]
    )
    ph: float = 7.0
    padding: float = 1.0
    water_model: str = "tip3p"
    nonbonded_cutoff: float = 1.0
    implicit_solvent: bool = False
    salt_conc: float = 0.0
    # "hbonds" is what every trajectory in this repo was produced with, and a 2 fs timestep needs
    # it. Set "none" only to build a *scoring* potential: OpenMM deletes the harmonic bond term of
    # every constrained bond, so under "hbonds" the energy is nearly independent of the X-H bond
    # lengths, and reweighting a generative model against it charges the model for coordinates the
    # target has no opinion about. An unconstrained system needs a ~0.5 fs timestep to integrate.
    constraints: Literal["hbonds", "allbonds", "none"] = "hbonds"

    def summary_sections(self) -> dict[str, list[tuple[str, str | None]]]:
        """Add the input, force field and solvent rows; implicit solvent drops water and padding."""
        sections = super().summary_sections()
        explicit = not self.implicit_solvent
        sections["System"] = [
            ("Input", self.input_pdb),
            ("Force field", ", ".join(self.forcefield) or None),
            ("Water model", self.water_model if explicit else None),
            ("Solvent padding", fmt_nm(self.padding) if explicit else None),
            ("Implicit solvent", None if explicit else "yes (GB)"),
            ("Salt concentration", f"{self.salt_conc} mol/L" if self.salt_conc else None),
        ]
        return sections


class PureLiquidConfig(_Common):
    """NPT simulation of a pre-built, fully periodic box (no solvation)."""

    engine: Literal["pure_liquid"] = "pure_liquid"
    input_pdb: str = Field(..., json_schema_extra={"input": "file"})
    forcefield: list[str] = Field(default_factory=lambda: ["charmm36.xml", "charmm36/water.xml"])
    pressure: float = 1.0

    def summary_sections(self) -> dict[str, list[tuple[str, str | None]]]:
        """Add the input and force field rows."""
        sections = super().summary_sections()
        sections["System"] = [
            ("Input", self.input_pdb),
            ("Force field", ", ".join(self.forcefield) or None),
        ]
        return sections


class MartiniConfig(_Common):
    """MARTINI3 coarse-grained simulation from GROMACS GRO/TOP inputs."""

    engine: Literal["martini"] = "martini"
    input_gro: str = Field(..., json_schema_extra={"input": "file"})
    top: str = Field(..., json_schema_extra={"input": "file"})
    include_dir: str = Field(".", json_schema_extra={"input": "dir"})
    cutoff: float = 1.1
    pressure: float | None = None
    timestep: float = 0.020
    friction: float = 1.0

    def summary_sections(self) -> dict[str, list[tuple[str, str | None]]]:
        """Add the coordinate and topology rows."""
        sections = super().summary_sections()
        sections["System"] = [("Input", self.input_gro), ("Topology", self.top)]
        return sections


class GromacsInputConfig(_Common):
    """OpenMM run directly from GROMACS-format inputs (e.g. FreeSolv)."""

    engine: Literal["gromacs_input"] = "gromacs_input"
    input_gro: str = Field(..., json_schema_extra={"input": "file"})
    input_top: str = Field(..., json_schema_extra={"input": "file"})
    nonbonded_cutoff: float = 1.0
    switch_distance: float = 0.9
    ewald_error_tolerance: float = 1.0e-6
    use_barostat: bool = False
    pressure: float = 1.01325
    barostat_interval: int = 25
    initialize_velocities: bool = False
    temperature: float = 298.15
    integrator: Literal["langevin", "langevin_middle"] = "langevin_middle"

    def summary_sections(self) -> dict[str, list[tuple[str, str | None]]]:
        """Add the coordinate and topology rows and the switch distance."""
        sections = super().summary_sections()
        sections["System"] = [("Input", self.input_gro), ("Topology", self.input_top)]
        sections["Nonbonded"] = [("Switch distance", fmt_nm(self.switch_distance))]
        return sections


class AwsemConfig(_Common):
    """OpenAWSEM coarse-grained simulation (requires the ``awsem`` extra)."""

    engine: Literal["awsem"] = "awsem"
    input_pdb: str = Field(..., json_schema_extra={"input": "file"})
    prepare: bool = False
    cis_proline: bool = False
    chains: str = "A"
    parameters_dir: str | None = Field(None, json_schema_extra={"input": "dir"})
    k_awsem: float = 1.0

    use_contact: bool = True
    use_burial: bool = True
    use_rama: bool = True
    use_beta: bool = True
    use_helical: bool = False
    use_electrostatics: bool = True
    k_contact: float = 4.184
    k_beta: float = 4.184

    use_associative_memory: bool = False
    memory_pdbs: list[str] = Field(default_factory=list)
    memory_chains: list[str] = Field(default_factory=list)
    memory_weights: list[float] = Field(default_factory=list)
    memory_target_starts: list[int] = Field(default_factory=list)
    memory_fragment_starts: list[int] = Field(default_factory=list)
    memory_lengths: list[int] = Field(default_factory=list)
    k_am: float = 0.8368
    am_min_seq_sep: int = 2
    am_max_seq_sep: int = 9
    am_well_width: float = 0.1

    def summary_sections(self) -> dict[str, list[tuple[str, str | None]]]:
        """Add the input row."""
        sections = super().summary_sections()
        sections["System"] = [("Input", self.input_pdb)]
        return sections


class CGSchNetConfig(_Common):
    """ML coarse-grained (CGSchNet / Clementi-group mlcg) simulation; requires the ``cgschnet`` extra.

    - ``model_file``: a re-exported model+prior (see ``md-sim-cgschnet-reexport``).
    - ``configurations_file``: an mlcg configurations ``.pt`` (a ``List[AtomicData]`` with initial
      positions, atom types, masses and prior neighbor lists).
    - ``input_pdb``: a CG PDB (one atom per bead), used only as the output topology; a generic bead
      topology is synthesized if it does not match the bead count."""

    engine: Literal["cgschnet"] = "cgschnet"
    supports_replica_exchange: ClassVar[bool] = False
    input_pdb: str = Field(..., json_schema_extra={"input": "file"})
    model_file: str = Field(..., json_schema_extra={"input": "file"})
    configurations_file: str = Field(..., json_schema_extra={"input": "file"})

    device: str = "cuda"
    dtype: Literal["float32", "float64"] = "float32"
    model_energy_unit: Literal["kcal/mol", "kJ/mol"] = "kcal/mol"
    # Unit of the masses in `configurations_file`: amu, or the model's energy unit times ps^2/A^2
    # ("model"). They fix mlcg's time unit; None reads it off their magnitude (cgschnet/masses.py).
    masses_unit: Literal["amu", "model"] | None = None
    # Starting index into the configurations list for the first replica.
    replica: int = 0
    # Number of replicas to propagate in parallel (batched in one forward each
    # step — the main throughput lever, since a single CG molecule badly
    # underuses the GPU). Starting structures are taken from the configurations
    # list (tiled if ``n_replicas`` exceeds its length). Each replica is written
    # to its own trajectory/energies/forces files when > 1.
    n_replicas: int = 1

    # NN potentials are started from a valid CG frame and run directly.
    minimize_energy: bool = False
    # mlcg's fused kernels and a CUDA graph of the force evaluation (`optimize` of its
    # `LangevinSimulation`). None is automatic: on where it can run (CUDA, float32), else the
    # plain model. True requires it, False keeps the plain model.
    cuda_graph: bool | None = None

    @model_validator(mode="after")
    def _check_cuda_graph(self) -> "CGSchNetConfig":
        """Require float32 on a CUDA device when ``cuda_graph`` is true."""
        if self.cuda_graph and (self.dtype != "float32" or not self.device.startswith("cuda")):
            raise ValueError("`cuda_graph: true` needs `dtype: float32` and a `cuda` device")
        return self

    def summary_sections(self) -> dict[str, list[tuple[str, str | None]]]:
        """Add the input, masses-unit and CUDA graph rows."""
        sections = super().summary_sections()
        sections["System"] = [
            ("Input", self.input_pdb),
            ("Masses unit", self.masses_unit or "inferred from the configurations"),
        ]
        sections["Ensemble & integrator"].append(
            ("CUDA graph", {None: "automatic", True: "on", False: "off"}[self.cuda_graph])
        )
        return sections


class GromacsNativeConfig(_Common):
    """Native GROMACS run via ``gmx grompp`` + ``gmx mdrun`` (``gromacs`` extra)."""

    engine: Literal["gromacs_native"] = "gromacs_native"
    supports_replica_exchange: ClassVar[bool] = False
    input_gro: str = Field(..., json_schema_extra={"input": "file"})
    top: str = Field(..., json_schema_extra={"input": "file"})
    mdp: str = Field(..., json_schema_extra={"input": "file"})
    index: str | None = Field(None, json_schema_extra={"input": "file"})
    gmx: str = "gmx"
    mdrun_extra: list[str] = Field(default_factory=list)


SimulationConfig = Annotated[
    AmberConfig
    | PureLiquidConfig
    | MartiniConfig
    | GromacsInputConfig
    | AwsemConfig
    | CGSchNetConfig
    | GromacsNativeConfig,
    Field(discriminator="engine"),
]
