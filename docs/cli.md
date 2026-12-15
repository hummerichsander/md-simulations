# The md-sim command

## Running a simulation

```bash
md-sim run my-system.yaml --data-root /path/to/data
```

Every run writes the same files to `<data_root>/<output_subdir>/`, regardless of engine:

| file | what it is |
| --- | --- |
| `trajectory.dcd` | the production trajectory |
| `energies.csv`, `forces.npy` | per-frame potential energy and forces |
| `initial_structure.pdb` | first frame, written up front — use it as the topology for viewing the DCD |
| `final_structure.pdb` | last frame, and the restart point for a follow-up run |
| `simulation_summary.txt` | force field, ensemble, thermostat, timestep, simulated time |
| `run_facts.json` | the same run's `engine`, `temperature`, `n_constraints` and `n_particles` for programs (`null` when an engine cannot tell; a replica-exchange run holds the target temperature); prep reads it and parses the summary text only for older runs |

Data never lives in the package; a repo that runs simulations keeps it in its own git-ignored `data/`. The data root is set by
`--data-root`, `MD_DATA_ROOT`, the workspace descriptor or the config's `data_root`, in that order
of precedence; nothing defaults it, and a run with none of them exits with an error naming all four.
Trajectories are never committed.

Every `md-sim run` is also logged through a tracker: the config, the output directory, energies,
temperature and speed every `report_interval` steps, events and references to the output files. The
built-in `CsvTracker` writes `<output_dir>/tracking/<run>/` with `metrics.csv` and `run.json`. The
optional `tracking:` block of a config (`group`, `name`) names the run and its group; `md-sim config
schema` lists it, and the old `beamtime:` key is rejected. How the groups are laid out is up to the
repo running the campaign.

The tracker is chosen by `md-sim run --tracker NAME`, else by `tracker:` in `md-workspace.yaml`, else
`csv`; no workspace means `csv`. Any other name is an entry point of the `md_simulations.trackers`
group, and an unknown name exits 1 listing the installed trackers. A plugin that fails to import is the
same error. `md_simulations.tracking.select_tracker` makes this choice for `md-sim run` and
`md-sim-equilibrate-hbonds` alike (a `TrackerError`, which is a `ValueError`), and
`tracking.open_runs` opens the runs an engine logs to.

A tracker implements `md_simulations.tracking.Tracker` (`start`, `start_group`, `resume_group`), whose runs
implement `TrackedRun` (`log`, `event`, `artifact`, `finish`); both are stdlib only. `metrics.csv` has the
header `step,key,value` with one row per logged value, and `run.json` holds `id`, `name`, `group`, `tags`,
`config`, `status`, `started`, `finished`, `artifacts` and `events`. A REMD resume continues the runs whose ids
the checkpoint stores; `CsvTracker` starts a new run for an id it does not find. A plugin package registers its
class under the `md_simulations.trackers` entry point:

```toml
[project.entry-points."md_simulations.trackers"]
beamtime = "simulations_tracking.beamtime:BeamtimeTracker"  # the lab repo's plugin
```


## Commands

`md-sim` is one entry point: `md-sim run`, `md-sim check-job`, `md-sim mcp`, and the groups
`config`, `prep`, `analysis` and `sampling`. `md-sim <group>` lists a group's verbs and `md-sim --json` lists the whole
surface, so nothing has to be known in advance. `md-sim <group> <verb> ...` runs the standalone
script of the same name with its arguments untouched, so `md-sim prep cgschnet-priors --help` prints
exactly what `md-sim-cgschnet-priors --help` does; those `md-sim-*` commands stay installed.

`md-sim config` needs only the core install (no openmm) and lets you author and check a config
without reading its source or running anything:

| Command | What it does |
|---|---|
| `config schema [--engine E]` | JSON Schema of the config union (one `oneOf` branch per engine), or of one engine; under `--json` it is the envelope's `payload` |
| `config validate <cfg>` | exit 0, or exit 1 with every error as `{"loc", "msg", "type"}` |
| `config describe <cfg> [--data-root P]` | engine, system, resolved `output_dir`, each input path with an `exists` flag, tracking group and name, `total_time_ns`, `frame_spacing_ps`, `n_frames`; with no data root it still exits 0 and reports relative paths as not existing |
| `config ls` | the workspace's configs with engine, system and temperature; a config that fails to load is listed with its error |
| `config new --from <cfg> --set k=v -o <out> [--force]` | a validated copy with overrides; `k` may be dotted (`replica_exchange.n_replicas`), `v` is a YAML scalar, an unknown field is an error, and comments in the source are not kept |

`--json` is on every `md-sim` command (a script behind a group keeps its own options). It prints one
JSON object on stdout: `{"ok": true, ...}` on success and `{"ok": false, "error": {"type",
"message"}}` with a non-zero exit on failure (1 expected failure, 2 usage). Under
`md-sim run <config> --json` the run's own logging goes to stderr and the object is
`{"ok", "config", "data_root", "output_dir", "engine", "system", "steps"}`.

### `md-sim check-job`: verify a job script before submitting

The package does not generate job scripts, and configs carry no `slurm:` block: write the script
by hand (or have an agent write it) and check it here before it is submitted. A job script is a
property of a cluster and a campaign, so it lives in the repo that runs one.

`md-sim check-job <script.sh> [--data-root P] [--json]` reads the `#SBATCH` header and the
`md-sim run <config>` commands of a script and checks them against the workspace, the site profile
and the configs, one line per check: `directives` (a `#SBATCH` after the first command is ignored by
slurm), `config` (the path exists and validates), `inputs` (every path the config declares as an input, files and directories
alike, exists under the data root), `partition` (in the site's `partitions`), `gres` (a GPU is requested; `--require-gpu` fails the check if none is),
`output` (the `--output`/`--error` directory exists; slurm does not create it) and `venv` (the site's
`venv_activate` exists). It exits 0 unless a check failed, 1 if one did and 2 if the script or the
workspace cannot be read. A fact the script does not state statically (a config path in a shell
variable, a data root exported from `$PWD`) is reported `skipped`, never passed; a workspace without a
site, or a site with no `partitions`, skips the site checks. Relative paths resolve against the
workspace root, the submit directory. `--json` prints `{"ok", "checks": [{"name", "ok", "status",
"detail"}]}`, or the failure envelope above (exit 2) when the script or workspace cannot be read.

### `md-sim mcp`: the same surface for an agent

`md-sim mcp [--workspace P]` serves the config surface over MCP on stdio, so an agent in a
workspace can use it without a shell. It is listed by `md-sim --json` like any other command. It needs the `mcp` extra (`pip install 'md-simulations[mcp]'`),
which only the lab repo installs; without it `md-sim mcp` exits 1 and names the extra, and
`import md_simulations` never imports `mcp`. The workspace is found once at startup (`--workspace`,
else `$MD_WORKSPACE`, else upward from the cwd; none is exit 2) and every result carries it as
`"workspace"`.

| Tool | Same as | Arguments |
|---|---|---|
| `list_configs` | `config ls` | none |
| `describe_config` | `config describe` | `path`, optional `data_root` |
| `validate_config` | `config validate` | `path` |
| `config_schema` | `config schema` | optional `engine` |
| `new_config` | `config new` | `source`, `output`, optional `overrides` (`KEY=VALUE` list), `force` |
| `check_job` | `check-job` | `script`, optional `require_gpu` |

A result is the envelope the `--json` command prints plus `"workspace"`; a failure is
`{"ok": false, "error": {...}}` as a result, not a transport error. Relative config paths resolve
against `config_dir`, a relative script against the workspace root. `new_config` writes only a
`.yaml` file inside `config_dir` and never the workspace descriptor or `sites/`. The tool set is
read-and-author only: nothing starts a simulation or calls `sbatch`, and run state stays with the
tracker's own tools (Beamtime's MCP server, in the lab repo). The `simulations` repo installs a git-ignored
`.mcp.json` that starts both.


## Other tools

- **Umbrella sampling**, a specialised grid workflow with its own CLI:
  `md-sim-umbrella input.pdb --num-grid-points 36 --output-dir out`
  (each window's simulation comes from `BuiltSystem.simulation`; `--platform` picks the OpenMM platform)
- **Prep helpers** in `md_simulations.prep`: `extract_frames` (frames of a trajectory out as
  PDBs, i.e. starting structures for new runs: `md-sim-extract-frames --trajectory t.trr
  --topology top.pdb --frames 0 1 2 -o data/pdbs/start`), `martini_cg_map` (CG mapping matrix,
  needs the `martini` extra), `itp_bonds_to_pdb` (CONECT records from an ITP), and the `olives`
  script (vendored under `prep/_vendor/`, no CLI entry point). They need the `prep` extra
  (mdtraj, networkx), not the MD stack. The CGSchNet ones live in `md_simulations.cgschnet`
  (`map`, `embeddings`, `reexport`, `dataset`) and are covered in [engines.md](engines.md) and
  [potentials.md](potentials.md).

