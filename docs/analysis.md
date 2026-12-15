# Analysis, sampling and workspaces

## Analysis

Needs `uv sync --extra analysis`.

**TICA** — featurise a trajectory (Cα distances, backbone torsions) and fit a time-lagged
independent component model:

```bash
md-sim-tica --pdb data/cln/AWSEM_330K/final_structure.pdb \
    --frames data/cln/AWSEM_330K/trajectory.dcd \
    --features ca_distances --lags 1000 --dim 2 -o out --prefix cln --plot
```

You get `<prefix>_model.pkl`, the `<prefix>_projection.npy` TIC coordinates, and with
`--plot` a free-energy surface. Reuse the pickled model via `--tica-model` to project a
second trajectory into the same space — that's how you compare a CG run against its
all-atom reference. Passing several `--lags` fits one model per lag and puts the surfaces
side by side in one PDF.

**Collective variables** — RMSD to native, fraction of native contacts, radius of gyration,
end-to-end distance:

```bash
md-sim-cvs --pdb data/cln/AWSEM_330K/final_structure.pdb \
    --frames data/cln/AWSEM_330K/trajectory.dcd \
    --cvs native_contacts rmsd rg -o out --prefix cln --plot
```

CVs land in `<prefix>_cvs.npz`. Two CVs give one free-energy surface; more gives every
pairwise projection as its own panel. `rmsd` and `native_contacts` need a reference
(`--native`, defaulting to `--pdb`), and `--q-cutoff` / `--q-min-seq-sep` tune the contact
definition.


## Conditional sampling (frozen atoms)

`frozen_atoms:` holds a subset of the atoms immobile, so the run samples the Boltzmann
distribution of the others *conditioned* on the frozen coordinates — sidechains at a fixed
backbone, say. Select by atom name (matched against the built topology, so hydrogens added at
build time are covered) or by index, and set `expect_count` to fail fast when the selection
resolves against a topology it was not written for:

```yaml
constraints: none
timestep: 0.0005
frozen_atoms:
  names: [N, CA, CB, C, O]
  expect_count: 47
```

Freezing is by zero mass, which drops those atoms from the equations of motion exactly; a stiff
positional restraint would instead leave a thermal smear of width `sqrt(kT/k)` on the very
coordinates the conditional is defined by, and would add its energy to `forces.npy`.

The catch is constraints: OpenMM refuses, at context creation, any constraint involving a massless
particle, because SHAKE/CCMA split the correction between two mobile partners in proportion to
inverse mass and a frozen partner can absorb none of it. Any frozen heavy atom bearing a hydrogen
therefore forces `constraints: none`, hence explicit X–H stretches (~11 fs period) and a ~0.5 fs
timestep. The build-time check names the offending bond rather than letting the job fail on the
GPU. The dof count, the reported temperature and `simulation_summary.txt` all account for the
frozen atoms, and the centre-of-mass motion remover is dropped along with them.

Comparing such a run against an ensemble produced with `constraints: hbonds` means crossing a
convention: flexible dynamics and the resampler's independent-harmonic draw are *not* the same
density (the chignolin fiber pilot measured a 3 % narrower X–H width under flexible dynamics).
Put the reference in the unconstrained convention first — see the next section.


## Repairing constrained bonds

A trajectory run with `constraints: hbonds` has every X–H bond pinned at exactly its equilibrium
length, so those coordinates carry no thermal variance — measured std 0.40 pm, against an XTC
quantization floor of 0.41. Anything that reweights a generative model against the all-atom
potential then pays `d / 2` nats² of log-weight variance (8.1 nats for trp-cage's 136 bonds) for
coordinates the model generates and the constrained Hamiltonian does not score at all. Two tools
repair that, both taking the bond set from the *constrained twin* of the config they are given —
so neither assumes "the hydrogens", and `--constrained-as allbonds` works the same way.

| | `md-sim-resample-hbonds` | `md-sim-equilibrate-hbonds` |
| --- | --- | --- |
| what it does | draws each length from `N(r0, sqrt(kT/k))` and slides the H along its own bond axis | integrates the free ends in the unconstrained potential, every other atom frozen at zero mass |
| distribution | the bond treated as an isolated harmonic oscillator | the true conditional `p(x_H \| x_heavy)`, angles and nonbonded terms included |
| cost | seconds for a whole trajectory, one numpy call | hours; a sharded array job |
| leaves alone | every other coordinate, exactly | every other coordinate, exactly (zero mass, so bit-identical) |

The draw is exact to the extent that the length decouples from everything else, which it nearly
does — the residual coupling measures 650 against the bond's own 285000 kJ/mol/nm² — but not
quite: the two differ by a few percent in width, and only the second is what the potential
actually scores. Use the resampler when speed matters or the ensemble is being put into a
reference's convention; use the equilibration when the output is itself the reference.

```bash
md-sim sampling equilibrate-hbonds x-unconstrained.yaml --trajectory traj.trr --topology top.pdb \
    --out out/ --time 5.0 --friction 20.0       # one shard; see --help for --start/--stop/--stride
```

`--time` (ps of dynamics per frame) and `--friction` are the two knobs below. A whole trajectory is
an array job over shards, which a job script in the repo running the campaign provides.

Each shard logs a tracker run named after its output file (`--tracking-name`, `--tracking-group`), rooted
in the output's directory: the default `csv` tracker writes `tracking/<run>/` beside it. `--tracker NAME`
picks another (default: the workspace's `tracker`, else `csv`); `--no-tracking` opens no run. A tracker
that cannot be loaded is a usage error (exit 2).

The config must set `constraints: none` — it is both the only build carrying the bond terms and
the only one OpenMM will freeze atoms in. Two numbers have to be measured rather than assumed, and
they trade off: convergence is a **plateau in `--time`**, not agreement with `sqrt(kT/k)`
(that analytic width is the thing being corrected), and raising `--friction` reaches the plateau in
fewer steps while biasing nothing, since the stationary distribution of Langevin dynamics does not
depend on the friction.

The array shards by **contiguous block**, not by stride, because the shards are concatenated back
into one trajectory and only contiguous blocks concatenate in shard order into the *input's* frame
order — which is what every per-frame array derived from the same trajectory (energies, forces,
scores, held-out frame indices) is indexed by. Velocity draws are keyed to the absolute frame
index, so rerunning one shard reproduces exactly the frames it owned.


## Replica exchange

Any OpenMM engine (`amber`, `pure_liquid`, `martini`, `gromacs_input`, `awsem`) can run
temperature replica exchange by adding a `replica_exchange:` block — `md-sim config schema --engine amber` lists its fields. One replica runs per temperature of a ladder (explicit, or
geometric from `temperature` to `t_max`), and every `exchange_interval` steps neighbouring
temperatures attempt to swap. Swaps move the temperature, not the coordinates: the replicas'
velocities are rescaled by `sqrt(T_new / T_old)`. The system must be NVT.

`temperature` is the target (lowest) rung. Its files are written into the output directory exactly
as for a plain run (`trajectory.dcd`, `energies.csv`, `forces.npy`, the two PDBs and
`simulation_summary.txt`, which gains a replica-exchange section), so downstream code does not
change. The other temperatures write into `T01_360K/`, ... as `other_output` says, and
`exchanges.csv` has one row per attempt: who sits at each temperature and which pairs swapped.
The tracker gets one run per temperature below `<group>/<name>`, each logging its swap acceptance
with the next temperature up, and the global round-trip count.

`checkpoint_interval` writes `checkpoint/`. A rerun that finds one stops rather than overwrite it;
continue with `md-sim run x.yaml --resume`. OpenMM checkpoints belong to the platform and
OpenMM version that wrote them, so resume on the same kind of GPU node. The tracked runs are
continued, not duplicated. Replicas currently run one after another in one
process, so a job costs about `n_replicas` plain runs of GPU time.


## Workspaces

A repo that runs many systems can state its layout once in an `md-workspace.yaml` (`config_dir`,
`data_root`, `tracker`, `site`), found by walking up from the cwd to the git root or named by
`$MD_WORKSPACE`; relative paths resolve against the descriptor's directory and `${VAR}` /
`${VAR:-default}` expand from the environment (`data_root: ${MD_DATA_ROOT:-./data}`). Cluster facts
(partitions, venv activation, modules) live in `sites/<site>.yaml` beside it, never in the package.
`md-sim config ls`, `md-sim check-job` and `md-sim mcp` read it; see `md_simulations.workspace`.
Hand-written configs and job scripts belong in that repo, not here.


