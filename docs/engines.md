# Engines

Pick one with `engine:` in the config. All of them share the same integrators, reporters
and output files, so the table is mostly about what inputs each needs. `md-sim config schema
--engine <name>` prints the fields of one engine, and `md-sim config describe <cfg>` shows what a
config resolves to. Every engine needs the `simulate` extra; the last column lists what comes on
top of it.

| engine | runs | inputs | needs |
| --- | --- | --- | --- |
| `amber` | all-atom AMBER, explicit (PME) or implicit GB | all-atom PDB | — |
| `pure_liquid` | NPT of a pre-built periodic box (e.g. CHARMM36) | periodic PDB | — |
| `martini` | MARTINI3 coarse-grained under OpenMM | `.gro`, `.top`, ITP dir | `--extra martini` |
| `gromacs_input` | OpenMM built straight from GROMACS inputs (e.g. FreeSolv) | `.gro`, `.top` | — |
| `awsem` | OpenAWSEM 3-bead CG, optionally memory-biased | all-atom PDB | `--extra awsem` |
| `gromacs_native` | real `gmx grompp` + `gmx mdrun` | `.gro`, `.top`, `.mdp` | `gmx` on PATH |
| `cgschnet` | ML coarse-grained (CGSchNet / mlcg) | see below | `--extra cgschnet` (+ `--extra cu130`) |

Two behave a little differently from the rest. `awsem` will convert an all-atom PDB to CG
for you with `prepare: true`. `gromacs_native` takes its run parameters from the `.mdp`
rather than the YAML, so `num_steps` and friends are ignored there — and it needs `gmx`,
which usually means adding a `modules:` block so the job loads it.

## The CGSchNet engine

This one is worth its own section because it is genuinely different: it runs the
Clementi-group transferable CG model (Charron et al., *Nat. Chem.* 2025), and that model is
not TorchScriptable, so it can't go through OpenMM-Torch. Dynamics come from mlcg's own
Langevin integrator instead, with the output converted into the usual files (the model
works in Å and kcal/mol; you still get nm and kJ/mol).

mlcg pins Python 3.12, which is why the whole project targets 3.12. The `cgschnet` extra
is plain `mlcg` and leaves the CUDA line alone; the CUDA-13 wheel set that matches the
cluster is the separate `cu130` extra:

```bash
uv sync --extra cgschnet --extra cu130
```

On a CUDA-12 host, drop `--extra cu130`; torch then resolves from PyPI, and
`UV_TORCH_BACKEND=cu128` selects that wheel set if you need it pinned.
A project that consumes md-simulations and pins its own torch takes `--extra cgschnet`
alone. Jobs activate the same `.venv` as every other engine.

The released checkpoint was pickled against a pre-2.5 torch-geometric and won't load as-is,
so re-export it once:

```bash
md-sim-cgschnet-reexport data/models/cgschnet/transferable_model_and_prior.pt \
    -o data/models/cgschnet/transferable_model_and_prior.reexport.pt
md-sim run trpcage-cgschnet-300K.yaml
```

The config wants three things: `model_file` (re-exported), `configurations_file`, and
`input_pdb`. `configurations_file` is not optional — that mlcg `List[AtomicData]` is the
only place the bead embedding indices and prior neighbour lists come from. `input_pdb` is
the model's bead order: it must exist, and the run's topology is matched to it by residue and
bead name. All three files load through `CGSchNetCheckpoint`, which names the missing one.

**Masses fix the time unit.** mlcg takes length and energy from the model but leaves one
of mass and time free, so the stored masses decide what `dt` means. Our datasets
(`md-sim-cgschnet-priors`) store bead masses in amu, which makes mlcg's time unit
sqrt(amu Å²/energy): 48.89 fs for kcal/mol (the AKMA time unit), 100 fs for kJ/mol. The transferable
checkpoint's `trp-cage/configurations.pt` stores them in the model's energy unit times ps²/Å²
(a carbon is 12/418.4 = 0.0287), mlcg's own recipe for a time unit of exactly 1 ps. The engine
converts `timestep` (ps) and `friction` (1/ps) by whichever applies; treating trp-cage's masses
as amu made 0.002 ps act as 0.041 ps and blew the run up within ten steps. The engine did exactly that
for trp-cage from commit 9b15f84 (5 November 2026) until the fix in 4bd1ec4 (a timestep 20.45 times too
large); a trp-cage run made in that window has the wrong dynamics, whereas runs on our own datasets
(masses in amu) were unaffected. Neither mlcg's
`AtomicData` nor the file records the unit, so `masses_unit: amu | model` in the config states
it; unset, `MassConvention` (`cgschnet/masses.py`) reads it off the magnitudes, accepting the one
reading that puts every bead between 0.5 and 1000 amu and refusing, with a pointer to
`masses_unit`, masses that fit both readings or neither. A model with beads heavier than
1000 amu must set `masses_unit`: its masses in model units can fall inside the band as amu and be
misread without an error. The summary's `Masses:` line and the
run log name the unit used.

**Set `n_replicas`.** One CG molecule is ~100 beads, which leaves the GPU almost idle and
lets per-step overhead dominate. mlcg batches independent replicas into a single forward at
nearly the same cost per step, so raising `n_replicas` multiplies your sampling per
GPU-hour essentially for free. A good default is the number of starting structures in
`configurations.pt`. Each replica writes its own suffixed files; starting structures are
reused if you ask for more replicas than there are configurations, with random velocities
to decorrelate them.

**`cuda_graph`** (default unset, meaning automatic) hands mlcg's `LangevinSimulation` the option
`optimize={"flash": True, "compile": False, "cuda_graph": True}`: its fused kernels for the
SchNet filters and priors, and one CUDA graph of the force evaluation that is replayed at every
step instead of launching every kernel again. Unset, it is on where it can run, which is a CUDA
device and `dtype: float32`; on a CPU device or with `dtype: float64` the engine logs one line
saying why and mlcg runs the model as given (`optimize=None`), so an unset field never fails a run.
`cuda_graph: true` requires it: the config refuses it for float64 or a non-`cuda` device, and the
engine raises if torch sees no CUDA device. `cuda_graph: false` keeps the plain model, for instance
to reproduce a run recorded before the default changed. The forces agree with the plain model to
float32 accuracy, but individual trajectories diverge from it sooner or later, as any float32
reordering does. If mlcg cannot capture the graph it warns in the log and runs the fused kernels
without one; the summary then still says `yes (fused kernels)`.

The default was off until 2026-12-21, when the user turned it on after the RTX 4060 engine benchmark
and the A30 force benchmark (`docs/plans/cgschnet-fast-forces.md`, Decision 7). A config that never set
the field records `cuda_graph: null` in its tracker run; what was used is on the `CUDA graph:` line of
`simulation_summary.txt`.

How much it gains: on the workstation's RTX 4060, trp-cage with 10 replicas ran at 25.6 ms per step
without and 1.59 ms per step with `cuda_graph` (500 timed steps after a 100-step warm-up), about 16 times
faster; mlcg's progress bars showed about 38 against about 600 iterations per second. The initial forces
with and without the graph differ by 3.9e-6 relative, and the peak GPU memory is 1.19 GB without and
0.77 GB with it (real mlcg 0.3.0). There is no A30 number: the A30 run of the benchmark was cancelled because of its
duration, after a first attempt that hit the mass-unit defect described above. The measurement is
`examples/torch_potentials/benchmark_cgschnet_engine.py` (the A30 command is in `docs/potentials.md`): it
times a config with and without `cuda_graph` (an untimed warm-up that takes the one-time CUDA and Triton
costs, then two run lengths, so startup is not counted as step time), writing into a temporary directory
and not into the data root. Whether the gain holds over long runs, and that the sampled distributions are
unchanged, is not verified (see `docs/potentials.md`, Measured results). The `CUDA graph:` line of
`simulation_summary.txt` states what ran: `yes (fused kernels)`, or `no (` and the reason `)`, such as the
device being a CPU or the field being false.


### Fine-tuning on your own trajectory

The transferable model is an average over many proteins. If you have an all-atom trajectory
of *your* system, you can teach the model its physics instead. That means force matching,
which needs coarse-grained coordinates paired with the forces that belong to them.
Projecting coordinates is easy; projecting forces is where people lose an afternoon:

```bash
uv sync --extra cgschnet-dataset --extra cu130
md-sim-cgschnet-dataset --run data/trp-cage/AMBER14_implicit_300K \
    --bead-pdb data/pdbs/2JOF_5B-CG.pdb --out data/trp-cage/fm_300K \
    --cgschnet-config trpcage-cgschnet-300K.yaml --data-root data --name trpcage
```

With `--cgschnet-config` a data root is required, from `--data-root`, `MD_DATA_ROOT`, the
workspace or the config's `data_root`; without a config none is needed.

Out comes an `.h5` that mlcg's training script reads directly, plus the same arrays as
`.npy` if you want to poke at them. Forces are memory-mapped and read in blocks, so a
multi-GB `forces.npy` never has to fit in memory.

Four things to know:

*Read the constraint count it prints.* It reports how many rigid bonds it found and checks
that against what OpenMM actually applied — on trp-cage both say 136. That agreement is the
cheapest possible confirmation the projection is sound. If you see something like 602, you
handed it nanometres: aggforce thinks in Ångström and decides "constrained" by how little a
distance fluctuates, so nanometre input makes every stiff bond look frozen. One silent
factor of ten and every force in the dataset is wrong.

*Don't agonise over `--force-map`.* Any map obeying the consistency condition gives the same
answer on average, so a "wrong" pick can't bias what the model learns — only make the
training signal noisier. The default `slice_optimize` is about a third quieter than
`slice_aggregate` on trp-cage, which helps when frames are scarce, but both converge to the
same force field.

*The dataset follows the model's energy unit.* Positions are in Å. With `--cgschnet-config`
the MD forces, the prior forces and `cg_delta_forces` are all in the config's
`model_energy_unit` per Å (kcal/mol/Å or kJ/mol/Å), and the `.h5` group records it as the
`energy_unit` attribute (mlcg ignores the attribute). Without a config the arrays stay in
kcal/mol/Å and `dataset.json` says so under `units`. Rebuild a kJ/mol dataset made before this:
its delta forces mixed kcal and kJ.

*The network only learns the leftovers.* Of the 52 terms in the checkpoint, only SchNet has
parameters; the other 51 are fixed analytic priors for bonds, angles and torsions. So the
useful target isn't the CG force but whatever the priors get wrong. With
`--cgschnet-config` the tool evaluates the priors, subtracts them, and stores the remainder
as `cg_delta_forces`. The prior and the starting structure's bead types come from the
checkpoint's `replica`-th configuration, like the engine's. On trp-cage the priors already
cover 82 % of the force (RMS 22.4 → 9.5 kcal/mol/Å) — which doubles as a sanity check,
since delta forces nearly as large as the total mean something upstream is off.

For training, start from mlcg's worked example in `examples/h5_pl/single_molecule/`
([mlcg](https://github.com/ClementiGroup/mlcg)). Conveniently it's trp-cage as well, at the
same 97 beads, and the `.h5` here uses the same layout, so its `training.yaml` needs almost
no editing. Upstream also maintains [mlcg-tk](https://github.com/ClementiGroup/mlcg-tk/)
for dataset prep — worth comparing before a large campaign.


