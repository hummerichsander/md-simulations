# Differentiable potentials

Sometimes you want to *score* configurations with the same force field that defines a
simulation, from inside ML code, without respecifying the system.
`md_simulations.torch_potentials` turns any config into a torch-differentiable energy:

```python
import mdtraj as md
import torch

from md_simulations.torch_potentials import build_potential

traj = md.load("data/pdbs/1UAO-cleaned.pdb")
pot = build_potential(traj.topology, "cln-awsem-330K.yaml", data_root="data")

x = torch.tensor(traj.xyz[0], requires_grad=True)   # (N, 3) nm, or (F, N, 3)
energy = pot(x)                                     # kJ/mol, or (F,)
energy.backward()
forces = -x.grad                                    # kJ/mol/nm
```

Positions are always **nm**, energies **kJ/mol**, forces **kJ/mol/nm**, everywhere in this
API. ASE calculators speak eV/Å, so that conversion happens once, at the single torch
boundary in `bridge.py`; the factors themselves are defined in `md_simulations/units.py`.

Hand it a whole trajectory instead of one frame and the frame axis just becomes a batch
axis, `(F, N, 3)` in and `(F,)` out. For several *different* systems at once there's
`batched_potential_energy([(pot1, x1), (pot2, x2), ...])`. Periodic boxes take
`unitcell_lengths` in nm alongside the positions, and `groups=` narrows the evaluation to a
subset of OpenMM force groups. That is only a filter, though: `forcefield.createSystem`
leaves every force in group 0, so on an AMBER system `groups={0}` returns the total.

To see one energy term at a time, use `build_potential_terms`.
It returns `{force name: Potential}` and gives each force
its own group before the `Context` is built, so the parts sum to `build_potential`'s total:

```python
terms = build_potential_terms(top, "trpcage-amber14-implicit-300K.yaml")
{name: pot(x).item() for name, pot in terms.items()}
# {'HarmonicBondForce': 407.0, 'NonbondedForce': -1164.0, 'CustomGBForce': -2553.9, ...}
```

Each term keeps its own calculator on a shared `Context`, because ASE caches on geometry
alone — mutating `groups` on one calculator would return the previous term.

`build_potential(top, config, backend="auto")` takes the route itself. `"auto"` returns the
native potential (`NativePotential`, below) where it covers the config, which today is an AMBER
config with `implicit_solvent: true` and every force having a native kernel, and the ASE
`Potential` otherwise: explicit solvent (periodic, and the native path would score it in vacuum),
any other engine, `groups=` other than `-1`, or a force without a kernel. `backend="ase"` always
builds the ASE `Potential`; `backend="native"` raises `NotImplementedError` for what auto would
not route (and re-raises `UnsupportedForceError`). Both routes agree to 1e-6 kJ/mol on OpenMM's
double-precision Reference platform (`platform="Reference"`; the default platform is single
precision). **Constraints** follow the config on both routes: the system drops what OpenMM's
`createSystem` drops (with `constraints: hbonds` the X-H bond springs, with `allbonds` every
bond spring; the constraints themselves are not energy terms and positions are not projected), so
the two potentials are the engine's own energy. To score samples whose X-H bonds vary (force
matching, the multiscale ala2 notebook), pass `constraints="none"` to `build_potential` or
`build_spec`: it overrides the config's value for that call on either route, `None` (the default)
keeps it, an unknown value raises, and an engine without the setting (AWSEM, CGSchNet) raises
`ValueError`. `precision="mixed"` and `compile=True` (Mixed precision and `torch.compile` below) are
native-route options: on the ASE route, also where `"auto"` falls back to it, and on cgschnet they raise
`ValueError`. One difference remains: the native potential has no `.atoms` handle, so code that
reads `pot.atoms` (the ASE `Atoms`) needs `backend="ase"`, or `isinstance(pot, Potential)`.

**Heavy-atom input (`hydrogens="virtual"`).** For a generator that samples heavy atoms only,
`build_potential(top, config, hydrogens="virtual", rotors="staggered")` returns a `MappedPotential`
(`torch_potentials/mapped.py`, also a `PotentialLike`): `E(x) = inner(placement(x))`, where `inner` is
the potential the same call returns without `hydrogens` (native where it covers the config, else ASE;
`backend`, `platform` and `constraints` act as before) and `placement` is the `HydrogenPlacement`
(`torch_potentials/hydrogens.py`, below) read from the scoring `System` of `top` under the same
constraints (on the native route the very `System` the spec is compiled from; the ASE route builds it
once more for the placement only, since its calculator's `System` comes from the config's input). `top` stays the full mdtraj topology (hydrogens included); the input is the heavy
atoms only, in the order of `pot.input_atoms` (their ascending indices in `top`), so `pot.n_atoms` is
the heavy-atom count and `pot.topology` is `top.subset(input_atoms)`, which writes heavy samples as they
are (`pot.full_topology` is `top`). `pot(x_heavy)` maps `(N_heavy, 3)` to a scalar and `(F, N_heavy, 3)`
to `(F,)`; `pot.place(x_heavy)` returns the full-atom positions `(..., N, 3)` for writing structures
(`place(x)[..., input_atoms, :]` is `x`); `pot.forces(x_heavy)` is `-dE/dx` on the heavy atoms by
autograd, so the hydrogens' forces are carried back by the chain rule. `pot.to(device, dtype)` moves the
placement and forwards to `inner.to` where it exists. On the native backend the map is twice
differentiable; on the ASE backend it has the ASE limit above, first derivatives (a vector-Jacobian
product of OpenMM's full-atom forces). **Constraints:** the hydrogens are placed at the bond's `r0`
(or the constraint length), where the X-H bond terms are zero, so `constraints: hbonds` and
`constraints="none"` give the same energy; `allbonds` also drops the heavy-atom bond terms and
differs, as without `hydrogens`. **Rotors:** the orientation of a methyl, hydroxyl or amine group is
fixed by a geometric rule, `rotors="staggered"`, the only value (minimisation is GitHub issue #2);
a water hydrogen has no heavy frame and raises `ValueError`. Scope: `engine: amber` (amber14, amber19
and charmm36 force fields); every other engine, an unknown `hydrogens` and an unknown `rotors` raise
`ValueError`. `hydrogens=None` (the default) changes nothing. `pot.energy_terms(x_heavy, groups=-1)`
places the hydrogens and returns the inner `NativePotential`'s per-force split (below), differentiable in
the heavy atoms; over the ASE route it raises `TypeError` naming `backend="native"`.

The one real limitation sits on the ASE path: you get first derivatives and nothing more. The
engine is opaque to autograd, so `backward` reconstructs the gradient from the forces the
engine reports, which means no Hessians and no double-backward. The native path and CGSchNet
(below) are twice differentiable (the native path eagerly, its default; under `compile=True` it gives
first derivatives only). The ASE path stays as the reference the native potential is
checked against and as the fallback for what has no kernel.

Adding a force field means giving its engine a `scoring_system` (`OpenMMEngine.scoring_system`
returns the non-periodic `System` of a caller's topology) and, for a force class no kernel covers
yet, one module in `torch_potentials/native/kernels/`; `build_potential` then routes it to the native
path with nothing else changed. An ASE `Calculator` under `torch_potentials/calculators/` is only
needed to keep the reference route alive for it; `Potential` and `bridge` stay untouched either
way. If you want the calculator without torch in the picture at all, `build_calculator` gives you
that. Working examples live in `examples/torch_potentials/`. `benchmark_native.py` times the ASE and
the native path on a mixed ala2/villin AMBER14+OBC2 batch at B = 1, 64 and 256 (forward plus backward,
per step); it reports the times only, with no threshold. Its options: `--device {cpu,cuda}` runs the
native path on a GPU (the ASE path stays on the CPU) and adds a peak-memory column; `--repeats N` sets
the timed steps per batch size; `--dtype {float64,float32,mixed}` (default float64) runs the native positions
and collated parameters in that dtype (`mixed` is float64 positions with the four pair kernels in float32, see
Mixed precision below), the table header states it and `max |dE|` still compares against ASE; `--profile` runs three native steps of one batch (`--profile-batch {1,64,256}`, default 64) under
`torch.profiler` after the table and prints the 25 ops with the most self device time (self CPU time on
cpu), and `--trace PATH` also writes a Chrome trace. Without `--profile` the table is unchanged.
`--compile` evaluates the native path through `torch.compile` (`energy(..., compile=True)`, below), states it in
the header (`native=torch.compile`) and adds a `1st step s` column with the time of the first step, which holds the
compilation.

The pair lists are cached per collated batch (P9, decision 37; see Pairs below). CPU times on an Apple M3,
`benchmark_native.py --device cpu --repeats 2`, float64, 2026-12-18 (native s/step; the ASE column is
unchanged at 0.0003 / 0.090 / 0.36):

| B | before | after | after review |
|---|--------|-------|--------------|
| 1 | 0.0019 | 0.0018 | 0.0020 |
| 64 | 1.03 | 0.76 | 0.86 |
| 256 | 7.78 | 7.25 | 6.05 |

The benchmark's AMBER14+OBC2 system has a cutoff (`scoring_system` builds implicit solvent with
`CutoffNonPeriodic` at `nonbonded_cutoff`, 1.0 nm), so it takes the cutoff path: the distance selection stays
per call, and its interleaved ala2/villin batch forms runs out of sample order. The "after" column still sorted
the kept pairs by sample on every call (`aten::sort` 12 % of the B = 64 profile); the review replaced that sort
with a counting placement (4x faster at 5.4 M candidates), and a profiled second pass now records no sort,
unique or `isin` op. Single-run CPU times on this machine vary by some 15 %. What is left is elementwise and
gather work on the materialised pairs (issue #3); the expression compiler's `select` no longer syncs
(P13, below). The CUDA numbers are measured on the cluster.

P13 made `select` sync-free. CPU benchmark, `--device cpu --repeats 2`, Apple M3, 2026-12-18, native s/step.
The P13 run first recorded eager 0.83 -> 0.41 and 6.7 -> 4.1, compiled 0.73 -> 0.25 and 5.6 -> 1.0 at B = 64 and
256, but its "before" ran under a different machine load; the review re-ran both commits back to back, twice
(the range of the two runs; one eager "after" run at B = 256 gave 5.2, an outlier):

  | B | eager before | eager after | compiled before | compiled after |
  |---|--------------|-------------|-----------------|----------------|
  | 1 | 0.0010 | 0.0010 | 0.0015 | 0.0012 |
  | 64 | 0.47 | 0.35–0.37 | 0.52–0.53 | 0.25–0.28 |
  | 256 | 3.55–3.59 | 3.56 | 2.4–3.6 | 1.02–1.15 |

So the compiled gain is real (2–3x at B = 256: the expressions now trace whole), the eager one small (about 25 %
at B = 64, none at 256). At B = 1 the `bonded` and `nonbonded` kernels fail inductor's CPU codegen (a scatter
`AssertionError`) and run eagerly, before P13 as after.

P14 moved the gathers to `index_select` (`geometry.take`). CPU benchmark, `--device cpu --repeats 2`, float64,
Apple M3, 2026-12-18, native s/step, the range of two runs back to back on each side (a CPU run varies by 15 % or
more, and B = 256 more than that): the change is within noise on the CPU, where `index_put`'s accumulate does not
sort, so the gain is the CUDA one the user measures.

  | B | before | after |
  |---|--------|-------|
  | 1 | 0.0010 | 0.0010–0.0011 |
  | 64 | 0.364–0.380 | 0.344–0.356 |
  | 256 | 3.33–5.15 | 3.34–4.05 |

A profiled forward and backward of `energy()` (second pass, caches warm) on the ala2 OBC2 fixture and on a
nonbonded, grouped custom_nonbonded and custom_hbond system, B = 4, records no `index_put` and no sort op.

`custom_gb.energy` on the ala2 OBC2 fixture reports 13 graph breaks under `torch._dynamo.explain` before and 10
after. Every one that is left comes from the `pair_list` call in `custom_gb.energy`'s `pairs` helper
(`torch.compiler.disable`, decision 42 (d)): it sits inside the loop over the computed values, so dynamo runs that
loop frame eagerly and compiles the pieces around it separately (the remaining count is those resumed frames).
Max |dE| against ASE is unchanged. The CUDA run is the user's.

#### `torch.compile` (P10, `build_potential(..., compile=False)` since P15)

`energy(pos, collated, *, compile=False)` and `NativePotential(..., compile=False)` replace each group's
`kernel(name).energy` by `torch.compile(energy_function, dynamic=True)`, one wrapper per kernel name in a
module-level dict (built on first use; dynamo guards on device, dtype and shapes and keeps a graph per variant).
The pair build stays eager: `pair_list` carries `torch.compiler.disable`, so a compiled kernel runs it as a graph
break (host syncs, `nonzero`) and compiles the energy around it. With `compile=False` nothing changes. The default
stays off (decision 42 (c)).

- **First derivatives only.** Probed on torch 2.13.0 (macOS arm64, CPU): a compiled kernel matches eager in value
  and in a first `torch.autograd.grad` (1e-13 kJ/mol/nm), but a second derivative (`create_graph=True` and a grad of
  it) raises `torch.compile with aot_autograd does not currently support double backward`. A compiled evaluation is
  therefore wrapped in an autograd function whose backward raises `RuntimeError("... use compile=False for a second
  derivative ...")` when `create_graph=True` (Hessians, force matching); a plain backward pass (forces) works, and a
  pass that needs no gradient (or runs under `torch.inference_mode`) is simply compiled. Parameters are not
  differentiated through the compiled graph either (only the positions are). `native/test_potential.py` pins the
  refusal of a second derivative.
- **Batch of one falls back.** On torch 2.13 CPU, inductor cannot build an `index_add` into a one-element float64
  tensor (`AssertionError` in `cpp.py` `store`; a pure-torch reproduction, not this code), i.e. any kernel at
  B = 1. A compiler failure (a `torch._dynamo.exc.TorchDynamoException`, which inductor's `BackendCompilerFailed`
  is) is reported once per (kernel, device type, batch size) by a `RuntimeWarning` and evaluated eagerly from then
  on, so a single frame (`NativePotential` with `(N, 3)`) and the benchmark's B = 1 row work, at eager speed; any
  other exception is the kernel's own and propagates (decision 39). B >= 2 compiles.
- **Recompiles.** `dynamic=True` keeps a new batch size from recompiling every kernel: with ala2 batches of 2, 3, 4,
  3 the first size adds 16 graphs, the second 3 (the size-2 specialisations of the first), and the third and a size
  seen before add none (measured once; the suite holds no recompile count, which is a statement about torch's
  version rather than about this code). The cutoff path's pair count changes per call without recompiling (the pair
  build is outside the graphs). `custom_gb`'s helpers `_gather` and `_evaluate` become their own frames at the graph
  breaks and are guarded on each expression's variables, so a mixed ala2/villin batch recompiles them about ten
  times, past torch's default limit of 8, beyond which dynamo would run them eagerly; a compiled call therefore runs
  under `torch._dynamo.config.patch(recompile_limit=64)` (`energy.RECOMPILE_LIMIT`, decision 39), and
  no frame hit it when this was measured (villin, every kernel; no test pins it).
- **Cost and gain on the CPU.** Apple M3, `benchmark_native.py --device cpu --repeats 2` with and without
  `--compile`, float64, mixed ala2/villin AMBER14+OBC2, native s/step as re-measured after P13 (the range of two
  back-to-back runs, decision 43; the P13 table above has the before columns). The first step is the compilation
  (P10's measurement, warm inductor cache; with an empty cache a new group mix took about 30 s per step in the
  probe):

  | B | eager | compiled | 1st step (s) |
  |---|-------|----------|--------------|
  | 1 | 0.0010 | 0.0012 (eager fallback) | 8.8 |
  | 64 | 0.35-0.37 | 0.25-0.28 | 2.0 |
  | 256 | 3.56 | 1.02-1.15 | 8.3 |

  With `select` sync-free (P13) the expressions trace whole, so on the CPU `compile=True` pays from B = 64
  (about 1.3x there, 3x at B = 256) and not at B = 1. The graph breaks that are left stem from `pair_list` inside
  `custom_gb`'s loop over computed values (issue #3). Max |dE| against ASE is unchanged (7.3e-3 and 8.2e-3 kJ/mol
  at B = 64 and 256, as eager).
- **Cost and gain on CUDA (decision 42).** RTX 4060 (8 GB), mixed ala2/villin AMBER14+OBC2 (`CutoffNonPeriodic`,
  1.0 nm), measured before P13/P14 by the user (the `select` sync and the sorting gathers are gone since, so
  today's numbers are lower; re-run `benchmark_native.py --device cuda [--compile] [--dtype mixed]`). s/step and
  peak MiB:

  | path | B = 64 s/step | B = 256 s/step | B = 64 MiB | B = 256 MiB |
  |------|---------------|----------------|------------|-------------|
  | ASE | 0.029 | 0.112 | | |
  | native float64 | 0.088 | 0.360 | 1463 | 5854 |
  | native mixed | 0.063 | 0.265 | 895 | 3569 |
  | native float32 | 0.052 | 0.230 | 805 | 3215 |
  | mixed + compile | 0.046 | 0.183 | 682 | 2715 |
  | float32 + compile | 0.037 | 0.150 | 642 | 2563 |

  The compiled first step takes 11-36 s (B = 1, 64). Max |dE| against ASE: mixed about 9e-3 kJ/mol (as float64;
  ASE itself rounds to float32), float32 about 0.2.
- **The default stays off.** Compilation helps on CUDA (mixed 0.063 -> 0.046 s/step at B = 64) and on the CPU from
  B = 64, but costs seconds to a minute on the first call and gives first derivatives only, so `build_potential`
  and `NativePotential` evaluate eagerly unless asked.

`build_potential(top, config, data_root, backend="native", compile=True)` passes the flag to the
`NativePotential` (the `inner` of a `MappedPotential` under `hydrogens="virtual"`); `compile=True` on the ASE
route (also where `"auto"` falls back to it) and on cgschnet raises `ValueError` naming `compile=True`, as
`precision="mixed"` does. Second derivatives (force matching, Hessians) need the default `compile=False`.
Outside `build_potential`: `NativePotential(build_spec(config, top), top, compile=True)`.

#### Mixed precision (P11, decision 37)

`NativePotential(..., precision="mixed")` and `build_potential(..., precision="mixed")` evaluate the four pair
kernels (`nonbonded`, `custom_nonbonded`, `custom_gb`, `custom_hbond`) in float32 from float64 distances, as
OpenMM's mixed mode does; every other kernel, the positions and every sum stay float64. The default is
`"double"` (`build_potential`'s `None` means the same) and changes nothing: every cast below is then a no-op, so
decision 5's parity tolerances (energies `rtol=1e-7, atol=1e-6`, forces `rtol=1e-6, atol=1e-5`) are a statement
about `"double"` only. Mixed is an accuracy-for-memory trade, not a parity mode.

- **Mechanism.** `collate(specs, device, dtype, pair_dtype=torch.float32)` casts the floating `particle` and
  `params` tensors of the groups in `batch.PAIR_KERNELS` to `pair_dtype` (`meta` tables follow the parameters'
  dtype at evaluation); other groups and the positions keep `dtype`. A pair kernel takes distances in
  `pos.dtype` (float64) from `pos[i] - pos[j]`, casts them to its parameters' dtype
  (`CollatedTerm.dtype`, set by `collate` even for a group without floating parameters), runs the pair expression in it and casts each pair energy back to `pos.dtype`
  before the `index_add`, so a large coordinate offset costs no float32 digits and the `(B,)` totals, `custom_gb`'s
  computed values and, through autograd's gathers, the forces accumulate in float64. `custom_hbond` takes the
  coordinates of each pair relative to its donor's first particle in float64 before casting (its expression reads
  only distances, angles and dihedrals). Double backward works: the casts are differentiable.
- **Constraints.** `precision="mixed"` needs the evaluation dtype float64 (`ValueError` naming the option for
  float32 positions, `to(dtype=float32)` or `dtype=float32`); `build_potential(precision="mixed")` raises
  `ValueError` where the route is not native (`backend="ase"`, an `"auto"` fallback to ASE, `cgschnet`, which
  has no such option). The precision is fixed per `NativePotential`, so it is not in the batch cache key.
- **Measured error** (measured once on an Apple M3 CPU when the mode was added; the suite keeps one case, in
  `native/test_batch.py`; mixed against double on the input and its two 0.02 nm Gaussian perturbations of each
  fixture): energies at most 3.2e-3 kJ/mol (villin GBn2; below the 0.02 target and an
  order below float32's 0.2), forces at most 2.4e-2 kJ/mol/nm on forces up to 1e5 (villin). Per fixture the largest
  `|dE|` is 7e-5 (ala2 vacuum), 7e-5 (ala2 OBC2), 1.1e-4 (ala2 cutoff with switch), 1.1e-3 (villin vacuum, amber14
  and amber19 alike), 7.9e-4 (villin charmm36), 2.8e-3 (villin OBC2), 3.2e-3 (villin GBn2) and 2e-5 kJ/mol (AWSEM
  beads), and a 256-sample ala2 batch gives 1e-4. The asserted tolerances are those maxima rounded up: 0.004 kJ/mol
  on energies and 0.03 kJ/mol/nm on forces. The near-clash conformer (energies up to 1e11 kJ/mol, where float32's
  relative 6e-8 is no usable absolute error) is held to a relative tolerance instead: measured at most 9.1e-7,
  asserted 2e-6. `custom_gb` gathers its float64 computed values (Born radii) in float32 for the next expression;
  keeping them float64 changes the GB errors by under 10% either way (3.07e-3 against 3.18e-3 kJ/mol on villin
  GBn2), so the cast costs no accuracy that matters.
- **Cost.** The benchmark's `--dtype mixed` reports the timing (the header says `dtype=mixed`). On the Apple M3 CPU,
  float64 and mixed run back to back (`--repeats 3`, two rounds) take 0.0018/0.0018 s/step at B = 1, 0.81-0.95/
  0.45-0.59 at B = 64 and 6.0-7.0/2.3-3.0 at B = 256, so mixed is 1.6-3x faster from B = 64 on. `compile=True`
  with `precision="mixed"` works and agrees with eager mixed to 1.5e-5 kJ/mol (ala2 OBC2). The CUDA numbers come
  from the cluster run.

### Langevin dynamics on a torch potential

`md_simulations.core.torch_integrators.LangevinBAOAB` runs BAOAB Langevin dynamics on a batch of replicas
with any `PotentialLike`. It is the class split-flows ships, taken over with its arithmetic and its order of
random draws unchanged, so one seed gives the same chain (bit-identical in float32). It imports torch and never
openmm, and it is not re-exported; import it from the module.

```python
from md_simulations.core.torch_integrators import LangevinBAOAB

chain = LangevinBAOAB(pot, masses, temperature=300.0, timestep=0.002, friction=1.0)
chain.set_positions(x)   # (B, N, 3) in nm; fresh Maxwell-Boltzmann velocities
chain.step(1000)         # chain.positions, chain.velocities
```

Units are nm, ps, amu and kJ/mol; state is `(B, N, 3)` and `masses` is `(N,)`. `set_positions(x,
randomize_velocities=False)` keeps the velocities and discards the cached force. The forces come from the
potential's own `forces(x)` where it has a callable one (a `CGSchNetPotential` does), and from autograd on
`pot(x)` otherwise; `forces` is optional, `PotentialLike` is unchanged and the ASE `Potential` has none. The state
is detached, so memory does not grow with the chain, and stepping works under `torch.no_grad()`.

Constraints are not enforced. An AMBER potential must be built with `constraints="none"` and stepped with a
timestep that resolves the X-H bonds: the config default (`constraints: hbonds`) leaves their springs out of the
potential.

### The CGSchNet potential

CGSchNet takes the other route: its model is neither TorchScriptable nor an ASE backend,
but it *is* already a differentiable torch module, so you get a native `CGSchNetPotential`
rather than an ASE wrapper (`build_calculator` raises here). Both satisfy the same
`PotentialLike` protocol, so callers can't tell.

```bash
uv sync --extra cgschnet-potentials --extra cu130
```

(`cu130` only when md-simulations is the top-level project; a consumer with its own torch
pin takes `--extra cgschnet-potentials` alone.)

```python
pot = build_potential(
    cg_topology, "trpcage-cgschnet-300K.yaml", data_root="data"
)
with torch.no_grad():
    energy = pot(R)                     # (B, 97, 3) nm -> (B,) kJ/mol
```

Unlike the ASE path, this one gives you second derivatives — Hessian-vector products and
all. Getting there took some surgery: the checkpoint wraps every term in a `GradientsOut`
force head that detaches `data.pos`, which blows up under `no_grad()` and quietly
disconnects every term after the first from your input. `unwrap_energy_models` strips those
shells off, which leaves a plainly differentiable composition and, as a bonus, about 50×
less work when all you wanted was the energy.

The trap here is bead order. The model's prior interaction lists index bead *positions*, not
names, so handing it a topology ordered `N, CA, C, O, CB` when the model expects
`N, CA, CB, C, O` produces energies that are wrong without looking wrong. Rather than trust
you to get it right, the potential works out the permutation itself from `input_pdb` by
matching residue and atom name, and applies it as an autograd op so forces come back in your
ordering. A topology it can't resolve raises instead of guessing.

Two smaller things. Priors for residue types your molecule doesn't contain end up with an
empty interaction list, and because mlcg's priors `scatter` without `dim_size` a single
empty term collapses the entire energy sum — so they get pruned (18 of 51 terms for
trp-cage). And the model is non-periodic, so passing `unitcell_lengths` raises rather than
being silently dropped.

Reading the three inputs (`model_file`, `configurations_file`, `input_pdb`) is
`CGSchNetCheckpoint.load(config, data_root, model_device=...)`, shared by the potential and
the `cgschnet` engine: it checks all three files exist and exposes the model, the
configurations (always a list), the bead topology and the energy unit, plus `template()`,
`initial(n)` (independent deep copies, tiled from `config.replica`) and
`terms(priors_only=...)`. The potential loads the model on the CPU, as a 390 MB pickle loaded
straight onto a busy GPU can run out of memory; the engine loads it on the run device.

Build the potential once and hold onto it: construction unpickles roughly 390 MB. After
that, frames batch into one on-device forward with no numpy round trip, chunked at
`max_batch_frames=64`, though the 15 Å radius graph is rebuilt every forward so cost does
grow with frame count. A model trained with `excluded_order > 1` leaves some bead pairs out of its
radius graph (mlcg 0.3.0's `excluded_pairs`); a frame batch gives each frame its own offset copy,
so every frame excludes its own pairs, not only the first. Against mlcg's own simulation output it agrees to ~2e-3 kJ/mol on
energies and ~1e-4 relative on forces at float32
(`tests/cgschnet/test_potential.py`).

#### Fast forces for MD

MD needs first derivatives only, so `md_simulations.cgschnet.fast_forces.FastForces` evaluates forces
without the autograd path through ~34 terms: it condenses the prior terms of one type into one static term
(mlcg's `condense_all_priors_for_simulation`), runs mlcg's fused kernels (`optimize_for_inference` with
`flash` on, `compile` off) and replays the whole force evaluation as a CUDA graph. It is bound to one
frame count, because a graph's input buffers are fixed, and works in the model's own bead order and units:
`FastForces(models, template, positions, *, device, dtype)` takes `(F, N, 3)` positions in Angstrom, and
`ff(positions)` returns model energy per Angstrom, a fresh tensor the next replay does not overwrite. It
deep-copies what it changes, so the potential's modules stay as they were, and builds under
`torch.inference_mode(False), torch.enable_grad()`. `graphed` says whether a graph was captured (mlcg falls
back to the fused model with a warning if capture fails); `check(reference)` raises `RuntimeError` if the
forces at the build positions deviate from `reference` by more than `1e-3 * max|reference|` or are not
finite; `unsupported_reason(device, dtype)` names what rules the path out (not CUDA, not float32).

`CGSchNetPotential.forces` takes this path **automatically on CUDA in float32**, and `__call__` is untouched
(twice differentiable, autograd). The potential applies the bead permutation (the inverse one on the way
out), the nm to Angstrom factor, the chunking at `max_batch_frames` and the conversion back to kJ/mol/nm
(`NM_TO_ANG * energy_to_kjmol`, written out because a replayed graph has no autograd to derive it), and returns
detached forces in the caller's dtype, device and shape. A `FastForces` is built per frame count on first use and
kept; each build costs seconds and GPU memory, and is checked once against autograd forces at its own build
positions (`check`, `1e-3 * max|F|`), so a build that lost a term fails instead of returning wrong forces. The
switch is `fast_forces` on `CGSchNetPotential`, `from_config` and `build_potential(..., fast_forces=)`:

- `None` (the default) is automatic. If a build raises, `check` included, one warning names the cause and
  `forces` uses autograd until `to(...)`. At most 4 frame counts are built; a call that would need a fifth uses
  autograd and logs once. Set `max_batch_frames` to at least the replica count, so a replica batch is one
  count, not a full chunk plus a remainder.
- `True` requires it: `ValueError` naming the reason at construction and in `to(...)` (before anything is
  moved) where it cannot run (CPU, float64), and a failed build or check propagates. No limit on frame counts.
- `False` always takes the autograd path. Any other route of `build_potential` raises `ValueError` for a value
  other than `None`.

`to(...)` drops the built graphs and a fall-back along with the batch cache. The `cgschnet` MD engine has its
own, independent option, `cuda_graph`, which is also automatic by default (see `docs/engines.md`).

`examples/torch_potentials/benchmark_cgschnet_forces.py` times a `LangevinBAOAB` chain on a cgschnet config with
`fast_forces=False` and `True`, per frame count (`--frames`, default `1 8 32 128`; `--steps`, default 500; CUDA
only). One row per path gives ms per step, speedup, the seconds of the first call (the graph build for the fast
path), the peak GPU memory above the resident model, and the relative RMS and largest deviation of its forces from
a float64 `fast_forces=False` reference at the run's final positions. The potentials are built with
`max_batch_frames` of the largest count, so no count is chunked. The starting positions and masses come from
`examples/torch_potentials/cgschnet_chain.py` (`chain_inputs(config, data_root, topology, n_frames)`: `(F, N, 3)`
in nm and `(N,)` in amu, in the order of the caller's topology). Configurations store the masses either in amu
(our datasets) or in the model's energy unit times ps^2/A^2 (the transferable trp-cage checkpoint: a carbon is
12 / 418.4, not 12), so `chain_inputs` converts them with `MassConvention` (`cgschnet/masses.py`, see the CGSchNet
engine in `docs/engines.md`); a chain fed the stored values flies apart. Run the benchmark also
on a peptide with an N-terminal and an internal proline, with `--topology` in a bead order other than the model's.

`examples/torch_potentials/compare_cgschnet_sampling.py` checks that the fast path samples what the current one does.
Three arms of `--replicas` chains (default 32) start from the same structures: `fast_forces=False` with seeds `--seed`
and `--seed + 1`, `fast_forces=True` with `--seed + 2`; `--steps` (500,000) steps, a frame every `--stride` (500),
the first `--discard` (0.2) dropped. Per frame: potential energy, radius of gyration, first-to-last CA distance,
kinetic temperature, phi and psi. A scalar (and the mean cosine and sine of phi and psi over residues) passes at
`z < --z-limit` (4), with `z = |mean_fast - mean_current| / sqrt(se_fast^2 + se_current^2)` and the errors taken over
per-replica means, both current arms pooled. An observable's distribution is judged by the Jensen-Shannon divergence
between the fast arm and the pooled current arms, on shared bins, in a replica permutation test: whole replicas are
shuffled among the three arms `--permutations` (1000) times, seeded by `--seed`, and the observable passes if the
p-value, the share of shuffles that diverge at least as much, exceeds `--p-limit` (0.01). Shuffling replicas rather
than frames keeps each chain's correlation in the null distribution; a fixed multiple of the current-against-current
divergence failed slowly mixing observables of a correct fast path in up to 30 % of synthetic runs. The report
records the divergence, p-value and number of shuffles per observable. `--output` (required) gets `report.json` and `histograms.png`; the exit code is 1 if anything
fails, and a non-finite position raises. The statistics are plain functions over arrays (`compare`, `z_score`,
`jensen_shannon`, `permutation_test`), tested without mlcg or a GPU.

#### Measured results

Only the force benchmark has run in full on the A30. The full-size engine benchmark and sampling comparison
were cancelled (about 27 hours of A30 time) at the user's request, so what is known about them comes from the
workstation's RTX 4060 and is listed after the table. The system throughout is the trp-cage model (the
transferable checkpoint fine-tuned at 330 K, 97 beads).

Force benchmark, `benchmark_cgschnet_forces.py`, NVIDIA A30, torch 2.13.0+cu130, 500 steps of a `LangevinBAOAB`
chain at 330 K, time step 0.002 ps, friction 1/ps, no bead permutation. Time per step and the peak GPU memory
above the resident model, `fast_forces=False` (current) against `True` (fast); first call is the seconds of the
first force evaluation, which is the graph build for the fast path:

| Frames | Current [ms/step] | Fast [ms/step] | Speedup | First call, fast [s] | Peak, current / fast [MiB] |
| -----: | ----------------: | -------------: | ------: | -------------------: | -------------------------: |
|      1 |              76.4 |          0.622 |    123x |                 30.6 |                93.5 / 278  |
|      8 |              81.0 |           1.37 |     59x |                  1.3 |               595 / 632    |
|     32 |              95.7 |           3.80 |     25x |                  3.1 |              2468 / 2508   |
|    128 |               213 |           13.8 |     15x |                  3.0 |              9939 / 9992   |

The forces of both paths deviate from the float64 `fast_forces=False` reference by relative RMS 3.7e-5 to
5.2e-5 and relative largest deviation 4.4e-5 to 1.0e-4, so the fast path is as close to the reference as the
current float32 path. The first call of the one-frame fast row, 30.6 s, is far above the 1 to 3 s of the later
builds, probably because it carries one-time costs (CUDA initialisation, the fused kernels); that split was
not isolated. The `.err` log shows two out-of-memory warnings from the caching allocator at 128 frames (a 1 GiB
request with 0.5 and 1.1 GiB free of 24 GiB); the run completed. The peak memory of a fast build is only
slightly above the current path's. How much memory a cached graph keeps after its build, and so whether a limit
of 4 frame counts is right, is not measured.

Measured on the RTX 4060 only (the A30 runs were cancelled):

- **Engine benchmark** (`benchmark_cgschnet_engine.py`, trp-cage, 10 replicas, `--steps 500` after a 100-step
  warm-up, the engine after the mass-unit fix of `docs/engines.md`): `cuda_graph: false` 25.6 ms per step,
  `cuda_graph: true` 1.59 ms per step, about 16 times faster. mlcg's own progress bars agreed: about 38
  iterations per second against about 600. With real mlcg 0.3.0, the initial forces with the graph and the
  eager ones differ by 3.9e-6 relative; the peak GPU memory is 1.19 GB eager against 0.77 GB graphed. There
  is no A30 number for the engine.
- **Sampling comparison** (`compare_cgschnet_sampling.py`): only short runs, 4 replicas per arm and 1000 to
  2000 steps. All z-scores stayed below 4 and all permutation p-values were between 0.16 and 0.71, so the
  verdict was PASSED. With that few replicas and steps this shows that the pipeline runs and that nothing
  is grossly wrong; it is not evidence that the fast path samples the same distribution.
- **Chain check** (`LangevinBAOAB` on `CGSchNetPotential`, trp-cage, 10 replicas, 400 steps): the fast path
  automatic and off gave the same temperatures (mean 326 K against 330 K) and energies, and the initial forces
  agreed to 3.8e-6 relative.

The automatic default of `fast_forces` (`None`: on for CUDA in float32) remains the user's decision. The A30
speedup is large and the force agreement is good, but equivalence of long-run sampling is not demonstrated.

#### Running the measurements on the A30

The three scripts need a CUDA device, and this repository names no partition, so the commands below are the
user's to submit by hand from a GPU node (`sbatch` is not available on the workstation). Only the force
benchmark has run in full on the A30 (see Measured results); the other two are the commands to use when the
full-size numbers are wanted. Create the output
directory once; it lies under the git-ignored `output/` and Slurm does not create a log directory:

```bash
mkdir -p /remote/gpu04/hummerich/projects/md-simulations/output/cgschnet-fast-forces
```

Each command is one line, run from the checkout through `--chdir`, with the inputs found through `MD_DATA_ROOT`
(the `simulations` repository's `data/`, which holds `models/cgschnet/trpcage_finetuned_330K.pt`,
`trp-cage/configurations.pt` and `pdbs/2JOF_5B-CG.pdb`). The scripts import their sibling `cgschnet_chain`, so they
run by path, not through `runpy`.

Force and step-time benchmark (`benchmark_cgschnet_forces.py`, defaults: frame counts 1, 8, 32 and 128, 500 steps
each, seed 0). It prints its table to the log; about 15 minutes, most of it the checked graph builds and the 128-frame
autograd steps:

```bash
sbatch --chdir=/remote/gpu04/hummerich/projects/md-simulations --partition=a30 --exclude=gpu01 --gres=gpu:1 --cpus-per-task=4 --mem=16G --time=0-01:00:00 --job-name=cgschnet-forces --output=/remote/gpu04/hummerich/projects/md-simulations/output/cgschnet-fast-forces/benchmark_forces.out --error=/remote/gpu04/hummerich/projects/md-simulations/output/cgschnet-fast-forces/benchmark_forces.err --export=ALL,MD_DATA_ROOT=/remote/gpu04/hummerich/projects/simulations/data --wrap=".venv/bin/python examples/torch_potentials/benchmark_cgschnet_forces.py --config /remote/gpu04/hummerich/projects/simulations/configs/trpcage-cgschnet-330K.yaml"
```

Engine benchmark (`benchmark_cgschnet_engine.py`, defaults: the config's 10 replicas, an untimed 100-step warm-up, then 2,000 and 4,000 steps, each
with and without `cuda_graph`). It prints its table to the log and writes its runs to a temporary directory; about
10 minutes:

```bash
sbatch --chdir=/remote/gpu04/hummerich/projects/md-simulations --partition=a30 --exclude=gpu01 --gres=gpu:1 --cpus-per-task=4 --mem=16G --time=0-01:00:00 --job-name=cgschnet-engine --output=/remote/gpu04/hummerich/projects/md-simulations/output/cgschnet-fast-forces/benchmark_engine.out --error=/remote/gpu04/hummerich/projects/md-simulations/output/cgschnet-fast-forces/benchmark_engine.err --export=ALL,MD_DATA_ROOT=/remote/gpu04/hummerich/projects/simulations/data --wrap=".venv/bin/python examples/torch_potentials/benchmark_cgschnet_engine.py --config /remote/gpu04/hummerich/projects/simulations/configs/trpcage-cgschnet-330K.yaml"
```

Sampling comparison (`compare_cgschnet_sampling.py`, defaults: 32 replicas per arm, 500,000 steps, a frame every 500,
`--discard 0.2`, `--z-limit 4`, `--p-limit 0.01`, 1,000 permutations). It writes `report.json` and `histograms.png`
to `--output`, the exit code is the verdict, and the log carries the timestamps. This is the long one. On the
workstation's RTX 4060 the current path takes about 100 ms per step at 32 replicas and the fast path about 5 ms, so
the two current arms dominate, roughly 14 hours each there; the A30 time is not measured, and the 40 hour limit of
the queue leaves little margin. If the step time in the log says it will not fit, add `--steps 250000` (half the length,
so half the frames, and coarser statistics):

```bash
sbatch --chdir=/remote/gpu04/hummerich/projects/md-simulations --partition=a30 --exclude=gpu01 --gres=gpu:1 --cpus-per-task=4 --mem=16G --time=1-16:00:00 --job-name=cgschnet-sampling --output=/remote/gpu04/hummerich/projects/md-simulations/output/cgschnet-fast-forces/sampling.out --error=/remote/gpu04/hummerich/projects/md-simulations/output/cgschnet-fast-forces/sampling.err --export=ALL,MD_DATA_ROOT=/remote/gpu04/hummerich/projects/simulations/data --wrap=".venv/bin/python examples/torch_potentials/compare_cgschnet_sampling.py --config /remote/gpu04/hummerich/projects/simulations/configs/trpcage-cgschnet-330K.yaml --output /remote/gpu04/hummerich/projects/md-simulations/output/cgschnet-fast-forces/sampling"
```

The results are `benchmark_forces.out`, `benchmark_engine.out` and `sampling/report.json` with
`sampling/histograms.png`, all in `output/cgschnet-fast-forces/`; the `.err` files carry warnings and, for the
sampling, the progress log.



## The native path

`md_simulations.torch_potentials.native` compiles an OpenMM `System` into pure torch terms
and evaluates a *heterogeneous* batch of systems in one pass: `(B,)` energies in kJ/mol,
on CPU or GPU, differentiable twice (eagerly; `compile=True` gives first derivatives only), equal to
OpenMM force by force on the Reference platform.
It covers every non-periodic `System` the AMBER engine builds (amber14 and amber19; vacuum, OBC2,
GBn2), CHARMM36 in vacuum and the AWSEM engine's bead system, and CGSchNet evaluates behind the same
batch interface. Out of scope: Martini, periodic systems, PME/Ewald and explicit solvent,
`Continuous*` tabulated functions, `CustomCVForce`, `CustomManyParticleForce`,
`CustomCentroidBondForce` and `CustomExternalForce`. A force class without a kernel, or a periodic
system, raises `UnsupportedForceError` naming it (strict coverage: nothing is dropped silently).

**Import boundary.** The modules under `native/`, `hydrogens.py` and `mapped.py` read force
objects by duck typing and import torch only, never openmm, and `cgschnet/native.py` imports torch
only, mlcg arriving through the checkpoint (the whole `torch_potentials` package imports with openmm
blocked). Compiling a *config* needs OpenMM, because the engine builds the
`System`: `build_spec` and the native route of `build_potential` need the `openmm-potentials` extra
(AWSEM adds `awsem`), while a `SystemSpec` that already exists evaluates with `torch-potentials` alone.

```python
from md_simulations.torch_potentials.native import collate, energy, system_spec

specs = [system_spec(system_a), system_spec(system_b)]   # SystemSpec per system
batch = collate(specs)                                   # float64 on the CPU by default
e = energy(torch.cat([x_a, x_b]), batch)                 # flat (ΣN, 3) nm in, (2,) kJ/mol out
```

- **Specs.** `system_spec(system)` asks each force's kernel for `TermSpec`s: `indices`
  (`(k, M)` local particle indices), `params` (`(M, …)`), `particle` (`(N, …)`), `pairs`
  (`(2, E)` local pairs such as exclusions) and `meta` (the per-force constants).
  `term_key(kernel, meta)` hashes `meta` deterministically (sorted JSON, arrays by their
  bytes), so two forces that differ in an expression, table or cutoff never share a group.
  A force class without a kernel, a periodic system or a virtual site that is not an average of
  real particles raises `UnsupportedForceError` naming what is missing. `CMMotionRemover`, the Monte Carlo
  barostats and `AndersenThermostat` compile to no term (`kernels/zero.py`).
  `system_spec` also sets `TermSpec.label`, a frozen `TermLabel(index, kind, name, group)`: the force's
  position in `System.getForces()`, its OpenMM class name, `Force.getName()` and `getForceGroup()`.
  `str(label)` is `"<index>:<kind>"`, plus `":<name>"` when the name differs from the class
  (`"14:CustomHbondForce"`, `"2:NonbondedForce:elec"`); the index tells AWSEM's three `beta_term_*`
  `CustomHbondForce`s apart. Every kernel returns at most one term per force, so one label names one
  term of a system. The label is never part of `key`, so collation is unchanged, and a hand-built
  `TermSpec` may leave it `None`.
- **Collation.** `collate(specs, device=None, dtype=torch.float64, pair_dtype=None)` (`pair_dtype`: Mixed precision above) lays positions out flat,
  `(ΣN, 3)` with a `Batch(n_atoms, ptr, index)`, and concatenates terms of equal key across
  systems into one `CollatedTerm` per group, offsetting `indices` and `pairs` by each sample's
  `ptr` there and only there. A group's `particle` tensors span the whole batch, zero for
  samples without that group; `samples` lists the samples that have it, `term_batch` gives
  the sample of each term and `particle_batch` that of each particle; `cache` holds the group's memoised
  position-independent data (pair lists, masks, see Pairs). A key that appears twice
  in one system makes a second group `<key>#1`. `SystemSpec.source` maps input atoms to
  particles (`None` is the identity). `flatten` and `unflatten` convert to and from padded
  `(B, N_max, 3)`.
- **Virtual sites.** `system_spec` reads the `System`'s `TwoParticleAverageSite` and
  `ThreeParticleAverageSite` into `SystemSpec.virtual_sites` (`native/virtual_sites.py`): `index` `(V,)`,
  `parents` `(V, 3)` and `weights` `(V, 3)` (a two-particle site repeats its first parent with weight 0).
  `collate` concatenates them with the `ptr` offsets, and `energy` places the sites after gathering
  particles by `source` and before any kernel runs, as `x[index] = Σ weights · x[parents]`, out of
  place, so the energy stays twice differentiable through the parents. A virtual particle's input row
  is not read (`source` is `-1`, or the identity's own row is overwritten) and gets no gradient. Any other
  site class (`OutOfPlaneSite`, `LocalCoordinatesSite`) or a site on a site raises `UnsupportedForceError`.
- **Pairs.** `pair_list(batch, exclude=None, samples=None, cutoff=None, pos=None, block=BLOCK)` returns
  every pair `i < j` within a sample (one `triu_indices` per distinct sample size), minus the `(2, E)`
  exclusions in either order, optionally only for the given samples. With `cutoff` and the flat `pos` only
  the pairs with `|pos[i] - pos[j]| < cutoff` stay (OpenMM's `r < r_c`: a pair exactly at the cutoff is
  dropped), in the same order as the unfiltered list. All pairs of a sample are the candidates (decision 11),
  built and filtered `block` pairs at a time (`BLOCK = 2**20`, whole samples per block, so a single sample is
  not split): the peak is the kept pairs plus one block, not all pairs of the batch (64 samples of 576
  particles: 157 MB with a 1 nm cutoff against 668 MB for the full list, measured). The selection runs on
  detached positions, so it is not part of the autograd graph; a kernel computes the distances of the returned
  pairs from `pos` itself and keeps its first and second derivatives. With `cache=` (a
  `CollatedTerm.cache`, a dict that lives and dies with the `collate` call that made the term and is not part
  of the collation key) and `name=` the call is memoised: without a cutoff the list is built once and every
  later evaluation of the same `CollatedSystem` returns it as is (`NativePotential` keeps one `CollatedSystem`
  per frame count, device and dtype, so it is built once per potential and shape); with a cutoff the run
  layout and each run's excluded positions are cached and a call builds the candidates, clears the excluded
  ones by index and applies only `r < cutoff` in the same blocks (a batch whose runs interleave samples of different sizes
  puts the kept pairs back in sample order by a counting placement, `bincount` and `cumsum`, never a sort). The arguments other than `pos` must be the same on every call with one
  `name`, and the returned tensors must not be modified. The caches persist under `torch.no_grad` and
  `torch.inference_mode` alike (an energy-only evaluation loop rebuilds no pair plan, index list or CMAP
  coefficient copy after its first call): every entry is built through `batch.cached` / `batch.plain_tensors`, outside
  inference mode and without autograd, so it is a normal tensor that a later pass with autograd reads, and one first
  built with autograd serves an inference call. Nothing that depends on the positions is cached; `NativePotential`
  collates under `plain_tensors` too, so a first call under `inference_mode` leaves nothing a gradient call
  cannot use. `custom_gb` keeps its group's particles and its
  exclusion-free list (`pairs:noexcl`), `custom_nonbonded` its per-group list, and `custom_hbond` its
  donor-acceptor rows without a cutoff; under a cutoff `custom_hbond` keeps the runs of donors and, when all
  candidates fit one block, the exclusion-kept rows (more would grow with the batch). `nonbonded`, `custom_nonbonded` and
  `custom_gb` pass their cutoff to it; `custom_nonbonded` swaps or repeats the filtered pairs per group
  afterwards, so its particle order is unchanged. `pairs.chunk_bounds(counts, block)` splits items by their
  pair counts for the same purpose.
- **Per-term energies.** `energy_terms(pos, collated, *, compile=False, groups=-1)` (beside
  `energy`, which also takes `groups`) returns `{str(label): (B,) kJ/mol}`, one entry per force that
  compiled to a term (`CMMotionRemover` and empty forces have none; OpenMM gives them 0); the entries
  sum to `energy`. Identical forces of different systems share a collation group whatever their
  index, so a group reports per sample: `CollatedTerm.labels` maps each member's label to the
  samples carrying it, and the group's energy goes to each label masked to those samples. Entry `b`
  of a label's tensor is therefore sample `b`'s energy of the force with that label, and 0 for a
  sample without it; a label met in two groups is summed (a sample has at most one term per label).
  An unlabelled term is keyed by its group's name and counts as force group 0. `groups` reads as
  in `build_calculator`: `-1` all, an int bitmask or a set of indices (0 to 31, else `ValueError`);
  a term counts when its `label.group` is selected, a group with no selected label is not
  evaluated, and `-1` takes today's unmasked sum. The forces of one term are the caller's, one
  `torch.autograd.grad(terms[k].sum(), x, retain_graph=True)` each. `compile=True` and
  `precision="mixed"` need nothing extra, since the per-group energies are what the kernels return.
- **Kernels.** Each module in `native/kernels/` is a kernel named after its module, found by
  `registry.kernel_for(class_name)` scanning the package (no central list, so kernels added in
  parallel edit no shared file; two modules claiming one class raise): it defines `FORCE_CLASSES`,
  `from_force(force, system) -> list[TermSpec]` and `energy(pos, term, batch) -> (B,)`.
  `register_kernel(name, module)` adds one from elsewhere. `energy(pos, collated)` gathers
  particles by `source`, then sums every group's kernel energy. Every differentiable gather of positions,
  parameters or computed values goes through `geometry.take(x, index)` (`index_select`, any index shape), not
  `x[index]`: its backward is `index_add`, where `x[index]`'s is `index_put` with accumulate, which sorts its
  indices on CUDA (P14, decision 42 b). Integer bookkeeping and `virtual_sites`' plain `index_put` stay.
- **Bonded kernel.** `kernels/bonded.py` covers `HarmonicBondForce` (`k/2 (r - r0)²`),
  `HarmonicAngleForce` (`k/2 (θ - θ0)²`), `PeriodicTorsionForce` (`k (1 + cos(nφ - φ0))`) and
  `RBTorsionForce` (`Σ C_n cos^n ψ`, ψ = φ - 180°). Each force becomes one term whose `meta["form"]`
  (`bond`, `angle`, `periodic`, `rb`) separates its collation group and picks the energy;
  `indices["atoms"]` is `(k, M)`. Angles and dihedrals are `atan2` of cross and dot products with
  OpenMM's dihedral sign, never `acos`; norms have a zero gradient at zero length, so linear
  angles and zero-length bonds give finite gradients.
- **CMAP kernel.** `kernels/cmap.py` covers `CMAPTorsionForce`. `from_force` reproduces OpenMM's
  fit in float64: a periodic cubic spline along each axis of every map gives the node derivatives
  `d/dφ`, `d/dψ`, `d²/dφdψ`, and each grid cell becomes a bicubic patch of 16 coefficients
  (`c[i*4 + j]` multiplies `a^i b^j`, `a`, `b` the fractional position in the cell). The
  `(Σ size², 16)` table of all maps is a per-force constant, so it sits in `meta` (and the collation
  key) and each term holds only the `size` and `offset` of its map in `params`; `indices["atoms"]`
  is `(8, M)`, the four φ atoms then the four ψ atoms. Measured against OpenMM, the grid is
  `energy[i + size * j]` with the first angle fastest, node `i` at angle `2π i / size` (origin 0, not
  −π), and the angles wrap, so ±π needs no special case. A map with fewer than three nodes raises
  `UnsupportedForceError`.
- **Nonbonded kernel.** `kernels/nonbonded.py` covers `NonbondedForce` with `NoCutoff` and
  `CutoffNonPeriodic`: Coulomb `ONE_4PI_EPS0 qi qj / r` (`units.ONE_4PI_EPS0`, OpenMM's own digits,
  kJ mol⁻¹ nm e⁻²) plus Lennard-Jones `4ε((σ/r)¹² − (σ/r)⁶)` with Lorentz-Berthelot mixing
  (`σ = (σi + σj)/2`, `ε = √(εi εj)`). One term per force: `particle` holds `charge`, `sigma`,
  `epsilon`; the normal pairs are `pair_list(batch, exclude=term.pairs["exceptions"],
  samples=term.samples)`, i.e. all pairs of the group's samples minus every exception pair. An
  exception *replaces* its pair with its own `chargeProd, σ, ε` (`indices["atoms"]` and `params`),
  and one with `chargeProd = ε = 0` is an exclusion: it is dropped from the pair sum and makes no
  indexed term. With a cutoff `r_c`, `meta` holds `cutoff`, `epsilon_rf` (the force's reaction-field
  dielectric) and `switch` (the switching distance, `None` when off), so they are hashed into the key
  and forces differing in any of them evaluate as separate groups. Normal pairs with `r < r_c` get the
  reaction field `ONE_4PI_EPS0 qi qj (1/r + k_rf r² − c_rf)`, `k_rf = r_c⁻³ (ε_rf − 1)/(2ε_rf + 1)`,
  `c_rf = r_c⁻¹ 3ε_rf/(2ε_rf + 1)` (so `ε_rf = 1` leaves `k_rf = 0` but `c_rf = 1/r_c`), and with
  switching the Lennard-Jones term is multiplied by `S = 1 − 6x⁵ + 15x⁴ − 10x³`,
  `x = (r − r_s)/(r_c − r_s)` (Coulomb is not switched). Pairs beyond `r_c` are filtered out before
  the energy, so they contribute nothing and their gradient is exactly zero. Exceptions and exclusions
  get neither cutoff nor reaction field, at any distance: this is what OpenMM's Reference platform
  computes (checked by parity, `test_exceptions_cutoff`; other platforms were not compared). A
  periodic method (`CutoffPeriodic`, Ewald, PME, LJPME) or parameter offsets raise
  `UnsupportedForceError`.
- **Custom bonded kernel.** `kernels/custom_bonded.py` covers `CustomBondForce` (variable `r`),
  `CustomAngleForce` (`theta` in `[0, π]`) and `CustomTorsionForce` (`theta` signed in `(-π, π]`,
  the same dihedral as the bonded kernel, so a branch cut at ±π behaves as in OpenMM). One term per
  force; `meta` holds `form`, the expression text, the global parameters (their default values) and
  the per-term parameter names, so all of them enter the collation key, and `params` holds one
  `(M,)` tensor per per-term parameter. The expression is compiled once per text (`compile_expression`)
  and evaluated on the `(M,)` geometry. A name defined twice resolves as OpenMM does: the geometric
  variable beats a per-term parameter, which beats a global. A periodic force, energy parameter
  derivatives or a name nothing defines raise `UnsupportedForceError` (the last when the force is
  compiled, not when it is evaluated). These classes have no tabulated functions.
- **Custom compound kernel.** `kernels/custom_compound.py` covers `CustomCompoundBondForce` with `k`
  particles per bond: the expression reads the coordinates `x1, y1, z1, ..., xk, yk, zk` of the bond's
  particles in the order the bond lists them (not by atom index), per-bond parameters (`params`, `(M,)`),
  global parameters (default values) and `Discrete1D/2D/3DFunction` tables, which `meta` holds with the
  expression text, `k` and the parameter names, so all of them enter the collation key. A name defined
  twice resolves as in OpenMM: coordinate, then per-bond parameter, then global. The compiled
  expression, with its table lookups, is cached by the group's key. A periodic force, energy parameter
  derivatives, a `Continuous*` table or a name nothing defines raise `UnsupportedForceError`. Parity
  covers AWSEM's `chi_term` and `rama_term` expressions, table lookups indexed by a per-bond
  parameter, and the geometry functions below.
- **Custom nonbonded kernel.** `kernels/custom_nonbonded.py` covers `CustomNonbondedForce` (one term per
  force): the expression reads `r`, each per-particle parameter `name` as `name1` and `name2`, global
  parameters (default values) and `Discrete1D/2D/3DFunction` tables. Per-particle parameters are
  `particle` tensors; `meta` holds the expression text, globals, parameter names, tables, method,
  cutoff, switching distance and the number of interaction groups, so all of them enter the collation
  key. Pairs are every pair of a sample (`pair_list`, restricted to the group's samples) minus the
  exclusions (`pairs["exclusions"]`), which OpenMM applies with or without interaction groups. With
  interaction groups the memberships are boolean `particle["set1"]` and `particle["set2"]` of shape
  `(N, groups)`; each group takes every pair with one particle in `set1` and the other in `set2`
  (an empty set gives none), once per group, so a pair in two groups counts twice and a pair inside
  `set1 ∩ set2` counts once (all measured against Reference). Which particle is `1` matters only for an
  expression that is not symmetric in `name1`/`name2`: with groups it is the `set1` member (the lower
  index when both orders qualify), without groups the lower index under `NoCutoff` and the higher one
  under `CutoffNonPeriodic` (Reference's neighbour-list order; the CPU platform reverses both). With a cutoff
  only pairs with `r < cutoff` count, and a switching distance `r_s` multiplies the energy by the
  quintic switch beyond `r_s`, as in the nonbonded kernel. The long-range correction is ignored, as
  OpenMM does without periodicity. `CutoffPeriodic`, computed values, energy parameter derivatives,
  `Continuous*` tables, a name nothing defines and a name that is both a per-particle and a global
  parameter raise `UnsupportedForceError`. Parity covers CHARMM36's `acoef/bcoef` tables, AWSEM's
  `excl_term` shape (a `step` wall over one group with chain exclusions and a cutoff) and asymmetric
  suffix cases.
- **Custom GB kernel.** `kernels/custom_gb.py` covers `CustomGBForce` (one term per force), the
  implicit-solvent forces of the AMBER engine (OBC2, GBn2) and AWSEM's burial and contact terms. Computed
  values run in order: a `SingleParticle` value reads one particle's parameters and the earlier values by
  plain name; a pair value (`ParticlePair` drops the excluded pairs, `ParticlePairNoExclusions` keeps
  them) reads `r` and parameters and earlier values as `name1`/`name2` and is added to particle 1 for
  both orders of every pair, so an asymmetric expression gives each particle its own sum. Energy terms
  then read every value: `SingleParticle` once per particle, the pair types once per unordered pair, where
  particle 1 is the lower index under `NoCutoff` and the higher one under `CutoffNonPeriodic` (measured
  against Reference, as for `CustomNonbondedForce`). `CutoffNonPeriodic` keeps pairs with `r < cutoff` for
  values and terms alike, exclusions or not. Value derivatives come from autograd, so there is no
  hand-written chain rule. `meta` holds the expression texts and types, value names, parameter names,
  globals, tables, method and cutoff (the collation key); parameters are `particle` tensors and the
  exclusions `pairs["exclusions"]`. Per-particle work is restricted to the group's samples, so a batch
  with samples that lack the force stays finite. Periodic methods, energy parameter derivatives,
  `Continuous*` tables, a name used twice (parameter, global, value) and a name an expression cannot
  see (`name` in a pair expression, `name1` in a single-particle one, a value not yet computed, a coordinate `x`/`y`/`z`) raise
  `UnsupportedForceError` when the force is compiled. Parity covers OBC2 and GBn2 (with their
  `Discrete2D` neck tables) and a synthetic AWSEM-burial-like force. OpenMM's Reference platform
  allows one pair value (the first) and returns a force that is not the gradient of its own energy for
  a value free of the pair value or three single values deep; the kernel returns the gradient, checked by
  finite differences instead. GBn2's neck term is a `step` of `r`, a jump in the energy, so
  finite-difference derivative checks of it need a small step near that boundary.
- **Custom hydrogen-bond kernel.** `kernels/custom_hbond.py` covers `CustomHbondForce` (one term per
  donor and per acceptor, none if either list is empty): the expression reads `distance`, `angle` and
  `dihedral` of the particle names `d1, d2, d3, a1, a2, a3`, per-donor and per-acceptor parameters by
  their own names, global parameters (default values) and `Discrete1D/2D/3DFunction` tables. Every donor
  of a sample pairs with every acceptor of the same sample (built in the kernel, bipartite, since
  `pair_list` pairs a sample's particles with themselves), minus the exclusions, which name a donor and
  an acceptor by their index in the force's lists; donors and acceptors may share particles. With
  `CutoffNonPeriodic` a pair counts when `|d1 - a1| < cutoff`, the cutoff acting on those two particles
  only, however far the others are; the bipartite build and the cutoff run in blocks of whole donors
  (`block` candidate pairs, `pairs.chunk_bounds`), exclusions by list index, the distance selected without autograd. `indices["atoms"]` is `(3, M)` with `is_donor` telling the rows apart;
  an absent particle (`-1`; OpenMM requires only `d1` and `a1`) is filled with the row's first before
  collation, so the offsets stay valid, and is never read. A donor's parameters sit in the donor rows and an
  acceptor's in the acceptor rows (zero elsewhere); `excluded` is `(M, n_acceptors)`, per donor row the
  excluded acceptors of its sample. `meta` holds the expression text, globals, parameter names, tables,
  method, cutoff and the acceptor count, so all of them enter the collation key (systems with another
  acceptor count form their own group). `CutoffPeriodic`, a name defined twice among the per-donor,
  per-acceptor and global parameters, `Continuous*` tables, a name nothing defines and an expression that
  reads a particle some donor or acceptor lacks (OpenMM segfaults there) raise `UnsupportedForceError`.
  Parity covers a villin backbone (donors N/H/CA, acceptors O/C/CA, a `Discrete2D` table, exclusions, a
  cutoff), placeholder particles, exclusions by index with shared particles and collation across samples.
- **Geometry functions.** `compile_expression(text, functions, particles=k)` also reads
  `distance(p1, p2)`, `angle(p1, p2, p3)` (at `p2`, in `[0, π]`) and `dihedral(p1, p2, p3, p4)` (signed,
  in `(-π, π]`, the dihedral of the torsion kernels; all three come from `native/geometry.py`, which the kernels share) with particle names
  `p1..pk`; they are rewritten at compile time into `pointdistance(x1, y1, z1, x2, y2, z2)`,
  `pointangle(...)` (9 arguments) and `pointdihedral(...)` (12 arguments), so `variables` lists
  coordinates, never `p1`. `particles` may also be a sequence of names (`CustomHbondForce` passes
  `d1..d3, a1..a3`), each read as the coordinates `x<name>, y<name>, z<name>` (`xd1, yd1, zd1`). The point
  functions are always available. A name outside the allowed ones or a
  wrong count raises `ExpressionError`; without `particles`, `distance` is an unknown function.
  Distances and angles have a zero (not NaN) gradient at coincident points.
- **Lepton expressions.** `native/expressions/` turns OpenMM's expression language into torch, for
  the `Custom*` kernels. `parse(text)` is a recursive-descent parser (`+ - * /` left associative, `^`
  right associative and tighter than `*`, a prefix `-` taking the whole power after it, so
  `-x^2 = -(x^2)` and `2^-x^2 = 2^(-(x^2))`, no prefix `+`); `expr; a = ...; b = ...` definitions
  are substituted as one shared subtree each, in any order (Lepton itself only lets a definition use
  those written after it), and a cycle raises `ExpressionError`. `compile_expression(text,
  functions=None)` returns a `CompiledExpression`, called with `{name: tensor | float}` (values
  broadcast, the dtype and device are the tensors'), whose `variables` lists the free names. A numeric
  literal is filled in on the tensors' device (`new_full`), never copied from the host, so a constant costs
  no host-to-device transfer per call on CUDA.
  Built-ins: `sqrt exp log sin cos sec csc tan cot asin acos atan atan2 sinh cosh tanh erf erfc step
  delta square cube recip min max abs floor ceil select`; `functions` supplies tabulated and geometry
  functions by name. `Discrete1D/2D/3DFunction` come from `expressions/tables.py`: `table_meta(f)`
  reads an OpenMM function (by duck typing) into `{"kind", "sizes", "values"}`, which a kernel keeps
  in `TermSpec.meta` (hashed into the key, one copy per group), and `table_function(f_or_meta)` returns
  the lookup for `functions`. Each argument is rounded to the nearest integer (halves away from zero,
  exact for every double), the flat index is `x + xsize*(y + ysize*z)`, an index outside the table is
  clamped to its end (what OpenMM's Reference platform does; it does not raise) and the derivative
  is zero. An index beyond the `int` range (such as `1e30`) is undefined in OpenMM, which converts it to a
  C++ `int`: arm64 saturates to the top end, x86_64 gives the bottom end. The native lookup clamps to the
  top end everywhere, and the parity test leaves that point out. `Continuous*` functions raise `UnsupportedForceError`. `step(x)` is 1 for `x >= 0`, `delta(x)` 1 only at exactly 0, `select(c, a, b)`
  is `a` for any `c != 0`; `step`, `delta`, `floor` and `ceil` have a zero gradient. `select`
  always evaluates both branches, each with the entries it does not choose replaced by 1.0 in every
  tensor variable it reads (a one-element one too), and picks by `torch.where`: no host sync, no graph break. The
  input-side `where` gives an unchosen entry a zero cotangent at every order, so a singular unchosen
  branch (`select(x, 1/x, 0)` at 0, or `1/(x-1)` whose fallback 1.0 is itself singular) gives no NaN
  gradient; the discarded forward value may be non-finite, and where 1.0 is a singular point of the
  branch the backward forms a `0 * inf` before the `where` drops it, which `torch.autograd.detect_anomaly`
  raises on. A condition that is a Python number picks its branch in Python. OpenMM's Reference platform returns 0 for `step(-0.0)` and
  `delta(-0.0)`; the compiler follows IEEE (`-0.0 == 0`). Parity is measured through a two-particle
  `CustomBondForce` (a `CustomCompoundBondForce` where tables are needed) with the variables as
  global parameters, `rtol=1e-12`.
- **Parity tests.** `tests/torch_potentials/native/parity.py` holds the harness and builds seven
  unconstrained, non-periodic fixture systems once per process (alanine dipeptide from
  `tests/fixtures/ala2.pdb` and villin from OpenMM's `test.pdb` without water and ions, in
  AMBER14/AMBER19/CHARMM36, vacuum, OBC2, GBn2 and a switched cutoff), each with four conformers
  (the input, two Gaussian perturbations, one near-clash). `assert_parity` compares the native
  energy and forces of one force class with the same forces on a Reference `Context`
  (`rtol=1e-7, atol=1e-6` kJ/mol; forces `rtol=1e-6, atol=1e-5` kJ/mol/nm), and
  `assert_batch_invariance` and `assert_double_backward` cover batching and second derivatives.
  The class subset keeps virtual sites, which OpenMM places from their parents. Each kernel's file
  (`native/kernels/test_bonded.py`, `test_nonbonded.py`, ..., one per module of `kernels/`) holds its force class's parity cases, and `test_energy.py` the
  whole-system parity, batch invariance and double backward on ala2 and villin; no case is skipped for a force
  class (`pytest -rs` lists any).
- **`NativePotential`.** `NativePotential(spec, topology, device=None, dtype=None, compile=False, precision="double")` in
  `native/potential.py` binds a `SystemSpec` to the mdtraj `Topology` of its input atoms
  (`topology.n_atoms == spec.n_input`, else `ValueError`) and satisfies `PotentialLike`:
  `(N, 3)` in gives a scalar, `(F, N, 3)` an `(F,)` energy in kJ/mol, differentiable twice (eagerly), and
  `unitcell_lengths`/`unitcell_angles` raise `NotImplementedError` (non-periodic). A frame is a
  sample, so `F` frames collate the spec `F` times; the collated batch is cached per
  `(F, device, dtype)` (the 8 most recent frame counts), so a repeated call collates nothing.
  Device and dtype follow the positions unless pinned, by the constructor or `to(device, dtype)`,
  which also clears the cache; the energy comes back in the input's device and dtype. `forces(x)`
  is `-dU/dx` by autograd. `energy_terms(x, groups=-1)` is the per-force split of the same energy
  (Per-term energies above): a `{str(TermLabel): energy}` dict whose entries are scalars for
  `(N, 3)` and `(F,)` for `(F, N, 3)`, summing to `__call__`'s result, e.g.

  ```python
  terms = pot.energy_terms(x)            # {"0:HarmonicBondForce": ..., "5:CustomGBForce": ..., ...}
  gb_force = -torch.autograd.grad(terms["5:CustomGBForce"].sum(), x, retain_graph=True)[0]
  ```

  `build_potential` still sends `groups != -1` to the ASE route; the native route selects force
  groups through `energy_terms(groups=...)`. `compile=True` evaluates through `torch.compile` (see `torch.compile` above):
  forces work, a second derivative raises `RuntimeError` naming `compile=False`, and `build_potential` passes it
  on (`compile=False` by default). `precision="mixed"` is Mixed precision above, and `build_potential` passes
  `precision` through.
  `build_potential`'s native route reads its `platform` as the torch device
  (`cpu`, `cuda[:N]`, `mps`; any other name, such as `Reference`, is the CPU; `None`, the default,
  pins nothing, so the potential follows the positions' device).
- **Specs from a config.** `build_spec(config, topology, positions=None, data_root=None, *, constraints=None, quiet=True)`
  in `torch_potentials/build.py` parameterises a caller's exact all-atom topology (an OpenMM or an
  mdtraj `Topology`; the atoms are the particles, in order) and compiles it with `system_spec`. The
  engine does the parameterising in `OpenMMEngine.scoring_system(topology, positions)`, which
  returns `(BuiltSystem, source)` with the config's constraints, no added atoms and no box, and whose default
  raises `NotImplementedError` naming the engine (so does a non-OpenMM engine). `AmberEngine` builds
  with the config's force field, `rigidWater=False` and `resolve_constraints(cfg.constraints)`
  (OpenMM's default `flexibleConstraints=False`), so the system drops the same bond terms as the
  engine's own (`hbonds`: X-H; `allbonds`: all) and `constraints="none"` keeps every bond a
  spring; the constraints are not terms and `system_spec` ignores them. `implicit_solvent` gives `CutoffNonPeriodic` at
  `nonbonded_cutoff` (and the salt concentration), `implicit_solvent: false` scores in vacuum
  (`NoCutoff`) since samples carry no water. Hydrogens are never added: a topology without them
  fails with OpenMM's "No template found" `ValueError`. `source` is `None` for AMBER (particle `i`
  is atom `i`); an engine with a CG map returns the all-atom index of each bead (`-1` for a virtual
  site). `AwsemEngine.scoring_system` is such an engine (it needs `positions`, else `ValueError`): per
  protein residue (one with `CA` and `O`; water and ions are left out, as `prepare_pdb` removes
  heterogens) the real beads `CA`, `O` and, unless glycine, `CB` come from the all-atom atoms of that
  residue, and `N`, `H` (not on proline) and `C` are `ThreeParticleAverageSite` virtual sites of `CA`
  and `O`, absent on a chain's first (`N`, `H`) and last (`C`) residue. The beads are written to a
  temporary `NGP/IGL/IPR` PDB that `OpenMMAWSEMSystem` reads (sequence passed in, so no `-cleaned.pdb`
  is needed), the configured forces are added by the same `_forces` that `build_system` uses, and
  `spec.source` is the all-atom index of each bead, `n_input` the topology's atoms. `prepare`,
  `chains` and `input_pdb` do not apply (all protein chains of the topology are scored);
  `parameters_dir` is used as given. openawsem 1.1.1 needs three compatibility fixes that
  `engines/awsem.py` applies before importing it (`_patch_openawsem_imports`: Biopython's removed
  `three_to_one` and `one_to_three`, Python 3.12's removed `imp`); the engine also supplies
  `PDBParser` and `itertools.product`, which openawsem's `templateTerms` uses without importing, before
  adding the associative-memory term. The parameters directory is `parameters_dir` made absolute
  against the caller's working directory, or openawsem's own `parameters/` (its `config.ini` names
  none); openawsem opens the beta H-bond tables (`anti_HB`, ...) relative to the working directory, so
  `build_system` and `scoring_system` alike build the three beta terms, and only those, inside it
  (`_working_directory`, restored on error; the working directory is process-wide, so building two
  AWSEM systems from threads at once is not supported). A missing data
  root is no error here: the engine gets `None` instead of a default, AMBER scoring reads nothing
  from it, and an engine that resolves a relative input against it (AWSEM's `memory_pdbs`) raises
  the "No data root" `ValueError`; an absolute path needs no root.
  Parity (`tests/torch_potentials/native/kernels/test_custom_compound.py`, which needs the `awsem` extra) compares
  each force class of villin's bead system (rama, contact, burial, beta, helical, electrostatics, and the
  associative-memory force with an absolute `memory_pdbs`) with Reference on all four conformers, and the
  `build_spec` spec with `system_spec` of the bead system by input atom. Reference leaves the force it spreads onto a virtual site's parents also on the site's own row;
  `openmm_terms` zeroes those rows, since the native gradient has none.
- **Hydrogen placement.** `HydrogenPlacement.from_system(system, topology, *, rotors="staggered")` in
  `torch_potentials/hydrogens.py` (torch only; the `System` is read by duck typing) is a module mapping
  heavy-atom positions `(..., N_heavy, 3)` to full-atom positions `(..., N, 3)`; `input_atoms` holds the
  heavy-atom topology indices (ascending) that fix the input order, and heavy atoms pass through bit for
  bit. The bond graph comes from the topology (OpenMM or mdtraj), the X-H length from the
  `HarmonicBondForce` `r0` of that topology bond (CHARMM's 1-3 Urey-Bradley entries are never X-H bonds)
  or, where the bond is constrained and has no term, the constraint length, and every angle from the
  `HarmonicAngleForce` `theta0` (either atom order), so placed hydrogens sit at the minimum of their bond
  terms (their energy is zero) and nothing but the force objects is consulted. Classes by the heavy
  neighbours `h` and hydrogens `n` of the parent `P`: `h >= 3` opposite the sum of the unit bonds;
  `h = 2, n = 1` in the plane of `P` and its neighbours `A`, `B`, the external angle split in the ratio of
  `theta0(H-P-A) : theta0(H-P-B)`; `h = 2, n = 2` symmetric about the `A-P-B` plane with H-P-H from
  `theta0`; `h = 1` by Z-matrix (`r0`, `theta0(H-P-A)`, dihedral to `B`, the lowest-index heavy neighbour of
  `A` other than `P`) at 180 degrees (`n = 1`), 180 and +-60 (`n = 3`), and for `n = 2` 0 and 180 when
  `theta(H-P-H) + 2 theta(H-P-A)` is within 1 degree of 360 (planar amide, guanidinium), else +-60. Two
  hydrogens of one parent are assigned to the two sites in index order, which carries no energy
  (they share parameters). `h = 0` (water, an ion), `h = 1` without a `B`, an unsupported count, a bond
  with neither a term nor a constraint, a missing angle entry or any other `rotors` raise `ValueError`
  naming the atom. Smooth and twice differentiable away from a collinear frame (a degenerate frame gives
  finite, not NaN, positions and gradients). Measured against `Modeller.addHydrogens` (non-rotor
  hydrogens, two-site parents matched in the better order): 0.004 nm on ala2 and at most 0.026 nm
  (median 0.006 nm) on villin with its hydrogens stripped and re-added; the residual is Modeller's
  minimisation of the new hydrogens in the full force field (non-bonded terms included), which this
  purely geometric rule leaves out, so the rule is not a reproduction of Modeller.
- **CGSchNet kernel.** `cgschnet/native.py` (torch only; mlcg arrives through the checkpoint) lets a
  CGSchNet model evaluate in the same batch as OpenMM-derived terms; `CGSchNetPotential` stays as
  it is and the kernel is checked against it. The module is its own kernel: it registers itself as
  `"cgschnet"` on import (`FORCE_CLASSES` is empty and `from_force` raises `UnsupportedForceError`,
  as no OpenMM force compiles to it). Every energy term of the model, `SchNet` and each prior, is one
  `TermSpec` labelled `TermLabel(k, "cgschnet", <term name>, 0)` (`energy_terms` key
  `"<k>:cgschnet:<name>"`, `k` the term's position in the model before empty priors are pruned, so a
  pruned prior leaves a gap and the others keep their labels): the bare mlcg module and a template (the scaffold `AtomicData`, copied per call) ride in
  `meta`, a prior's interactions are `indices["atoms"]` `(order, M)` (offset by `collate`) and the
  bead types `particle["atom_types"]`. A term that builds its own radius graph (`SchNet`) carries
  the template's `excluded_pairs` (mlcg 0.3.0, `excluded_order > 1`) as `pairs["excluded"]`, so
  each sample excludes its own pairs; the template's copy holds only the first system's. The key
  hashes `id(module)`, the term name, the energy factor, the `excluded_order` and the rest of the
  neighbour-list entry (`tag`, `order`, `rcut`, ...), so two checkpoints, or two terms, never share
  a group. A system with no interactions for a prior simply has no term of that name: the kernel feeds mlcg only the group's
  samples, renumbered `0..S-1`, and `index_add`s the result into `(B,)`, so mlcg's `scatter` without
  `dim_size` cannot return fewer than `B` energies (Finding 8). The model's parameters are frozen
  and set to `eval()` when the spec is built, so backward reaches the positions only; at evaluation
  the module is moved to the positions' device and dtype in place. Positions go in as nm, are scaled
  to Angstrom (autograd carries the force factor) and energies leave multiplied by `energy_to_kjmol`
  (kcal/mol by default; `cgschnet_spec` takes it from the checkpoint). `cgschnet_spec_from_template(models,
  template, source=None, *, n_input=None, energy_to_kjmol=...)` compiles bare terms and one
  molecule's template (priors without interactions are pruned as `prune_empty_terms` does); with a
  `source` the input atoms are more than the beads. `cgschnet_spec(ckpt, aa_topology)` takes the N CA
  CB C O beads and their types from `protein_beads`, the prior interactions from
  `protein_neighbor_lists` and sets `source` to the bead's all-atom index, so all-atom positions in nm
  are the input; a prior the checkpoint's model has but the molecule lacks is pruned, one the
  molecule has but the model lacks is ignored (as in `CGSchNetPotential`).
