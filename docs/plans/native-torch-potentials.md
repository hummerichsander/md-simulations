# Native, batched torch potentials

Base commit `c4183f3`, branch `main`. Proposed 2026-12-15, based on a design discussion about scoring all-atom
samples of a transferable Boltzmann generator during training, a live force inventory (OpenMM 8.5.2), the openawsem
1.1.1 wheel and the code of `torch_potentials`, `cgschnet` and `engines`. Breaking changes are allowed; they are
listed in [Breaking changes](#breaking-changes). Martini is deferred to issue #1.

Run a ticket with `/run-ticket docs/plans/native-torch-potentials.md <ID>` in a fresh session; review tickets marked
`+ review` with `/review-ticket docs/plans/native-torch-potentials.md <ID>` on a stronger model.
`ticket.py status docs/plans/native-torch-potentials.md` shows what's done and what's next.

## Goal

- **Done means:** any non-periodic OpenMM `System` built by the AMBER engine (amber14/amber19; vacuum, OBC2, GBn2),
  by CHARMM36 in vacuum or by the AWSEM engine compiles into a `SystemSpec`. A heterogeneous batch of specs returns
  `(B,)` energies in kJ/mol in one torch pass, on CPU or GPU, differentiable twice, equal to OpenMM force by force,
  and the same pass can return them per force, keyed by a label naming the OpenMM force (P12, decision 40).
  `build_spec(config, topology[, positions])` parameterises a caller's exact all-atom topology (constraints as the
  config says, so OpenMM drops the constrained bond terms; unconstrained on request with `constraints="none"`; no
  added atoms); AWSEM maps all-atom positions to its beads. CGSchNet evaluates behind the same batch interface.
  `build_potential` returns the native potential where it covers a config and the ASE `Potential` otherwise. Torch
  tests run on the macOS dev machine.
- **Confirmed by:** `.venv/bin/pytest -q tests/torch_potentials -rs` passes with no skipped parity case;
  `.venv/bin/python examples/torch_potentials/benchmark_native.py` prints per-step times of both paths for
  B = 1, 64, 256; `.venv/bin/ruff check . && .venv/bin/ruff format --check .` is clean.
- **Out of scope:** Martini (#1); periodic systems, PME/Ewald, explicit solvent; `Continuous*` tabulated functions;
  `CustomCVForce`, `CustomManyParticleForce`, `CustomCentroidBondForce`, `CustomExternalForce`; `gromacs_native`;
  centre-of-mass (linear) CG maps; removing the ASE path; rewriting `CGSchNetPotential`; speed thresholds; a
  fused, tiled pair kernel (Triton/CUDA), tracked in issue #3
  (https://github.com/hummerichsander/md-simulations/issues/3).

## Findings

| # | Finding | Root cause | Evidence | Ticket |
|---|---|---|---|---|
| 1 | Heterogeneous batches are scored one sample at a time, with a GPU→CPU round trip per sample | `Potential.__call__` loops frames (`potential.py` 59–62); `batch.py` loops systems; `bridge.EnergyFn` goes through numpy | code | F6, P5 |
| 2 | AMBER14 vacuum = `HarmonicBond`, `HarmonicAngle`, `PeriodicTorsion`, `Nonbonded`, `CMMotionRemover`; amber19 adds `CMAPTorsion`; CHARMM36 adds `CustomBond`, `CustomTorsion`, `CustomNonbonded` (two `Discrete2DFunction`) | force fields | reproduced (villin, `openmm/app/data/test.pdb`) | K5–K8, E7, E9 |
| 3 | OBC2 and GBn2 are `CustomGBForce` (computed values `I`, `B`; 3 energy terms; GBn2 adds two `Discrete2DFunction`); with OBC2 the `NonbondedForce` is `CutoffNonPeriodic` with reaction-field dielectric 1.0 | `implicit/*.xml` | reproduced | E10, K8 |
| 4 | AWSEM: `HarmonicBond`, `CustomCompoundBond`, `CustomNonbonded` (interaction groups, cutoff), `CustomGBForce` (SingleParticle/ParticlePair values, exclusions, `Discrete2D/3DFunction`), `CustomHbondForce`, `CustomBond`; N, C, H are `ThreeParticleAverageSite`; no `Continuous*`; non-periodic by default | openawsem `functionTerms/*`, `openAWSEM.py` 213–224 | code (wheel) | E7–E11, A4, A5 |
| 5 | `createSystem` with constraints drops the energy of constrained bonds | OpenMM default `flexibleConstraints=False` | code (`examples/multiscale_ala2/ala2-amber14-implicit-330K.yaml` header) | F8, P5b |
| 6 | `uv sync` with `openmm-potentials` fails on macOS; `tests/torch_potentials` is skipped locally (438 tests collected) | `uv.lock` holds only `torch 2.13.0+cu130` (Linux/Windows wheels) | reproduced | F5 |
| 7 | No engine can parameterise a caller's topology | `AmberEngine.build_system` (30–79) reads `input_pdb` and adds H; `AwsemEngine.build_system` (67–157) reads a CG PDB | code | F8, A4 |
| 8 | In a mixed CGSchNet batch a prior term empty for the last samples returns fewer than B energies | mlcg `QuarticBonds` scatters without `dim_size` (`prune_empty_terms`, `cgschnet/potential.py` 123) | code | C6 |
| 9 | `CGSchNetPotential` on several frames of a model with `excluded_order > 1` gets every frame after the first wrong: frames [171.70, 184.14] vs singles [171.70, 184.90] kJ/mol | `_static_batch` (`cgschnet/potential.py` 499–537) offsets the neighbour lists per frame but copies the template's mlcg 0.3.0 `excluded_pairs` once, so every frame excludes frame 0's indices | reproduced (C6 review, mlcg 0.3.0 from uv's cache, `pyg_lib` radius stubbed) | C7 |
| 10 | The native path is 4–10x slower than ASE (OpenMM CUDA) on a consumer GPU and near OOM at B = 256 in float64; float32 helps less than 2x | every call rebuilds all pairs (`pair_list`, `pairs.py` 30–107: `torch.unique`, `isin`, `argsort`) and materialises them (decision 11); float64 is not the main cost | real data (user's cluster run, decision 37) | P9, P10, P11 |
| 11 | On CUDA after P9–P11 the native path is still 2–3x slower than ASE at B = 64/256 (mixed 0.063 vs 0.029 s/step at B = 64); gathers and scatters take ~40 % of the float64 B = 64 profile, ~26 % of it the gathers' backward (`index_put` with a sort) and compile stops at `select` | `x[idx]` gathers back-propagate through `index_put_(accumulate=True)`; `_select` syncs (`bool(mask.any())`) and guards with `argmax` per call | real data (user's CUDA run, decision 42) | P13, P14, P15 |

## Brief

- **Layout** (F6): `src/md_simulations/torch_potentials/native/`: `spec.py` (`TermSpec`, `SystemSpec`,
  `system_spec(system)`, `UnsupportedForceError`), `batch.py` (`Batch`, `CollatedSystem`, `collate`, `flatten`,
  `unflatten`), `pairs.py` (`pair_list`), `registry.py` (kernel discovery), `energy.py` (`energy(pos, collated)`),
  `kernels/<area>.py` (one module per force family), `expressions/` (Lepton parser and compiler, E5–E6).
- **Kernel contract** (F6): a module in `native/kernels/` defines `FORCE_CLASSES: tuple[str, ...]` (OpenMM class
  names), `from_force(force, system) -> list[TermSpec]` and `energy(pos, term, batch) -> Tensor` returning `(B,)`.
  `registry.kernel_for(class_name)` finds it by scanning the package; `register_kernel(name, module)` adds one from
  elsewhere (CGSchNet). A kernel never offsets indices itself.
- **TermSpec** (F6): `kernel: str`, `key: str` (kernel + hash of every per-force constant: expression, globals,
  tables, method, cutoff), `indices: dict[str, Tensor]` (`(k, M)` long, local particle indices), `params:
  dict[str, Tensor]` (`(M, …)` per term), `particle: dict[str, Tensor]` (`(N, …)` per particle), `pairs:
  dict[str, Tensor]` (`(2, E)` local pairs: exclusions, exceptions), `meta: dict` (the constants), `label:
  TermLabel | None` (the OpenMM force it came from, P12; never part of `key`, decision 40). Tensors are
  float64/long on CPU. `collate` concatenates terms with equal `key` across systems, offsets `indices` and `pairs`
  by `ptr`, adds `term_batch` (sample of each term) and `particle_batch`.
- **SystemSpec** (F6): `n_particles`, `n_input`, `terms`, `source: Tensor | None` (`(n_particles,)` input atom
  index per particle, `-1` for virtual sites; `None` = identity), `virtual_sites: dict | None` (A4). `energy()`
  maps input positions to particles, places virtual sites, sums the kernels; positions in nm, energy in kJ/mol.
- **Spec sources** (F8, A4, C6): `build_spec(config, topology, positions=None, data_root=None)` in
  `torch_potentials/build.py` calls `OpenMMEngine.scoring_system(topology, positions) -> tuple[BuiltSystem,
  np.ndarray | None]` (constraints as the config says, decision 28; no added atoms, non-periodic) and `system_spec`. CGSchNet specs come from
  `cgschnet/native.py`.
- **Tests** (F7): `tests/torch_potentials/native/` with session fixtures (`conftest.py`) and helpers
  (`parity.py`: `openmm_terms`, `assert_parity`, `assert_batch_invariance`, `assert_double_backward`).
  `test_parity.py` parametrises over every force of every fixture system and skips classes without a kernel; each
  kernel ticket removes its skips and adds its own `test_<area>.py` for synthetic cases.
- **Import boundary** (F6): `native/batch.py`, `pairs.py`, `energy.py`, `registry.py`, `kernels/*`,
  `expressions/*` import no openmm (forces are read by duck typing; `system_spec` takes the `System` object).
  `tests/test_packaging.py` pins it.

Done, for every ticket: its Done line holds; its Check passes; `docs/potentials.md` says what the code does; its
heading is marked done in the ticket's own commit.

## How to execute

1. **Checks:** `.venv/bin/ruff check . && .venv/bin/ruff format --check .`; `.venv/bin/pytest -q
   tests/torch_potentials/native -rs` while working; the full `.venv/bin/pytest -q` before committing. Call the
   venv binaries, never `uv run`. Until F5 is done torch is not installed on macOS and these tests skip.
2. **Environment:** the shell exports `VIRTUAL_ENV` for a pyenv Python; prefix `uv` with `env -u VIRTUAL_ENV`.
   After F5: `env -u VIRTUAL_ENV uv sync --inexact --extra simulate --extra prep --extra openmm-potentials --extra
   awsem`. `--extra cgschnet-potentials` syncs on macOS, but `import mlcg` fails (no macOS `pyg_lib` wheel), so
   leave it out there: the cgschnet tests stay cluster-only. `uv.lock` is touched by F5 only.
3. **Rules:** CLAUDE.md applies: nm / kJ·mol⁻¹ everywhere; every constant (incl. `ONE_4PI_EPS0`) in `units.py`;
   no module over 700 lines; ruff rules `E8 E11 E9 F I UP B`; docstrings per `../claude-instructions/python-style.md`;
   do not edit `prep/_vendor/`. Specs are float64; parity runs in float64 (the directory's autouse fixture).
4. **Spec:** `docs/potentials.md` and CLAUDE.md § Torch potentials. A ticket that adds a public name documents it in
   its own commit; Z rewrites the CLAUDE.md rules.
5. **Ticket budget:** 140k tokens per session; split a ticket that would exceed it.
6. **Recording:** one commit per ticket, subject `<ID>: …`, which also appends ` — **done**` to its heading. Review
   fixes are committed as `Review fixes for <ID>`, a clean review as `Review of <ID>: no defects`.

## Order

```
F5 ─ F6 ─ F7 ─┬─ K5   K6   K7 ─ K8                       parallel kernels
              ├─ E5 ─ E6 ─┬─ E7   E8                     parallel
              │           └─ E9 ─ E10   E11                E11 parallel to E9/E10
              ├─ F8 ─ P5 ─ P5b ─ V5 ─ V6                 after K5–K8
              └─ C5 ─ C6 ─ C7                            C7 runs next (decision 36)
   E7–E11 + F8 ─ A4 ─ A5
   E9 E10 E11 K8 ─ P6 ─ P7 ─ Z3
   P7 ─ P8                                                  after C7 (benchmark options)
   P8 ─ P9 ─ P10 ─ P11                                      serial: all edit the pair kernels (decision 37)
   P11 ─ P12                                                after P11's review: both edit energy.py, potential.py
   P12 ─ P13 ─ P14 ─ P15                                    serial (decision 42): all edit docs/potentials.md,
                                                            P14 and P12 energy.py, P15 and P12 build.py
   P15 ─ P16                                                after P15 (CUDA test failures; decision 45)
   P16 ─ P17                                                after P16 (inference_mode caches; decision 46)
```

The run order is F5 F6 F7 K5 K6 K7 K8 E5 E6 E7 E8 E9 E10 E11 F8 P5 P5b V5 V6 C5 C6 A4 A5 P6 P7 Z3 C7 P8 P9 P10 P11 P12 P13 P14 P15 P16 P17.

## Decisions taken; say if you want otherwise

1. **Compile from the OpenMM `System`** (your decision): kernels read force objects, never configs or force-field
   files, so parameter changes need no code. Rejected: reimplementing force fields.
2. **One kernel module per force family, discovered by scanning `native/kernels/`**, so parallel kernel tickets
   share no edited file. Rejected: a central registry list (merge conflicts in every ticket).
3. **Collation key = kernel + hash of per-force constants**; systems whose forces differ in an expression or table
   evaluate in separate groups of the same pass. Rejected: requiring identical force lists across a batch.
4. **Flat `(ΣN, 3)` + `ptr` is canonical**; padded `(B, N_max, 3)` and homogeneous `(F, N, 3)` are adapters.
5. **Parity against live OpenMM**, Reference platform, each force in its own group, float64: energies
   `rtol=1e-7, atol=1e-6` kJ/mol, forces `rtol=1e-6, atol=1e-5` kJ/mol/nm (`torch.testing.assert_close`). Rejected:
   stored reference files (drift silently from OpenMM releases).
6. **Strict coverage:** a force without a kernel, or a periodic system, raises `UnsupportedForceError` naming the
   class; `CMMotionRemover`, `MonteCarloBarostat`, `MonteCarloAnisotropicBarostat`, `AndersenThermostat` contribute
   no term.
7. **Own Lepton parser, no sympy:** exact `step`/`delta`/`select` semantics and no new dependency.
8. **Tabulated functions: `Discrete1D/2D/3DFunction` only**; `Continuous*` raise (nothing in scope uses them).
9. **Spec source = template config + caller topology** (your decision); AMBER with `implicit_solvent: false`
   scores in vacuum (`NoCutoff`), since samples carry no water.
10. **CG maps are selections plus the `System`'s virtual sites**; weighted maps come with Martini (#1).
11. **All pairs within each sample first, cutoff filtering last (P6)** (your decision), behind `pair_list`.
12. **ASE path stays as reference and fallback** (your decision); `build_potential(..., backend="auto")` picks
    native for a non-periodic, fully covered system.
13. **CGSchNet gets a native kernel, `CGSchNetPotential` stays as it is**, checked against it. Rejected for now:
    rebuilding `CGSchNetPotential` on the new batch (783 lines of tests pin it). Overridden for C7's
    excluded-pairs fix only (decision 36).
14. **Benchmark reports only** (your decision); no threshold in tests.
15. **Martini out of scope** (your decision), tracked in issue #1.
16. **Lock fix first** (your decision), so tickets run on the macOS dev machine.
17. **macOS torch by darwin-gated PyPI wheel URLs** (F5 review): a darwin CPU index conflicts with mlcg[cu130]'s
    index pin, so `[tool.uv.sources]` pins torch 2.13.0 arm64 wheels by URL, bumped together with torch. The `+cu130`
    entries keep version, source, wheels and dependencies; their markers only gain `sys_platform != 'darwin'`, which
    evaluates identically on Linux, and that is what "unchanged" in F5's Done means.
18. **Sparse collation contract** (F6 review), binding on every kernel ticket: a group's `particle` tensors span the
    whole batch `(ΣN, …)`, zero for samples without the group, so a kernel never assumes zero parameters mean zero
    energy. Any all-pairs or per-particle sum (K7, K8, E9, E10, E11, C6) restricts itself to the group's samples:
    `pair_list(batch, exclude=term.pairs[...], samples=term.samples)` for pairs, a mask on `term.samples` for
    single-particle terms. A kernel returns `(B,)` by `index_add` over `term_batch` or `particle_batch`, zero for
    absent samples. A key repeated within one system makes a separate group `<key>#n` (the n-th occurrence per
    system), so kernels never merge two forces of one system. Kernel modules in `native/kernels/` must not claim
    the same `FORCE_CLASSES` (discovery raises); `register_kernel` may override. Import-boundary tests block openmm
    on import, since mdtraj loads it whenever installed.
19. **Parity harness contract** (F7 review), binding on every kernel ticket: `assert_parity(system, pos,
    class_name=None, spec=None)` takes the OpenMM `System` (the class subset needs it) and compares in particle
    space: `pos` is `(n_particles, 3)`, the subset keeps virtual sites and OpenMM places them from their parents, so
    the default spec is `system_spec(subset)` with `source=None`. A source-mapped spec (`build_spec`, AWSEM beads) is
    checked by comparing its energy with `system_spec(system)` on the mapped positions, not by passing it to
    `assert_parity`. `test_force_parity` also runs `assert_double_backward` on each class subset with terms
    (conformer 0), so a kernel ticket's cases cover second derivatives, not only the fully covered systems. Tolerances:
    parity as decision 5 on all four conformers, the near-clash included (no loosening for stiff terms; a kernel
    that misses there is wrong, not the bar); double backward `rtol=1e-4, atol=1e-2` against a central difference
    of step 1e-6 nm on conformer 0 only, since a cutoff, switch or `step` boundary within 1e-6 nm makes the
    difference meaningless; batch invariance `1e-9` (summation order only). Fixture systems are built in
    `parity.py` (`build_fixture_systems`, cached per process) because collection parametrises over them.
20. **Bulky per-force tables live in `meta`** (K6 review): a table shared by a force's terms (CMAP patch
    coefficients, `Discrete*` values) goes into `meta`, so it is hashed into the key and held once per group;
    `params` carries only each term's index or offset into it, since per-term copies would scale with M·B
    (~640 MB for CMAP at B = 256). `collate` leaves `meta` on the host, so a kernel converts it per call (~1 MB per
    step for amber19's CMAP on GPU); if P7's `--device cuda` run shows that copy, move `meta` arrays once in P5's
    per-device batch cache, not in the kernels.
21. **Unsupported configurations skip, kernel tickets clear their skips** (K7 review): `test_force_parity` compiles
    the class subset before comparing and skips with the `UnsupportedForceError` message when a kernel exists but
    rejects that force's configuration (K7's kernel and `CutoffNonPeriodic` until K8), so the `-rs` skip list stays
    the to-do list per configuration. The price is that a kernel wrongly raising on a fixture skips instead of
    failing, so every kernel ticket's Done includes "`-rs` lists no skip naming its class on the fixtures it covers",
    and the Goal's "no skipped parity case" is the backstop. Constants carry OpenMM's own digits
    (`ONE_4PI_EPS0 = 138.93545764438198`, not 138.935456), and a feature the kernel does not compile (parameter
    offsets, global parameters affecting a force) raises `UnsupportedForceError` rather than being dropped. One
    `NonbondedForce` is one term (per-particle `charge, sigma, epsilon`, exceptions indexed, all exception pairs in
    `pairs["exceptions"]`); K8 adds cutoff, `ε_rf` and switching distance to `meta`, so they enter the key.
22. **Expression compiler contract** (E5 review), binding on E6–E11: `compile_expression(text, functions)` returns a
    `CompiledExpression`, called with `{name: tensor | float}` (extra entries of any shape allowed) and listing its free
    names in `.variables`, which a kernel uses to decide which per-term, per-particle and global values to supply.
    `meta` holds the expression *text* (hashed into the key), never the compiled object; a kernel compiles it at
    evaluation, cached by text. Definitions resolve in any order and cycles raise (a superset of Lepton). `step` and
    `delta` follow IEEE at `-0.0` (1), where OpenMM's Reference platform answers 0 (also for `step(-y)` at `y = 0`):
    measure-zero for geometric inputs, so no parity case sits there. `select` with a vector condition costs a host
    sync per call (it inspects which branches are taken, to keep unchosen singular branches out of the gradient);
    accepted under "no speed thresholds", and P7's `--device cuda` run reports it (GBn2's `select` is the hot one).
23. **Geometry functions and shared geometry** (E8 review), binding on E9–E11 and every later kernel: `norm`,
    `angle` and the signed `dihedral`/`dihedral_points` live in `native/geometry.py` (torch only), which kernels and
    `expressions/` import; `expressions/` never imports from `native/kernels/`, and no module imports another's
    private helper. `compile_expression(text, functions, particles=k)` lowers `distance/angle/dihedral` of the
    particle names `p1..pk` into `pointdistance/pointangle/pointdihedral` of `x1, y1, z1, ...` at compile time, so
    `.variables` lists coordinates; the point functions are built-ins for every expression (a superset of Lepton,
    as decision 22 allows). E9 and E10 read only `r` and pass no `particles`. E11's particle names are `d1..d3,
    a1..a3`, which `particles=k` does not cover: E11 generalises the parameter to also accept a sequence of
    particle names (an `int` keeps meaning `p1..pk` with coordinates `x1..zk`), each lowered to coordinate
    variables of its own (e.g. `xd1, yd1, zd1`), rather than computing geometry outside the compiler.
24. **Custom nonbonded pair semantics follow Reference** (E9 review), binding on E10, P6, A5 and every later
    kernel that builds pairs: a pair in several interaction groups counts once per group (Reference and CPU both
    do; a pair in `set1 ∩ set2` of one group counts once). Particle `1`/`2` of an asymmetric expression is
    Reference's order: with groups the `set1` member (the lower index when both orders qualify); without groups
    the lower index under `NoCutoff` and the higher one under `CutoffNonPeriodic`. The CPU platform reverses
    both no-group orders, so the assignment has no physical meaning and only an asymmetric expression sees it;
    P6's cutoff filtering must keep `custom_nonbonded`'s orientation and per-group repetition unchanged. A name
    that is both a per-particle and a global parameter raises (Reference and CPU resolve the bare name
    differently); a global named like a suffixed parameter (`a1` beside per-particle `a`) loses to the
    parameter, as on both platforms. The long-range correction is periodic-only and ignored. A5: the AWSEM
    engine's only `CustomNonbondedForce` is `excl_term` (symmetric in its particles, disjoint groups, cutoff equal
    to `r_excl`), so none of these orders reaches AWSEM's forces; its contact and burial terms are `CustomGBForce`
    (E10), which measures its own particle order against Reference the same way.
25. **`CustomGBForce` follows the energy, not Reference's forces** (E10 review), binding on A5, Z3 and every later
    kernel: OpenMM's Reference (and CPU) platform returns forces that are not the gradient of its own energy for a
    single-particle value free of the pair value (`z = 3*a`) or three single-particle values deep (measured: 0.7
    kJ/mol/nm off a central difference of Reference's own energy, on both platforms). The kernel returns the
    autograd gradient of the energy, which equals Reference's energy, and those chains are checked by
    `gradcheck`, not by force parity. The Goal's force-by-force parity is unaffected: OBC2 and GBn2 (pair `I`, one
    single value `B` of it) and AWSEM's contact and burial forces (one pair value `rho`, energy terms reading it;
    `z_dependent=False`, so no coordinate in a single-particle expression) are one level deep and pass parity.
    More than one pair value, or a pair value after a single one, is a superset of OpenMM (which allows one pair
    value, first) and is checked against a direct numpy sum. A coordinate `x, y, z` in a single-particle
    expression raises `UnsupportedForceError` (strict coverage; nothing in scope uses it). A fixture whose
    double-backward central difference straddles a `step` jump (decision 19's caveat) may take a smaller step in
    `test_parity.DOUBLE_BACKWARD_STEP`, with a comment naming the jump, instead of a new conformer or a pair
    filter: villin-amber14-gbn2 uses 1e-7 nm because its nearest pair sits 8.3e-7 nm from GBn2's neck cutoff
    `step(radius1+radius2+neckCut-r)` on conformer 0 (fixed fixture, so the margin is fixed); the tolerances stay.
    A conformer swap would hide the jump only by luck, and a pair filter cannot act on a whole-system difference.
26. **`CustomHbondForce` pairs, exclusions and degenerate geometry** (E11 review), binding on A5, P6 and every later
    kernel that builds bipartite pairs: exclusions are a dense `params["excluded"]` `(M, n_acceptors)` bool (donor rows
    used) with `n_acceptors` in `meta`, so systems with another acceptor count form another group. Accepted: AWSEM's
    hydrogen-bond forces (`beta_term_1/2/3`; `helical_term` is a `CustomCompoundBondForce`) add no exclusions and
    carry `nres x nres` `Discrete2D` tables in `meta`, so they already split by sequence and the acceptor count adds no
    group; for villin the mask is ~2.4 kB per sample (~0.6 MB at B = 256), well below the Md x Ma bipartite pairs
    the kernel builds before its cutoff (decision 11). `custom_hbond` does not call `pair_list`: P6 filters its
    bipartite build in blocks inside the kernel (or a bipartite helper in `pairs.py`), keeping `r < r_c` on `d1-a1`
    only and the exclusions by list index. Degenerate geometry (a distance between two identical particles, a
    collinear angle or dihedral) is undefined in OpenMM (Reference returns NaN forces or an arbitrary dihedral) and
    is not a parity case; the kernel follows `native/geometry.py`'s conventions there. AWSEM's beta terms read only
    `distance` between distinct particles (also when a donor and an acceptor of one residue share atoms), so A5's
    parity does not reach it.
27. **Scoring never defaults a data root** (F8 review), binding on A4, P5 and every later `scoring_system`:
    `build_spec` resolves the root by the usual precedence (`data_root` > `MD_DATA_ROOT` > workspace > config) and,
    when none is set, hands the engine `data_root=None`, never the working directory; `config.resolve(None, rel)`
    raises the "No data root" `ValueError`, an absolute path passes. So a `scoring_system` may read inputs it
    resolves through `config.resolve` (A4: AWSEM's `memory_pdbs`, and `parameters_dir` as given) and fails loudly
    without a root rather than reading from the cwd; it never reads `input_pdb` (the caller's topology replaces
    it). A4 also tests what F8 could not: `spec.n_input == topology.getNumAtoms()` and `spec.source` as the
    all-atom index per bead (`-1` for the N/C/H sites), set by `build_spec` whenever `source` is not `None`. P5:
    `build_potential(backend="auto")` routes only configs `build_spec` scores as the config means (AMBER implicit
    solvent); an explicit-solvent config stays on the ASE path, since `build_spec` would score it in vacuum
    (decision 9), and the native branch passes `data_root` through without requiring one. *Superseded in part
    by decision 28:* F8's unconstrained `scoring_system` made "AMBER implicit solvent" score as the config means
    only for `constraints: none`; once `build_spec` follows `config.constraints`, every AMBER implicit config
    (any constraints) is scored as it means, which is what P5's routing assumed.
28. **`build_spec` follows the config's constraints; unconstrained scoring is an opt-in** (P5 review, your
    decision), binding on P5b, A4 and every later `scoring_system`. You mean to remove the ASE backend later, so
    the fix lives in the native path, not in auto routing. P5 routed `constraints: hbonds` configs to an
    unconstrained spec that counts the X-H bond springs the engine's constrained system leaves out (+123.9 kJ/mol
    on perturbed ala2 GBn2 against the ASE potential on Reference), which broke
    `../simulations/scripts/aa_forces.py` `check_against_potential` (it compares `build_potential` with
    `build_calculator` forces of the same config). Now `AmberEngine.scoring_system` builds with
    `constraints=resolve_constraints(cfg.constraints)` and OpenMM's default `flexibleConstraints=False`, so the
    `System` drops exactly the terms `createSystem` drops: with `hbonds` the X-H bond terms, with `allbonds` every
    bond term from `HarmonicBondForce`; OpenMM's `HAngles` (all bonds plus the angle terms H-X-H and H-O-X)
    is not a value of `AmberConfig.constraints` and is followed for free if one is added. The `System`'s
    constraints are not energy terms and `system_spec` ignores them; positions are not projected (OpenMM's
    `getState(getEnergy=True)` does not project either), so native equals ASE for every AMBER implicit config.
    F8 made scoring unconstrained (Finding 5, F8's risk "`constraints: hbonds` leaks into scoring") for scoring
    samples whose X-H bonds vary, i.e. potentials and forces that need those degrees of freedom (the multiscale
    ala2 notebook, force-matching data); that use is served by the opt-in: `build_spec(..., constraints="none")`
    and `build_potential(..., constraints="none")` (`None`, the default, takes the config's value) override
    `config.constraints` for one call, for both routes alike, so `backend="ase"` with the same override agrees
    with native. A config whose model has no `constraints` field (AWSEM, CGSchNet) raises `ValueError` on a
    non-`None` override; an unknown value raises through the config's validation. `backend="auto"` therefore
    keeps routing every AMBER implicit config to native, and `aa_forces.py` holds again unchanged. This replaces
    the Goal's and the Brief's "no constraints" for `build_spec`: no constraint *terms* are added and no atoms,
    and the energy follows the config's constraints. Removing the ASE backend is later work, outside this plan.
29. **Virtual hydrogens: heavy-atom input, hydrogens placed at constrained geometry** (your decision), binding on
    V5, V6. For a generator that samples heavy atoms only, `pot = build_potential(topology, config,
    hydrogens="virtual")` returns a `PotentialLike` whose input is the heavy atoms: `pot(x_heavy)` maps
    `(F, N_heavy, 3) -> (F,)` (and `(N_heavy, 3)` to a scalar), `pot.forces(x_heavy)` returns the forces on the heavy
    atoms with the hydrogens' forces carried back by the chain rule, `pot.place(x_heavy) -> (F, N, 3)` gives
    full-atom positions for writing structures, and `pot.input_atoms` (long, ascending) holds the heavy-atom indices
    into the full topology and fixes the input order. `hydrogens=None` (the default) keeps today's behaviour.
    `topology` is always the full topology (with hydrogens); heavy = every atom whose element is not hydrogen.
    Accepting a heavy-only topology (adding H from OpenMM templates at build time) is later work.
    **`HydrogenPlacement`** (V5, `torch_potentials/hydrogens.py`, torch only, the `System` read by duck typing): a
    module mapping heavy-atom positions to full-atom positions, built once from the scoring `System` and the
    topology. The bond graph comes from the topology's bonds; per hydrogen it stores a parent heavy atom and two
    frame atoms; the X-H length is the bond's `r0` in `HarmonicBondForce`, or the constraint length where the config
    constrained it, and the angles are the force field's own `HarmonicAngleForce` θ0, so the geometry is read from
    the same force objects as the kernels (decision 1) with no external templates. Smooth and twice differentiable
    away from degenerate frames, batched over frames. **`MappedPotential(inner, placement)`** (V6,
    `torch_potentials/mapped.py`): `E(x) = inner(placement(x))`, itself a `PotentialLike` over any `PotentialLike`; on
    the ASE backend the gradient is a vector-Jacobian product of the full-atom forces (first derivatives only), on
    the native backend it is twice differentiable. **Rotatable groups** (methyl, hydroxyl, amine, water):
    `rotors="staggered"` (a fixed geometric rule) is the only value in this plan; `rotors="minimize"` is later work,
    GitHub issue #2. A water hydrogen has no heavy frame atom, so no rule fixes its orientation: V5 raises
    `ValueError` for a hydrogen whose parent has no heavy neighbour (scoring is non-periodic and samples carry no
    water). **Constraints:** placed at `r0`, the X-H bond terms sit at their minimum and contribute zero, so
    `constraints: hbonds` and `constraints="none"` give the same energy (consistent with decision 28); `allbonds`
    also drops the heavy-atom bond terms and differs, as it does today. **Scope:** `engine: amber` (amber14, amber19,
    charmm36 force fields); AWSEM, CGSchNet and every other engine raise `ValueError` (no explicit hydrogens or no
    scoring system). The hydrogens stay ordinary atoms of the `System`, not OpenMM virtual sites, so this does not
    depend on A4. Nothing like it exists yet: `sampling/resample_h_bonds.py` and `ResampledBondPotential`
    (`resampled.py`) slide *existing* hydrogens along their bond axis, `sampling/equilibrate_h_bonds.py` samples
    them in OpenMM, and `Modeller.addHydrogens` (used by `AmberEngine.build_system`) places them from templates in
    numpy; none maps heavy atoms to hydrogens differentiably. Rejected: OpenMM virtual sites (they would change
    the engine's `System` and wait for A4); a heavy-only `System` (the force fields in scope are all-atom).
30. **Modeller comparison of `HydrogenPlacement`: villin re-protonated, bound 0.03 nm** (V5 review), binding on V6
    and any later placement change: V5's Done compared placed hydrogens with "the fixture's own
    (`Modeller.addHydrogens`)", but villin's input (`openmm/app/data/test.pdb`) carries hydrogens from an MD snapshot,
    which `addHydrogens` keeps unmoved, so villin's fixture hydrogens are thermal (H angles 3.4 degrees mean, 16.6
    max from θ0) and the 0.045 nm V5 measured against them says nothing about the rule; the placed hydrogens have
    lower bond, angle and torsion energy than the fixture's (amber14: angles 717 vs 1262 kJ/mol) at equal
    non-bonded energy. With villin's hydrogens stripped and re-added by `Modeller.addHydrogens` (CPU platform),
    the deviation is at most 0.025-0.026 nm (median 0.006 nm) on amber14, amber19 and charmm36, largest on backbone
    NH and methine CH: Modeller minimises the new hydrogens in the full force field, non-bonded terms included,
    which the geometric rule of decision 29 leaves out by design. The test therefore keeps 0.02 nm on ala2
    (measured 0.004 nm, its hydrogens are Modeller's) and checks villin at 0.03 nm against the re-protonated
    structure; the xfail is gone. Rejected: loosening the bound against the thermal hydrogens (it would test the
    snapshot's noise) and minimising the hydrogens in the placement (that is `rotors="minimize"`, issue #2, and
    would leave decision 29's geometry).
31. **Where the virtual-hydrogen placement is read from** (V6 review), binding on Z3 and any later
    `build_potential` route: `_scoring_system(config, topology, positions, data_root, quiet)` returns
    `(BuiltSystem, source, openmm_topology)` (V6 step 2 said `-> BuiltSystem`; `source` and the converted topology
    are what `_compile_spec` needs, so the triple is kept) and the private `_compile_spec(built, source, topology)`
    turns it into a spec; `build_spec` is the two in sequence, and `_build_native_potential` calls them directly so
    the placement reads the very `System` the spec compiles. The ASE route builds the scoring `System` a second time
    for the placement only, because `build_calculator`'s `System` comes from the config's `input_pdb` (and may carry
    solvent), not from the caller's topology; the extra build is once per `build_potential` call and accepted. The
    auto-fallback test patches `_compile_spec`, the seam `build_potential` now goes through. Villin on the ASE route
    is not in the suite, since the ASE calculator needs a villin `input_pdb` the fixtures lack and a Reference
    evaluation of villin is slow on the dev machine; measured once in review (villin written as `input_pdb`, amber14
    GBn2, two conformers): ASE and native mapped energies equal to the printed digits, forces within 3.9e-9 kJ/mol/nm.
32. **The CGSchNet kernel's keys, registration, device moves and exclusions** (C6 review), binding on P7, Z3 and
    any later CGSchNet route: one `TermSpec` per model term with `id(module)` in the key is accepted, since keys are
    never stored and every spec holds its module in `meta`, so the id cannot be reused while the spec lives.
    `cgschnet/native.py` registers itself on import and stays the only place that does: every producer of a
    `cgschnet` term (`cgschnet_spec`, `cgschnet_spec_from_template`) lives in that module, so any process holding
    such a spec has imported it; a spec unpickled in a fresh process is not supported (nothing stores specs). The
    in-place `module.to(device, dtype)` at evaluation is accepted: `CGSchNetPotential.to` moves the same shared
    modules in place, and a caller mixing devices on one model pays the moves, which P7 reports if it matters. A
    radius-graph term carries the template's mlcg 0.3.0 `excluded_pairs` as `pairs["excluded"]` with
    `excluded_order` in the key, because the group's template is the first system's and its pairs would otherwise
    exclude sample 0's indices in every sample (confirmed against mlcg 0.3.0's `StandardSchNet(excluded_order=2)`:
    0.31 kJ/mol off on the second sample). The real-`AtomicData` path (`copy.copy`, attribute assignment and `del`
    on the copy, `ptr`-sized scatter) was checked once in review against mlcg 0.3.0 from uv's cache with
    `pyg_lib.ops.radius` stubbed: a heterogeneous batch of `StandardSchNet`, `HarmonicBonds` and `HarmonicAngles`
    equals `CGSchNetPotential` per system to 1e-12, both sample orders, and the template is left untouched; the
    suite keeps the fakes, since mlcg does not import on macOS.
33. **openawsem compatibility shims and the beta-table working directory** (A4 review), binding on A5 and every
    later AWSEM change: openawsem 1.1.1 is fixed up in `engines/awsem.py` only, never in `uv.lock`, `pyproject.toml`
    dependencies or the installed package (your decision for Biopython; the rest is the same kind of fix: a name
    openawsem uses but its installed dependencies no longer provide). `_patch_openawsem_imports()` (Biopython's
    `three_to_one`/`one_to_three`, an empty `imp` on Python 3.12; idempotent, leaves existing names alone) runs
    before every `import openawsem`, and A5 may call it in its tests as `test_awsem.py`'s `villin` fixture does.
    `PDBParser` and `itertools.product`, which `templateTerms` uses without importing, are supplied by `_forces`
    just before the associative-memory term, so that term now builds (the `pyproject.toml` comment that said it
    raises `NameError` is updated). The parameters directory is a pure function of the config: `parameters_dir`
    made absolute against the caller's cwd, else openawsem's own `parameters/` (its `config.ini` names none); the
    old write to the global `openawsem.data_path.parameters` is gone (nothing in openawsem reads it, and it leaked
    one config's directory into the next config built in the same process). openawsem's `read_beta_parameters`
    opens `anti_HB`, ... cwd-relative and takes no path, so the three `beta_term_*` calls, and nothing else, run
    under `_working_directory(param_path)` (absolute path, cwd restored in `finally`), in `build_system` and
    `scoring_system` alike: the review found A4's chdir around the whole force list broke a relative
    `parameters_dir` (contact tables opened twice-relative) and a relative data root for `memory_pdbs`
    (`abspath` taken inside the parameters directory). `build_system` thus no longer needs a cwd holding the
    tables; before, it raised `FileNotFoundError` with `use_beta` (the default) from any other directory, so a run
    whose cwd held its own tables now reads `parameters_dir`'s instead, which is what that field means. The
    working directory is process-wide: building AWSEM systems from two threads at once is unsupported
    (md-simulations builds no system off the main thread; pytest-xdist workers are processes). Rejected:
    replacing `read_beta_parameters` or the module's `open` (a copy of openawsem code or a patched builtin, both
    also global), and a lock (it would not protect other threads' cwd-relative paths). Only average virtual sites
    (`TwoParticleAverageSite`, `ThreeParticleAverageSite`, real parents) are compiled, which is all AWSEM uses;
    `CollatedSystem.virtual_sites` is one batch-wide dict with `ptr`-offset indices (no consumer read the old
    per-spec list).
34. **Virtual-site rows in the parity harness** (A5 review), binding on every later `assert_parity` caller with
    virtual sites: OpenMM 8.5.2's Reference platform spreads a site's force onto its parents and also leaves it on
    the site's own row (a `TwoParticleAverageSite` with weights 0.5/0.5: of -10 kJ/mol/nm on the site, -5 goes to
    each parent and the site row still reads -10), while the native gradient with respect to a site's row is identically zero, since the site is
    placed from its parents. `openmm_terms` therefore zeroes the site rows of Reference's forces; parent rows are
    compared unchanged, and a native leak into a site row still fails. This refines decision 19 (the subset keeps
    its virtual sites, which OpenMM places) rather than changing it; `test_reference_places_virtual_sites` pins the
    spread values and `assert_parity` on that system. Measured on villin's AWSEM bead system, each force alone on
    all four conformers: parent rows within 4.0e-12 kJ/mol/nm of Reference with or without the zeroing, Reference's
    site rows up to 6.3e3 kJ/mol/nm, native site rows exactly 0. A4's force parity
    (`test_scoring_matches_openmm_energy_and_forces`) was real but did not go through the harness: it compares input-atom rows, which drops the
    site rows the same way; before A5 no fixture system had a virtual site, so the harness had never met one.
35. **Cutoff pair blocks: whole samples, `BLOCK = 2**20`, detached selection** (P6 review), binding on P7, Z3 and
    every later pair-building kernel: `pair_list` and `custom_hbond` build candidates in runs of whole samples
    (donors for `custom_hbond`) of at most `block` pairs, filter each run (exclusions, then `r < r_c` on detached
    positions) and concatenate the kept pairs; a kernel recomputes `r` from `pos` for the returned pairs, so the
    graph and its second derivative are untouched (membership is piecewise constant). Filtering before
    `custom_nonbonded`'s `_group_pairs` or its swap keeps decision 24's orientation and per-group repetition, since
    the distance of a pair does not depend on its order or group; `custom_hbond` keeps decision 26 (`|d1 - a1|`,
    exclusions by list index). `2**20` is accepted: about 100 MB of temporaries per run (indices, owner, gathered
    positions), six villin samples (~170k pairs each) per run, so B = 256 is ~43 runs per pair kernel, a loop cost
    P7's benchmark shows if it matters. A sample is never split, so the peak is max(one sample, one block) plus
    the kept pairs: bounded at the Goal's batch sizes for its systems (villin, ala2, AWSEM beads) and independent
    of B, but a single sample above ~1450 particles exceeds the block and grows as n² (~1.3 GB of temporaries
    estimated at 5000 particles), no worse than before P6. Accepted, since the Goal names no system that large;
    splitting a sample's `triu` by row ranges (row-major order is preserved) is the remedy if one appears.
    Without a cutoff the full list is still concatenated (decision 11). The peak-memory test bounds the largest
    single tensor at `3 × block` elements (a run's gathered `(P, 3)` positions), a proxy for the live peak, which
    is a constant multiple of the block.

36. **Review recommendations confirmed; `CGSchNetPotential`'s excluded pairs are fixed** (your decision, after
    the A4, V5, E9 and C6 reviews): (a) the openawsem fixes beyond `three_to_one` stay, i.e. `one_to_three`, the
    empty `imp` on Python 3.12, the parameters-dir fallback, the `PDBParser`/`product` names for `templateTerms` and
    the chdir narrowed to the `beta_term_*` calls, and `build_system` reads the beta tables from the parameters
    directory (decision 33); (b) `HydrogenPlacement.place()` may swap the IUPAC labels of methylene hydrogens
    (HB2/HB3 and the like) relative to the input names: accepted, since both sit at constrained geometry and
    energies do not depend on the label (decisions 29, 30); (c) the strict check that raises when a name is both a
    per-particle and a global parameter of a `CustomNonbondedForce` stays (decision 24). Decision 13 is overridden
    for one fix only, C7: `CGSchNetPotential._static_batch` offsets mlcg 0.3.0's `excluded_pairs["index_mapping"]`
    per frame exactly as it offsets the neighbour lists (Finding 9), keeping `excluded_order` and every other key,
    with no change to the class's interface or to its existing tests. Rejected: rebuilding `CGSchNetPotential` on
    the native kernel (decision 13 still holds), and raising for `excluded_order > 1` (real checkpoints use it).

37. **Native performance: cache the pairs, then measure compile and mixed precision** (your decision, after P8's
    cluster run), binding on P9–P11. Measured on an RTX 4060 (8 GB, torch 2.13+cu130), mixed ala2/villin
    AMBER14+OBC2, NoCutoff, B = 1/64/256, s/step: native float64 0.0054/0.102/0.429, float32 0.0082/0.066/0.300,
    ASE (OpenMM CUDA) 0.0003–0.0010/0.029/0.112. Peak MiB float64 1456 (B = 64), 5846 (B = 256, near OOM);
    float32 800/3206. max |dE| vs ASE: float32 ~0.2 kJ/mol, float64 ~1e-2. CUDA profile (float64, B = 64, 3
    steps, ~100 ms/step, GPU-bound: self CPU 320 ms vs self CUDA 308 ms): ~40 % elementwise (mul, sub, div, pow,
    neg, add), ~30 % gather/scatter (index, index_put, indexing_backward, index_add), ~25 % sort/unique
    (radix_sort, `aten::sort`, `aten::_unique`, from `isin` exclusion filtering and `unique` in the pair build,
    recomputed every call); the Mac CPU profile agrees (`aten::sort` 35 % inside `aten::isin`). Root cause: the
    all-pairs tensors are materialised (decision 11) and the pair list is rebuilt on every call; float64 is not
    the main cost. Consequences: (a) **P9:** a collated batch's pair lists are constant without a cutoff, so they
    are computed once and kept on the `CollatedTerm` (a `cache` dict, not part of the collation key), which serves
    `NativePotential`'s per-(F, device, dtype) cache and any caller that reuses a `CollatedSystem` (the
    benchmark); with a cutoff only the exclusion filtering is cached and the distance selection stays per call
    in decision 35's blocks. (b) **P10:** `torch.compile` is an opt-in experiment; whether it becomes the default
    is the user's call after the CUDA run. (c) **P11:** `precision="mixed"` evaluates the four pair kernels in
    float32 from float64 distances and accumulates energies (and, through autograd's gathers, forces) in
    float64, as OpenMM's mixed mode; the default stays float64 and decision 5's tolerances apply to it only.
    (d) A fused, tiled pair kernel that never materialises the pairs is the remedy for the remaining
    elementwise/gather share; it is issue #3 and out of this plan. P9 alone is not expected to reach ASE's
    times; it removes the ~25 % sort/unique share and the per-call host syncs. Rejected: switching the default to
    float32 (0.2 kJ/mol error, under 2x gain), and a neighbour-list rewrite before the cache is measured.

38. **The benchmark takes the cutoff path; the pair cache never sorts and never keeps inference tensors**
    (review of P9). Decision 37 called the benchmark system NoCutoff, but `AmberEngine.scoring_system` builds
    implicit solvent with `CutoffNonPeriodic` at `nonbonded_cutoff` (1.0 nm), so every benchmark and profile
    number is the cutoff path: the distance selection (and its `nonzero`) stays per call, and the interleaved
    ala2/villin batch forms runs out of sample order. P9 still sorted those kept pairs on every call
    (`aten::sort` 12 % of the B = 64 CPU profile); `pair_list` now restores sample order by a counting placement
    (`bincount`, `cumsum`, one scatter; 4x faster than the argsort at 5.4 M candidates), and no sort, unique or
    `isin` remains in a second pass. `energy` gives the kernels a throwaway cache under `torch.inference_mode`,
    since a list cached there made a later autograd pass raise. `custom_hbond` under a cutoff caches its
    exclusion-kept rows only when they fit one block and otherwise rebuilds them per call by indexing (no sort
    or `isin`), so the cache stays within P9's one-block memory bound. A NoCutoff benchmark (`implicit_solvent`
    off) would show the fully cached list; it is not added. Consequence for P10: the compiled region sees the
    cutoff path's data-dependent pair count on the benchmark, so its recompile count is measured there.

39. **`compile=True`: compiler failures only fall back, a raised recompile limit, not in `build_potential`**
    (review of P10), binding on P11. (a) The eager fallback stays, since torch 2.13's CPU inductor fails on
    every kernel at B = 1 and a single frame must still evaluate, but it catches only
    `torch._dynamo.exc.TorchDynamoException` (inductor's `BackendCompilerFailed`, dynamo's internal errors) and
    stays keyed per (kernel, device type, batch size) with its one `RuntimeWarning`; any other exception is the
    kernel's own and propagates without marking the kernel eager. Raising instead was rejected (B = 1 would be
    unusable with `compile=True`), and narrowing to B = 1 was rejected (the same inductor bug class can hit other
    shapes on other devices). (b) On a mixed ala2/villin batch `custom_gb`'s `_gather` and `_evaluate` frames
    (split off by the `pair_list` and guarded-`select` graph breaks, guarded on each expression's variables)
    recompile about ten times, past dynamo's default limit of 8, after which they ran eagerly; that would have made
    the CUDA measurement understate compilation. Compiled calls now run under
    `torch._dynamo.config.patch(recompile_limit=64)` (`energy.RECOMPILE_LIMIT`), pinned by a test that sees no
    "recompile limit exceeded" on that batch. CPU times are unchanged within noise (B = 64 0.85, B = 256 6.8
    s/step). Removing the graph breaks (compiling whole kernels with the pair list as an input, or a
    sync-free `select`) is not done here; it belongs with issue #3 if the CUDA run shows compile worth pursuing.
    (c) `build_potential` takes no `compile` argument while compile is an experiment;
    `NativePotential(build_spec(config, top), top, compile=True)` is the documented way to try it. If the user
    makes compile a default or an option after the CUDA run, it is passed through `build_potential` then.

40. **Per-term energies: a `TermLabel` per OpenMM force, reported per sample, outside the collation key** (your
    decision: the feature; the representation below is the planner's), binding on P12. (a) `spec.TermLabel` is a
    frozen dataclass `(index: int, kind: str, name: str, group: int)`: the force's position in
    `System.getForces()`, its OpenMM class name, `Force.getName()` (OpenMM defaults it to the class name; neither
    the AMBER force fields nor openawsem set one) and `getForceGroup()`. `str(label)` is `"<index>:<kind>"`, plus
    `":<name>"` when the name differs from the class (`"14:CustomHbondForce"`, `"2:NonbondedForce:elec"`). The
    index is what tells AWSEM's three `beta_term_*` `CustomHbondForce`s apart (one kernel, no names) and makes
    labels unique per system; the string is the dict key, printable and loggable to a tracker as is, and the
    fields serve group selection without parsing. Rejected: a bare string (selection by group would parse it),
    the dataclass as the dict key (callers index by text), `getName()` alone (not unique, and uninformative for
    AMBER and AWSEM). (b) `system_spec` sets the label on what force `i`'s kernel returns (every kernel returns at
    most one `TermSpec` per force, so one label names one term per system; no kernel is edited).
    `TermSpec.label` defaults to `None`, so hand-built specs keep working; an unlabelled term reports under its
    group name and counts as force group 0. CGSchNet terms get `TermLabel(<position of the term in the model's
    terms before pruning>, "cgschnet", <term name>, 0)`, so a prior keeps its label in a molecule where another
    is pruned. (c) `term_key` still hashes `meta` only, so collation, decision 3 and P9's caches are unchanged
    and identical forces of different systems keep sharing a group whatever their index. Such a group reports
    per sample: `CollatedTerm.labels` (made by `collate`, not compared) maps each member's label to the sorted
    samples carrying it, and the group's `(B,)` energy goes to each of its labels masked to those samples. So
    entry `b` of a label's tensor is sample `b`'s energy of the force with that label and 0 for samples without
    it; a label met in two groups (one force position, different constants across systems) is summed, since a
    sample has at most one term per label. Rejected: one merged label naming every source (the key would change
    with the batch's composition), labels in the key (more groups and kernel calls for no gain). (d) API:
    `energy_terms(pos, collated, *, compile=False, groups=-1) -> dict[str, Tensor]` beside `energy`, both on one
    per-group loop; `energy` keeps its return type and gains only `groups=-1`, whose default path is today's.
    Rejected: `energy(..., by_term=True)` returning a tuple (a union return type for every caller and for
    dynamo). `NativePotential.energy_terms(positions, groups=-1)` gives `()` entries for `(N, 3)`, `(F,)` for
    `(F, N, 3)`; `MappedPotential.energy_terms` places the hydrogens and calls its inner potential's, and raises
    `TypeError` naming `backend="native"` when the inner one has none (ASE). `groups` reads as in
    `build_calculator`: `-1` all, an int bitmask or a set of indices; a member whose `label.group` is not
    selected contributes nothing and a group with no selected member is not evaluated. Only forces that compile
    to a term have an entry (`CMMotionRemover` and empty forces do not; OpenMM gives them 0). Forces per term are
    the caller's: one `torch.autograd.grad(terms[k].sum(), x, retain_graph=True)` per term, documented, no
    helper. `compile=True` and `precision="mixed"` need no change, since the per-group energies are what
    `_kernel_energy` already returns. `build_potential` still routes `groups != -1` to ASE (`_native_gap`; only
    its message changes): routing it natively changes a default, which is the user's call after P12.
41. **Mixed precision: the evaluation dtype is a `CollatedTerm` field, not read off the parameters** (review of
    P11; binding on later kernels). `collate` sets `CollatedTerm.dtype` to the floating dtype it gave the group
    (`pair_dtype` for `PAIR_KERNELS`, else `dtype`), and the pair kernels read `term.dtype`. P11's
    `parameter_dtype(default)` looked for a floating `particle`/`params` tensor and fell back to `pos.dtype`, so
    a pair group without one (AWSEM's interaction-group `CustomNonbondedForce`: only boolean `set1`/`set2`) ran in
    float64 under `"mixed"`. A new pair kernel joins `PAIR_KERNELS` and reads `term.dtype`. Also settled:
    `custom_gb._gather` keeps casting computed values to `term.dtype` (keeping them float64 changes the GB error
    by under 10% either way, measured); the near-clash conformer is held to a relative tolerance (measured 9.1e-7,
    asserted 2e-6); CPU timings of float64 and mixed run back to back and `compile=True` with mixed (agrees with
    eager mixed to 1.5e-5 kJ/mol) are in docs/potentials.md.
42. **After the CUDA run: a sync-free `select`, `index_select` gathers, `compile=` on `build_potential`** (your
    decision, after the user's CUDA run of P9–P11), binding on P13–P15. Measured on the RTX 4060 (8 GB), mixed
    ala2/villin AMBER14+OBC2 (`CutoffNonPeriodic`, 1.0 nm, decision 38), native s/step at B = 64 / 256 (ASE
    0.029 / 0.112), peak MiB in brackets: float64 0.088 / 0.360 (1463 / 5854); mixed 0.063 / 0.265 (895 / 3569);
    float32 0.052 / 0.230 (805 / 3215); mixed + compile 0.046 / 0.183 (682 / 2715); float32 + compile 0.037 /
    0.150 (642 / 2563). The compiled first step takes 11–36 s (B = 1, 64). Max |dE| vs ASE: mixed ~9e-3 kJ/mol,
    as float64 (ASE itself rounds to float32), float32 ~0.2. Float64 CUDA profile at B = 64 (260 ms over 3
    steps): elementwise ops (mul 20 %, div, sub, add, neg, pow, vector_norm) over 50 %; the gathers' backward
    next: `_index_put_impl_` 14 %, `indexing_backward` kernels ~9 %, `index` 7.7 %, `index_add` 5.8 %, and the
    radix sort (3.3 %) left over is index_put's (the backward of `x[idx]` is `index_put_(accumulate=True)`, which
    sorts its indices on CUDA); `bincount` ~2 %. `torch.compile` reports a graph break at
    `expressions/compile.py:296`, `_select`'s `bool(mask.any())` (decision 22's per-call host sync), and the P9
    review saw the guard's `argmax` (compile.py ~285) take ~6 % of the B = 64 CPU time. Consequences, in this
    order: (a) **P13:** `select` becomes sync-free: both branches are always evaluated, each with the entries it
    does not choose replaced by a fixed fallback (1.0) before evaluation and the result picked by `torch.where`,
    so no `bool()`, `.item()` or `argmax` runs per call. Gradient safety does not rest on the fallback being a
    regular point: the input-side `where` passes no cotangent to an unchosen entry, so first and second
    derivatives stay NaN-free even at a singular fallback (reproduced on CPU for `1/x`, `sqrt(x-1)`, `log(x-1)`
    with fallback 0 and 1). A discarded branch may be non-finite in the forward on its unchosen entries; the
    only visible cost is that `torch.autograd.detect_anomaly` can flag it. Rejected: keeping "the first chosen
    entry" without `argmax` (still a gather per variable per call), and a per-branch regular point found at
    compile time (needs a solver for each expression; not worth it once gradients are safe anyway). This
    supersedes decision 22's host sync and the sync-free `select` half of 39 (b). (b) **P14:** gathers of
    positions and per-particle or per-term values by a long index use `index_select` (backward `index_add`, no
    sort) through one helper, `geometry.take(x, index)`; integer bookkeeping (pair lists, owners,
    `term_batch[...]`) and `virtual_sites`' non-accumulating `index_put` stay. (c) **P15:** `build_potential(...,
    compile=False)` passes the flag to `NativePotential` (inside a `MappedPotential` too) and raises
    `ValueError` on the ASE and CGSchNet routes, as `precision` does; this settles 39 (c). The default stays
    off: compile helps on CUDA (mixed 0.063 -> 0.046 s/step at B = 64) but costs 11–36 s up front and gives
    first derivatives only. (d) Out of scope: the single-structure cost (native ~5 ms at B = 1 against OpenMM's
    0.2–0.3 ms) is launch overhead of many small kernels per group, which only a fused pair kernel or CUDA
    graphs over a fixed pair count would remove; that is issue #3, and the `pair_list` graph break stays
    (`torch.compiler.disable`) for the same reason. The defaults (float64, eager) are unchanged; switching the
    default precision to mixed is the user's call after P13–P15.
43. **`select` guards one-element variables too; P13's CPU numbers re-measured** (review of P13). P13 replaced only
    variables of more than one element (its Risks line), but the Python branch choice for a one-element condition
    went with the host sync, so a single pair or term (`select(x, 1/x, 0)` at a one-element or 0-d `x = 0`) had a
    NaN gradient that `ff52e5c` did not; every tensor variable a branch reads is now replaced (a one-element one
    broadcasts against any mask, so the shape concern does not arise). Checked NaN-free at first and second order:
    nested `select`, `select` inside a definition, a condition read through a definition, a branch sharing a
    definition with its condition; AWSEM's expressions use `step` only, no `select`. `detect_anomaly` does not
    flag the forward: it raises in the backward (`0 * inf`) where 1.0 is a singular point of an unchosen branch
    (`1/(x-1)`), not for OBC2/GBn2 `I`, which is regular at 1.0. Back-to-back CPU re-runs: compiled 2.4–3.6 ->
    1.0–1.15 s/step at B = 256 and 0.52 -> 0.25–0.28 at 64 (real); eager 0.47 -> 0.36 at 64 and unchanged at 256
    (P13's "before" 6.7/5.6 was a loaded machine). So on the CPU `compile=True` now pays at B >= 64, which P15's
    docs say. The 10 `custom_gb` graph breaks left all stem from `pair_list` inside the loop over computed
    values (dynamo runs that loop frame eagerly); hoisting both pair lists above the loop is the obvious next
    step, but it is issue #3's territory and not a ticket here. At B = 1 inductor fails CPU codegen for `bonded`
    and `nonbonded` (scatter `AssertionError`) and falls back to eager, before P13 as after.
44. **P14's two `pairs.py` points** (your decision, raised by P14, confirmed in its review). (a) `_keep`'s exclusion
    mask is `keep.index_fill_(0, run.excluded_at, False)`, not `keep[run.excluded_at] = False`: a one-line change
    outside P14's Touches, accepted because it was the one `index_put` the profiler test still saw under a cutoff
    (integer bookkeeping on a bool mask; no gradient, same result). (b) `_by_sample`'s `out[:, place] = pairs`
    stays: an `index_put` without accumulate on long pair indices, which needs no sort and carries no gradient,
    so it is outside decision 42 (b). The review checked `take`'s double backward (`IndexAddBackward0`, whose
    source gradient is an `index_select`; `gradgradcheck` passes for 1-D and `(k, M)` indices and `dihedral`).

45. **CUDA test failures: constants are made on the device, the out-of-int-range table index is not tested** (your
    decision, from the user's CUDA run at `7c9c0cf`). (a) `_tensor` in `expressions/compile.py` built every numeric
    literal with `torch.tensor(x, dtype=..., device=...)`, a host-to-device copy on every call on CUDA (and what the
    sync-debug test of P13 caught); a constant is now created on the device without a host copy. (b) OpenMM
    converts a discrete-table index to a C++ `int`; for `1e30` that conversion is undefined behaviour (arm64
    saturates to `INT_MAX`, the top end; x86_64 gives `INT_MIN`, the bottom end). The native lookup clamps to the
    top end on every platform, which stays; the parity test drops that point and the docs say the OpenMM side is
    undefined. Rejected: mimicking either platform's result (it is not defined behaviour to copy).

46. **Term caches persist under `torch.inference_mode`; entries are built outside inference mode** (your decision,
    from the review of P16, which found that `energy` hands every kernel a fresh, empty `term.cache` per call under
    `torch.inference_mode`, so an energy-only evaluation loop on GPU rebuilt the pair plans with their
    `.tolist()`/`.cpu()` syncs, CustomGB's `isin().nonzero()` index list and CMAP's per-dtype coefficient copy on
    every call; under `torch.no_grad` the caches persisted). The cache stays one dict per `CollatedTerm`, usable in
    both modes: an entry with no autograd meaning (long index tensors, pair plans and finished pair lists, boolean
    and long masks, constant tables that require no grad) is built under `with torch.inference_mode(False),
    torch.no_grad():` through one helper, so it is a normal tensor that a later pass with autograd can read, and
    one first built under inference mode is not an inference tensor. The throwaway cache of decision 38 goes. P9's
    bug stays fixed (a first pass under inference mode does not leave the cache unusable for a later gradient
    pass), and nothing tied to positions or to autograd (distances, the cutoff selection, a tensor that requires
    grad) is cached. Rejected: a second cache keyed by mode (two dicts, doubles the memory held per group and
    every entry is built twice for a loop that alternates modes); caching under inference mode only for
    `no_grad` (inference tensors cannot be saved for backward, the P9 failure).

## F. Foundation

### F5. uv.lock installs a CPU torch on macOS arm64 (opus + review) — reproduced — **done**

- **Touches:** `pyproject.toml` (`[tool.uv]` and `[tool.uv.sources]`/index blocks, ~l. 100–150), `uv.lock`,
  CLAUDE.md (Python bullet, l. 6–12).
- **Read:** CLAUDE.md § the first four bullets; `docs/mlcg-0.3.0-upgrade.md` § the lock/index part.
- **Check:** `env -u VIRTUAL_ENV uv lock && env -u VIRTUAL_ENV uv sync --inexact --extra simulate --extra prep
  --extra openmm-potentials --extra awsem`; `.venv/bin/python -c "import torch, ase, openmm, openawsem"`;
  `.venv/bin/pytest -q tests/torch_potentials -rs`.
- **Done:** the sync succeeds on macOS arm64 with a CPU torch; `tests/torch_potentials` runs instead of skipping;
  every `+cu130` torch entry in `uv.lock` (2.13.0 for ≥3.12, 2.11.0 for 3.10/3.11) and its `resolution-markers`
  are unchanged in `git diff uv.lock`.
- **Risks:** a darwin fork re-resolves Linux torch to a PyPI build → compare the `torch` entries before/after;
  `pyg_lib`/`mlcg` have no macOS wheel → record it, cgschnet tests stay cluster-only; source pins leaking to git
  consumers (split-flows) → keep any new source marker-gated to darwin.
- **Stop if:** the only fix changes the Linux torch or the mlcg pin, or needs `mlcg[cu130]` moved.

`unsafe-best-match` picks `torch 2.13.0+cu130`, which has no macOS wheel. Make the lock resolve a CPU torch for
`sys_platform == 'darwin'` (for example `required-environments` plus a darwin-gated CPU index), leaving the Linux
resolution byte-identical. Try `--extra cgschnet-potentials` too and write the outcome into How to execute step 2
of this plan and the CLAUDE.md Python bullet.

### F6. Spec, collate, pairs and the energy pass (opus + review) — code — **done**

- **Touches:** new `src/md_simulations/torch_potentials/native/{__init__,spec,batch,pairs,registry,energy}.py`,
  new `src/md_simulations/torch_potentials/native/kernels/__init__.py`, new `src/md_simulations/torch_potentials/native/kernels/zero.py`, new
  `tests/torch_potentials/native/test_batch.py`, `tests/test_packaging.py`.
- **Read:** this plan's Brief; `src/md_simulations/cgschnet/potential.py` `_static_batch` (499–537) for the offset pattern.
- **Check:** `.venv/bin/pytest -q tests/torch_potentials/native tests/test_packaging.py -rs`.
- **Done:** a toy kernel registered in the test (`register_kernel`) gives, for a collated batch of three systems
  of 3, 5 and 4 particles, the same `(3,)` energies as each system alone; `system_spec` of a `System` with a
  `CMMotionRemover` has no terms; an unknown force raises `UnsupportedForceError` naming its class; importing the
  evaluation modules loads no `openmm`.
- **Risks:** offsets applied twice or not at all → `test_collate_offsets`; a key present in only some systems →
  `test_sparse_keys`; samples with no pairs → `test_pair_list_empty_sample`.
- **Stop if:** the contract in the Brief cannot express a pair term with exclusions.

1. `spec.py`: dataclasses `TermSpec`, `SystemSpec` (fields as in the Brief); `system_spec(system) -> SystemSpec`
   walks `system.getForces()`, calls `kernel_for(type(f).__name__).from_force(f, system)`, raises
   `UnsupportedForceError` for an unknown class or `system.usesPeriodicBoundaryConditions()`. `term_key(kernel,
   meta) -> str` hashes `meta` deterministically (sorted JSON; arrays by `tobytes()`).
2. `batch.py`: `Batch(n_atoms, ptr, index)` (`index` = sample per atom); `CollatedSystem(input: Batch,
   particles: Batch, source, groups: dict[str, tuple[str, CollatedTerm]])`; `collate(specs, device=None,
   dtype=torch.float64)`; `flatten(pos_padded, n_atoms)` and `unflatten(pos_flat, batch, fill=0.0)`.
3. `pairs.py`: `pair_list(batch, exclude: Tensor | None = None) -> tuple[Tensor, Tensor]`, every unordered pair
   `i < j` within a sample, minus `exclude` (global `(2, E)`, either order), via `torch.triu_indices` per distinct
   sample size.
4. `registry.py`: `kernel_for(name)`, `register_kernel(name, module)`; discovery imports each
   `native.kernels.<module>` once and indexes `FORCE_CLASSES`.
5. `energy.py`: `energy(pos, collated) -> (B,)`: gather by `source` (identity when `None`), virtual sites (hook
   that A4 fills; raise if a spec has any before A4), then `index_add` of each kernel's `(B,)`.
6. `kernels/zero.py`: the decision-6 whitelist, `from_force` returning `[]`.
7. `test_packaging.py`: a subprocess test importing the evaluation modules asserts `"openmm" not in sys.modules`.

### F7. Parity harness and fixture systems (sonnet + review) — code — **done**

- **Touches:** new `tests/torch_potentials/native/{conftest,parity,test_parity}.py`, new `tests/fixtures/ala2.pdb`
  (copy of `examples/multiscale_ala2/data/pdbs/ala2.pdb`).
- **Read:** `tests/torch_potentials/conftest.py` (float64 fixture); `src/md_simulations/torch_potentials/build.py`
  `build_potential_terms` (217–274) for the group-per-force pattern.
- **Check:** `.venv/bin/pytest -q tests/torch_potentials/native -rs`.
- **Done:** `test_parity.py` collects one case per (fixture system, force class), all skipped "no kernel for X"
  until a kernel exists; `zero.py`'s classes pass; the fixture build takes under 30 s.
- **Risks:** `addHydrogens` makes different atoms on another OpenMM version → build once per session and compare
  against OpenMM only within it; villin ions (`CL`, `NA`, any case) left in → strip them.
- **Stop if:** a fixture system cannot be built from the bundled force fields.

1. `conftest.py`: session fixture `fixture_systems() -> dict[str, FixtureSystem(topology, system, conformers)]`:
   `ala2-amber14-vac`, `villin-amber14-vac`, `ala2-amber14-obc2` (CutoffNonPeriodic 2.0 nm),
   `villin-amber14-gbn2` (NoCutoff), `villin-amber19-vac`, `villin-charmm36-vac`, `ala2-amber14-cut-switch`
   (CutoffNonPeriodic 0.6 nm, `switchDistance` 0.5 nm). All with `constraints=None, rigidWater=False`; villin is
   `openmm/app/data/test.pdb` without water and ions; H added with `Modeller.addHydrogens`.
   Conformers (nm): the input, two seeded Gaussian perturbations (σ 0.02), one near-clash (a non-bonded heavy
   atom moved to 0.12 nm of another).
2. `parity.py`: `openmm_terms(system, pos) -> list[(class_name, energy, forces)]` on a Reference `Context` with
   force `i` in group `i`; `assert_parity(spec_or_system, pos, class_name)` (decision 5);
   `assert_batch_invariance(specs, positions)` (collated equals separate, and equals a shuffled batch order);
   `assert_double_backward(spec, pos)`.
3. `test_parity.py`: per case: `pytest.skip(f"no kernel for {name}")` when `kernel_for` raises, else energy and
   forces parity; per fixture system with every force covered: batch invariance across all such systems, and
   double backward.

### F8. `scoring_system` and `build_spec` for AMBER (sonnet + review) — code — **done**

- **Touches:** `src/md_simulations/engines/base.py` (`OpenMMEngine` 47–), `src/md_simulations/engines/amber.py` (`AmberEngine`
  24–79), `src/md_simulations/torch_potentials/build.py` (new `build_spec`), `tests/test_engines.py`, new
  `tests/torch_potentials/native/test_build_spec.py`.
- **Read:** `src/md_simulations/engines/amber.py` 30–79; `src/md_simulations/torch_potentials/build.py` `_build_openmm_system` 64–91.
- **Check:** `.venv/bin/pytest -q tests/test_engines.py tests/torch_potentials/native/test_build_spec.py -rs`.
- **Done:** `build_spec(amber_implicit_config, villin_topology)` yields a spec whose `n_particles` equals the
  topology's atoms and whose `HarmonicBondForce` term includes X–H bonds; an explicit-solvent config scores in
  vacuum; a topology without hydrogens raises OpenMM's template error; other engines raise
  `NotImplementedError` naming the engine.
- **Risks:** `constraints: hbonds` in the config leaks into scoring → `test_scoring_has_xh_bonds`; mdtraj vs
  OpenMM topology → accept both (`to_openmm()`), `test_accepts_mdtraj_topology`.

1. `OpenMMEngine.scoring_system(topology, positions=None) -> tuple[BuiltSystem, np.ndarray | None]`: default
   raises `NotImplementedError(f"{config.engine} cannot parameterise a caller's topology")`.
2. `AmberEngine.scoring_system`: `ForceField(*resolve_forcefield_files(cfg.forcefield)).createSystem(topology,
   constraints=None, rigidWater=False, nonbondedMethod=CutoffNonPeriodic if cfg.implicit_solvent else NoCutoff,
   …)` with the cutoff and salt as `build_system` passes them; returns `(BuiltSystem(topology, system,
   positions or zeros), None)`.
3. `build_spec(config, topology, positions=None, data_root=None, *, quiet=True) -> SystemSpec` in `build.py`,
   reusing `_silence_build` and the engine dispatch of `_build_openmm_system`; sets `spec.source`.

## K. Standard kernels

Each K ticket removes the skips of its classes in `test_parity.py`; its Done is "those cases pass, not skipped".

### K5. Bonds, angles, periodic and RB torsions (sonnet) — code — **done**

- **Touches:** new `src/md_simulations/torch_potentials/native/kernels/bonded.py`, new `tests/torch_potentials/native/test_bonded.py`.
- **Read:** this plan's Brief (kernel contract).
- **Check:** `.venv/bin/pytest -q tests/torch_potentials/native -rs -k "Harmonic or Torsion or bonded"`.
- **Done:** parity for `HarmonicBondForce`, `HarmonicAngleForce`, `PeriodicTorsionForce` on all fixture systems;
  `RBTorsionForce` on a synthetic case (villin's proper dihedrals, seeded coefficients) in `test_bonded.py`.
- **Risks:** dihedral sign convention → the perturbed conformers; θ near 0 or π (angle gradient
  `acos`) → `test_linear_angle_gradient_finite`; RB uses ψ = φ − 180° → the synthetic case.

Energies: `k/2 (r − r0)²`, `k/2 (θ − θ0)²`, `k (1 + cos(nφ − φ0))`, `Σ C_n cos^n(φ − π)`. Angles via `atan2` of
cross/dot products, never `acos`.

### K6. CMAP torsions (sonnet + review) — code — **done**

- **Touches:** new `src/md_simulations/torch_potentials/native/kernels/cmap.py`, new `tests/torch_potentials/native/test_cmap.py`.
- **Read:** OpenMM `CMAPTorsionForce` docs (map grid from angle 0: `energy[i + size*j]` at `(2π i/size, 2π j/size)`).
- **Check:** `.venv/bin/pytest -q tests/torch_potentials/native -rs -k CMAP`.
- **Done:** parity for `CMAPTorsionForce` on `villin-amber19-vac`, and on a synthetic map whose angles cross
  ±π.
- **Risks:** grid orientation (φ rows vs ψ columns) → asymmetric synthetic map; periodic wrap at the grid edge →
  angles at ±π.

Reproduce OpenMM's bicubic patches: derivatives from periodic cubic splines along each axis, then the bicubic
coefficients per cell, precomputed in `from_force` (float64) and stored in `meta` (decision 20).

### K7. `NonbondedForce` without cutoff (sonnet + review) — code — **done**

- **Touches:** new `src/md_simulations/torch_potentials/native/kernels/nonbonded.py`, `src/md_simulations/units.py` (`ONE_4PI_EPS0 = 138.93545764438198`, decision 21),
  new `tests/torch_potentials/native/test_nonbonded.py`.
- **Read:** Brief; `src/md_simulations/torch_potentials/native/pairs.py` (from F6).
- **Check:** `.venv/bin/pytest -q tests/torch_potentials/native -rs -k Nonbonded`.
- **Done:** parity for `NonbondedForce` on every `NoCutoff` fixture system; `CutoffNonPeriodic` still raises
  `UnsupportedForceError` (K8 lifts it).
- **Risks:** exceptions must replace the pair, not add to it → `test_exception_replaces_pair`; zero
  exceptions (`chargeProd = ε = 0`) are exclusions → skip them; the near-clash conformer.

Lorentz–Berthelot (`σ = (σi+σj)/2`, `ε = √(εi εj)`); normal pairs = `pair_list` minus all exception pairs;
exceptions are an indexed term with their own `chargeProd, σ, ε`.

### K8. `NonbondedForce` with `CutoffNonPeriodic`, reaction field and switching (sonnet + review) — code — **done**

- **Touches:** `src/md_simulations/torch_potentials/native/kernels/nonbonded.py`, `tests/torch_potentials/native/test_nonbonded.py`.
- **Read:** OpenMM theory docs § reaction field and switching function.
- **Check:** `.venv/bin/pytest -q tests/torch_potentials/native -rs -k Nonbonded`.
- **Done:** parity on `ala2-amber14-obc2` (ε_rf = 1.0) and `ala2-amber14-cut-switch`; pairs beyond the cutoff
  contribute nothing, with gradient zero; `-rs` lists no `NonbondedForce` skip in `test_parity.py` (decision 21);
  periodic methods still raise. Cutoff, `ε_rf` and switching distance go into `meta` (hashed into the key).
- **Risks:** whether exceptions get the reaction field and cutoff → parity decides, `test_exceptions_cutoff`;
  ε_rf = 1 makes `k_rf = 0` but `c_rf = 1/r_c` → the OBC2 fixture.

`k_rf = r_c⁻³ (ε_rf − 1)/(2ε_rf + 1)`, `c_rf = r_c⁻¹ 3ε_rf/(2ε_rf + 1)`; switching
`S = 1 − 6x⁵ + 15x⁴ − 10x³`, `x = (r − r_s)/(r_c − r_s)` on LJ only.

## E. The `Custom*` expression compiler and kernels

### E5. Lepton parser and torch compiler (sonnet + review) — code — **done**

- **Touches:** new `src/md_simulations/torch_potentials/native/expressions/{__init__,parser,compile}.py`, new
  `tests/torch_potentials/native/test_expressions.py`.
- **Read:** OpenMM user guide § "Writing Custom Expressions".
- **Check:** `.venv/bin/pytest -q tests/torch_potentials/native/test_expressions.py`.
- **Done:** every expression in `test_expressions.py` — each operator, each built-in function, `;` definitions,
  the OBC2/GBn2 strings from Finding 3, the CHARMM strings — evaluates equal (rtol 1e-12) to OpenMM, measured
  through a two-particle `CustomBondForce` with the variables as global parameters.
- **Risks:** `^` associativity and unary minus binding (`-x^2`, `2^3^2`) → cases; `step(0)` is 1, `delta` exact
  zero → cases; NaN gradients through an unselected `select` branch → `test_select_gradient_finite`.

1. `parse(text) -> Node` (recursive descent; numbers, names, `+ - * / ^`, calls, `;` definitions substituted with
   cycle detection).
2. `compile_expression(text, functions=None) -> Callable[[dict[str, Tensor]], Tensor]`: built-ins `sqrt exp log
   sin cos sec csc tan cot asin acos atan atan2 sinh cosh tanh erf erfc step delta square cube recip min max abs
   floor ceil select`; `functions` supplies tabulated and geometry functions by name.

### E6. Discrete tabulated functions (sonnet) — code — **done**

- **Touches:** new `src/md_simulations/torch_potentials/native/expressions/tables.py`, `tests/torch_potentials/native/test_expressions.py`.
- **Check:** `.venv/bin/pytest -q tests/torch_potentials/native/test_expressions.py`.
- **Done:** `Discrete1D/2D/3DFunction` lookups equal OpenMM's for integer and near-integer indices;
  `Continuous*` raise `UnsupportedForceError`.
- **Risks:** index order of 2D/3D (`x + xsize*(y + ysize*z)`) → asymmetric tables; rounding of float indices.

`table_function(tabulated_function) -> Callable` reading `getFunctionParameters()`; values stored as a float64
tensor in the term's `meta`/`params`.

### E7. `CustomBond`, `CustomAngle`, `CustomTorsion` (sonnet) — code — **done**

- **Touches:** new `src/md_simulations/torch_potentials/native/kernels/custom_bonded.py`, new `tests/torch_potentials/native/test_custom_bonded.py`.
- **Check:** `.venv/bin/pytest -q tests/torch_potentials/native -rs -k "Custom and (Bond or Angle or Torsion)"`.
- **Done:** parity on `villin-charmm36-vac` (`CustomBondForce`, `CustomTorsionForce`) and synthetic cases with
  globals and a `CustomAngleForce`; `usesPeriodicBoundaryConditions()` raises.
- **Risks:** per-bond vs global name clash → synthetic case; torsion θ range (−π, π] → crossing case.

### E8. `CustomCompoundBondForce` and geometry functions (sonnet + review) — code — **done**

- **Touches:** new `src/md_simulations/torch_potentials/native/kernels/custom_compound.py`, `src/md_simulations/torch_potentials/native/expressions/compile.py` (geometry functions),
  new `tests/torch_potentials/native/test_custom_compound.py`.
- **Check:** `.venv/bin/pytest -q tests/torch_potentials/native -rs -k Compound`.
- **Done:** parity on synthetic cases using `distance`, `angle`, `dihedral`, `pointdistance`, `x1…z4`, a table
  and globals (AWSEM `chi_term`- and `rama_term`-like expressions).
- **Risks:** particle numbering `p1…pk` vs coordinates → case; `dihedral` sign identical to K5 → shared helper.

### E9. `CustomNonbondedForce` (sonnet + review) — code — **done**

- **Touches:** new `src/md_simulations/torch_potentials/native/kernels/custom_nonbonded.py`, new
  `tests/torch_potentials/native/test_custom_nonbonded.py`.
- **Check:** `.venv/bin/pytest -q tests/torch_potentials/native -rs -k CustomNonbonded`.
- **Done:** parity on `villin-charmm36-vac` (Discrete2D on `type1, type2`) and synthetic cases with interaction
  groups, exclusions, `CutoffNonPeriodic` and switching (AWSEM `excl_term`-like); computed values raise.
- **Risks:** a pair in two overlapping interaction groups counts once per group (Reference and CPU agree,
  decision 24) → case; suffix `1`/`2` assignment for asymmetric expressions → case.

### E10. `CustomGBForce` (sonnet + review) — code — **done**

- **Touches:** new `src/md_simulations/torch_potentials/native/kernels/custom_gb.py`, new `tests/torch_potentials/native/test_custom_gb.py`.
- **Check:** `.venv/bin/pytest -q tests/torch_potentials/native -rs -k CustomGB`.
- **Done:** parity on `ala2-amber14-obc2` and `villin-amber14-gbn2`; a synthetic AWSEM-burial-like case
  (SingleParticle value of a ParticlePair density, exclusions, a Discrete2D table, cutoff).
- **Risks:** pair energy terms over unordered pairs once vs computed values summed over both orders →
  asymmetric synthetic case; `ParticlePairNoExclusions` keeps excluded pairs; near-clash gradients finite.

Computed values in order (each `SingleParticle` or a pair sum into particle 1); energy terms likewise; all pair
lists from `pair_list` per sample.

### E11. `CustomHbondForce` (sonnet + review) — code — **done**

- **Touches:** new `src/md_simulations/torch_potentials/native/kernels/custom_hbond.py`,
  `src/md_simulations/torch_potentials/native/expressions/compile.py` (named particles), new `tests/torch_potentials/native/test_custom_hbond.py`.
- **Check:** `.venv/bin/pytest -q tests/torch_potentials/native -rs -k Hbond`.
- **Done:** parity on a synthetic villin-backbone case (donors N/H/CA, acceptors O/C/CA, a Discrete2D table,
  exclusions, cutoff on `d1–a1`) and one with `-1` placeholder particles.
- **Risks:** donor×acceptor pairs across samples → batch invariance; exclusion of donor/acceptor pairs.

Donor × acceptor pairs per sample are built inside this module (bipartite), not in `pairs.py`.
`distance(a1, d1)`, `angle(d2, d1, a1)`, `dihedral(...)` go through `compile_expression`'s particle lowering,
extended to named particles as decision 23 says; this ticket therefore also touches `expressions/compile.py`.

## P. Public API

### P5. `NativePotential` and `build_potential(backend=…)` (sonnet + review) — code — **done**

- **Touches:** new `src/md_simulations/torch_potentials/native/potential.py`, `src/md_simulations/torch_potentials/build.py` (`build_potential` 137–167),
  `src/md_simulations/torch_potentials/__init__.py`, `docs/potentials.md`, new `tests/torch_potentials/native/test_potential.py`.
- **Read:** `protocol.py`; `potential.py` 40–73.
- **Check:** `.venv/bin/pytest -q tests/torch_potentials -rs`.
- **Done:** `NativePotential(spec, topology)` satisfies `PotentialLike` (`(N,3)` and `(F,N,3)`; unit cell
  rejected); `build_potential(top, amber_implicit_config)` returns it and equals the ASE `Potential` to 1e-6;
  explicit-solvent configs return the ASE `Potential`; `backend="native"` raises on them; no root is defaulted
  (decision 27).
- **Risks:** `build_potential` callers using `.atoms` → `Breaking changes`; batch cache per frame count keyed on
  device and dtype → `test_to_clears_cache`.

### P5b. `build_spec` follows the config's constraints (sonnet + review) — code — **done**

- **Touches:** `src/md_simulations/engines/amber.py` (`scoring_system` 82–), `src/md_simulations/engines/base.py`
  (`OpenMMEngine.scoring_system` docstring), `src/md_simulations/torch_potentials/build.py` (`build_spec`,
  `build_potential`, `_native_gap`), `tests/torch_potentials/native/test_build_spec.py` (`test_scoring_has_xh_bonds`),
  `tests/torch_potentials/native/test_potential.py`, `docs/potentials.md`.
- **Read:** decision 28; `src/md_simulations/engines/amber.py` `resolve_constraints` 12–22 and `build_system` 30–79.
- **Check:** `.venv/bin/pytest -q tests/torch_potentials tests/test_engines.py -rs`.
- **Done:** `build_spec(amber_implicit_config, topology)` with `constraints: hbonds` has no X-H term in its
  `HarmonicBondForce` and with `allbonds` no bond term at all, while `constraints="none"` restores every X-H bond
  (`test_scoring_has_xh_bonds` becomes this pair); `build_potential` under `backend="auto"` returns
  `NativePotential` for `hbonds` and for `allbonds` configs and equals `backend="ase", platform="Reference"` to
  1e-6 kJ/mol on the engine-built ala2 positions and on perturbed copies, forces to decision 5's tolerance;
  `build_potential(..., constraints="none")` equals the ASE potential of the same override and differs from the
  `hbonds` default; a non-`None` override on an AWSEM config raises `ValueError`; docs/potentials.md drops P5's
  "two differences" note on constraints and documents the default and the opt-in; `build_potential`'s and
  `build_spec`'s docstrings say the same.
- **Risks:** the override must reach the ASE route as well (one helper, applied before routing), else
  `constraints="none"` gives native and ASE different systems → the opt-in parity case; `model_copy(update=…)`
  skips validation → validate the overridden config (an unknown value raises).

1. `AmberEngine.scoring_system`: `constraints=resolve_constraints(cfg.constraints)` in place of `None`, nothing else
   changed (`rigidWater=False`, no added atoms, vacuum or GB as before); its and the base docstring say constraints
   follow the config.
2. `build_spec(..., *, constraints=None, quiet=True)` and `build_potential(..., constraints=None)`: one private
   helper returns the config with `constraints` overridden (validated), or raises `ValueError` naming the engine
   when the config has no such field; `build_potential` applies it before choosing the route.
3. Remove the constraints caveat from `build_potential`'s docstring and docs/potentials.md; add the default and
   the opt-in (`constraints="none"` for scoring free X-H bonds, as the multiscale ala2 notebook's config does).

### P6. Cutoff pair filtering (sonnet + review) — code — **done**

- **Touches:** `src/md_simulations/torch_potentials/native/pairs.py`, kernels filtering pairs by a cutoff (`nonbonded`, `custom_nonbonded`,
  `custom_gb`, `custom_hbond`), `tests/torch_potentials/native/test_batch.py`.
- **Check:** `.venv/bin/pytest -q tests/torch_potentials/native -rs`.
- **Done:** `pair_list(…, cutoff=r_c, pos=pos, block=…)` returns only pairs within `r_c`, built in blocks so peak
  memory stays bounded for 64 × villin; `custom_hbond`'s bipartite donor × acceptor build likewise (decision 26);
  every parity case unchanged.
- **Risks:** a pair exactly at the cutoff (OpenMM uses `r < r_c`) → case; the filtered list must not cut the
  autograd path → double-backward test. Keep `custom_nonbonded`'s particle order and per-group repetition (decision 24); its
  asymmetric-suffix and overlapping-group cases must pass unchanged.

### P7. Benchmark script (haiku) — code — **done**

- **Touches:** new `examples/torch_potentials/benchmark_native.py`.
- **Check:** `.venv/bin/python examples/torch_potentials/benchmark_native.py --device cpu --repeats 2`.
- **Done:** prints a table of forward+backward times per step for the ASE path and the native path at B = 1, 64,
  256 on a mixed ala2/villin AMBER14+OBC2 batch; `--device cuda` works on the cluster.

### P8. Benchmark `--dtype` and `--profile` (sonnet) — reproduced — **done**

- **Touches:** `examples/torch_potentials/benchmark_native.py` (`main`, `_native_step`, `_timed`),
  `docs/potentials.md` (benchmark paragraph, l. 101–104).
- **Check:** `.venv/bin/python examples/torch_potentials/benchmark_native.py --device cpu --dtype float32 --repeats 1`;
  `.venv/bin/python examples/torch_potentials/benchmark_native.py --device cpu --profile --repeats 1`;
  `.venv/bin/ruff check . && .venv/bin/ruff format --check .`; `.venv/bin/pytest -q` (full suite, unchanged).
- **Done:** both Check runs print sensible output on the Mac; without the new options the table is unchanged
  apart from the dtype in the header; docs/potentials.md lists the options; the CUDA run is the user's.
- **Risks:** a float32 run where a kernel or a spec tensor stays float64 (dtype mismatch error or a silent
  upcast) → fix it only if small, else report it; the profiler wrapping must not run when `--profile` is absent.

On a consumer GPU (8 GB, torch 2.13+cu130) the native path measured 0.43 s/step at B = 256 against ASE's
0.11 s/step, 10x slower at B = 1, and ran out of memory at B = 256. The suspects (float64 on a consumer GPU,
the per-call blocked pair list of decision 35, host syncs in `select` of decision 22, the `meta` table copies of
decision 20, many small kernels) are to be measured, so the script gets two switches.

1. `--dtype {float64,float32}` (default float64, today's behaviour): positions are built in that dtype and
   `collate(..., dtype=dtype)` gets it, so the whole native evaluation runs in it; the ASE path stays float64. The
   header line states the dtype; `max |dE|` still compares the native energies, cast to float64, with ASE's.
2. `--profile` with `--profile-batch N` (default 64, one of the batch sizes) and `--trace PATH` (optional): after
   the normal table, run a few (3) native steps of that batch under `torch.profiler.profile` with the CPU
   activity, plus CUDA when on cuda, and print `key_averages().table` sorted by `self_cuda_time_total` on cuda and
   `self_cpu_time_total` otherwise, `row_limit=25`; `--trace` also calls `export_chrome_trace(PATH)`. Without
   `--profile` nothing about the profiler runs and the table is unchanged.
3. On cuda add a `peak MiB` column: `torch.cuda.reset_peak_memory_stats()` before each native measurement and
   `max_memory_allocated()` after; on cpu the column is omitted.
4. Add the options to the benchmark paragraph of docs/potentials.md.

## V. Virtual hydrogens

### V5. `HydrogenPlacement` (sonnet + review) — code — **done**

- **Touches:** new `src/md_simulations/torch_potentials/hydrogens.py`, new
  `tests/torch_potentials/native/test_hydrogens.py`.
- **Read:** decision 29; `src/md_simulations/torch_potentials/native/kernels/bonded.py` `from_force` (reading
  `HarmonicBondForce`/`HarmonicAngleForce` by duck typing); `src/md_simulations/torch_potentials/native/geometry.py`;
  `tests/torch_potentials/native/parity.py` `build_fixture_systems`.
- **Check:** `.venv/bin/pytest -q tests/torch_potentials/native/test_hydrogens.py -rs`.
- **Done:** on every AMBER and CHARMM fixture system and conformer, the placed X-H lengths equal `r0` to 1e-9 nm,
  so the X-H terms of `HarmonicBondForce`, evaluated by the bonded kernel on the placed positions, sum below
  1e-10 kJ/mol; built from an ala2 `System` with `constraints=HBonds` the lengths equal the constraint lengths; each
  rotor hydrogen's H-P-A angle equals θ0 to 1e-9 rad, with staggered dihedrals; heavy atoms pass through bit for
  bit; `gradcheck` and `gradgradcheck` pass on ala2 (float64); `(3, N_heavy, 3)` equals each frame alone to 1e-12;
  each non-rotor hydrogen lies within 0.02 nm of the fixture's own (`Modeller.addHydrogens`) on ala2 and within
  0.03 nm of Modeller's hydrogens re-added to villin's stripped conformer 0 (decision 30), max recorded in the
  test; a water hydrogen raises `ValueError`.
- **Risks:** CHARMM's Urey-Bradley 1-3 entries in `HarmonicBondForce` taken for X-H bonds → `villin-charmm36-vac`
  case (only topology bonds count); planar NH2 (Asn, Gln, Arg) vs sp3 NH2 (neutral Lys) → `test_nh2_planarity`;
  a collinear P-A-B frame → `test_gradients_finite` away from it; `(N_heavy, 3)` vs `(F, N_heavy, 3)` input → case.
- **Stop if:** a hydrogen of a fixture system fits none of the classes in step 2, or an angle the rule needs has
  no `HarmonicAngleForce` entry.

1. `HydrogenPlacement(torch.nn.Module)` with `from_system(system, topology, *, rotors="staggered")` (OpenMM or
   mdtraj topology; any other `rotors` raises `ValueError`); buffers `heavy`, `hydrogen`, `parent`, `frame` (long)
   and per-hydrogen `length`, `angle`, `dihedral`; `n_atoms`; `forward(x_heavy) -> x_full`, scattering the heavy
   atoms into the full layout and computing every class vectorised (index tensors, no loop over hydrogens).
2. Classes by the parent's heavy neighbours `h` and hydrogens `n`: `h >= 3` (methine): `-normalise(Σ unit bonds)`;
   `h = 2, n = 1` (aromatic CH, backbone and ring NH): in the parent's plane, the external angle split in the ratio
   of the two θ0; `h = 2, n = 2` (methylene): symmetric about the A-P-B plane, H-P-H from θ0; `h = 1`: Z-matrix
   (`r0`, θ0 of H-P-A, dihedral to B = A's lowest-index heavy neighbour other than P), dihedrals 180°/±60° for
   `n = 3`, 180° for `n = 1`, and for `n = 2` 0°/180° when `θ0(H-P-H) + 2 θ0(H-P-A)` is within 1° of 360° (planar),
   else ±60°; `h = 0`, or `h = 1` with no B, raises `ValueError` naming the atom.
3. Geometry: `length` from the `HarmonicBondForce` entry of the topology bond (parent, H), else the `System`'s
   constraint of that pair, else raise; θ0 from `HarmonicAngleForce` entries matched in either atom order.
   Unit vectors through `geometry.py`'s `norm` (zero gradient at zero length).

### V6. `MappedPotential` and `build_potential(hydrogens=…)` (sonnet + review) — code — **done**

- **Touches:** new `src/md_simulations/torch_potentials/mapped.py`, `src/md_simulations/torch_potentials/build.py`
  (`build_spec` 126–168 split around a private `_scoring_system`, `build_potential` 214–279,
  `_build_native_potential` 296–325), `src/md_simulations/torch_potentials/__init__.py`, `docs/potentials.md`
  (after the backend paragraph, l. 46–61), new `tests/torch_potentials/native/test_virtual_hydrogens.py`.
- **Read:** decisions 28 and 29; `src/md_simulations/torch_potentials/protocol.py`;
  `src/md_simulations/torch_potentials/native/potential.py` `forces` 119–125.
- **Check:** `.venv/bin/pytest -q tests/torch_potentials -rs`.
- **Done:** `build_potential(top, amber_implicit_config, hydrogens="virtual")` returns a `MappedPotential` that
  satisfies `PotentialLike` with `n_atoms == len(pot.input_atoms)`, the heavy-atom count; `pot(x_heavy)` equals
  `build_potential(top, config)` at `pot.place(x_heavy)` to 1e-10 kJ/mol on ala2 and villin, for `(N_heavy, 3)` and
  `F = 3`; `pot.place(x)[..., input_atoms, :]` equals `x`; `pot.forces(x_heavy)` equals a central difference of
  `pot` (decision 19's step and tolerances) on `backend="native"` and on `backend="ase", platform="Reference"`;
  the native one passes a double-backward check; `constraints: hbonds` and `constraints="none"` give energies equal
  to 1e-8 kJ/mol; AWSEM and CGSchNet configs raise `ValueError` naming the engine, as do an unknown `hydrogens` or
  `rotors`; `hydrogens=None` leaves every existing test unchanged; `docs/potentials.md` documents the feature.
- **Risks:** the placement built from another `System` than the one scored (override applied after) → one
  `_with_constraints` config for both, the constraints-equality case; the ASE `Potential` has no `forces` → autograd
  through `MappedPotential.__call__`, the ASE case; `input_atoms` order vs `topology.subset` order → ascending,
  the `place` case.

1. `MappedPotential(inner: PotentialLike, placement: HydrogenPlacement)`: `n_atoms` (heavy count), `topology`
   (`inner.topology.subset(input_atoms)`, so heavy samples write as they are), `full_topology` (`inner.topology`),
   `input_atoms`, `place(x)`, `__call__(x, unitcell_lengths=None, unitcell_angles=None)` = `inner(placement(x),
   …)`, `forces(x)` by autograd as in `NativePotential.forces`, and `to(device, dtype)` moving the placement and
   forwarding to `inner.to` where it exists.
2. `build.py`: `_scoring_system(config, topology, positions, data_root, quiet) -> BuiltSystem` holds what
   `build_spec` does up to `system_spec`; `build_potential(..., hydrogens: Literal["virtual"] | None = None,
   rotors: Literal["staggered"] = "staggered")` validates both, raises for `config.engine != "amber"` when
   `hydrogens="virtual"`, builds the inner potential by today's routing and wraps it. The native route builds the
   `System` once for both `system_spec` and `HydrogenPlacement.from_system`; the ASE route builds it for the
   placement only.
3. Export `MappedPotential` and `HydrogenPlacement` from `src/md_simulations/torch_potentials/__init__.py`; document input order,
   `place`, `rotors`, the constraints equality and the ASE first-derivative limit in `docs/potentials.md`.

## C. CGSchNet behind the batch interface

### C5. Move the fake mlcg modules into a helper (haiku) — code — **done**

- **Touches:** `tests/torch_potentials/test_cgschnet_potential.py` (39–201 moved), new
  `tests/torch_potentials/cgschnet_fakes.py`.
- **Check:** `.venv/bin/pytest -q tests/torch_potentials/test_cgschnet_potential.py`.
- **Done:** the same tests pass, importing `_FakeAtomicData`, `_FakeSchNet`, `_FakeBondPrior`, the output heads,
  `_topology` and `_system` from the helper. A pure move.

### C6. Native CGSchNet kernel (sonnet + review) — code — **done**

- **Touches:** new `src/md_simulations/cgschnet/native.py`, new
  `tests/torch_potentials/native/test_cgschnet_native.py`.
- **Read:** `src/md_simulations/cgschnet/potential.py` `_energy` and `_static_batch` (476–537); `src/md_simulations/cgschnet/topology.py`
  `protein_beads` (368), `protein_neighbor_lists` (150).
- **Check:** `.venv/bin/pytest -q tests/torch_potentials/native/test_cgschnet_native.py -rs`.
- **Done:** a heterogeneous batch of two fake systems (different sizes, one lacking a prior term) equals
  `CGSchNetPotential` per system; `cgschnet_spec(ckpt, aa_topology)` maps all-atom positions to beads through
  `source`.
- **Risks:** Finding 8 → pad each term's energy to B, `test_missing_term_last_sample`; parameters must stay frozen
  → `test_no_grad_into_model`.

`cgschnet_spec_from_template(models, template, source)` (testable with the fakes) and `cgschnet_spec(ckpt,
aa_topology)` (beads from `protein_beads`); `register_kernel("cgschnet", …)` on import; the model rides in
`meta` and the key includes `id(model)`.

### C7. `CGSchNetPotential` frame batches apply each frame's excluded pairs (sonnet + review) — reproduced — **done**

Lines at `9a89480`. Decision 36 overrides decision 13 for this fix only; the class's interface stays.

- **Touches:** `src/md_simulations/cgschnet/potential.py` (`_static_batch` 499–537, `_prepare_template`
  539–551), `tests/torch_potentials/cgschnet_fakes.py` (gains `_FakeExcludingSchNet`, moved from
  `tests/torch_potentials/native/test_cgschnet_native.py` 272–288, whose import line follows), `tests/torch_potentials/test_cgschnet_potential.py`
  (new tests appended), `docs/potentials.md` (CGSchNet section, around l. 156).
- **Read:** decision 32 (the native kernel's fix for the same bug, `src/md_simulations/cgschnet/native.py` 64–95
  and 212–217); mlcg 0.3.0, `mlcg.datasets.h5_dataset_ng` 695–699 (`excluded_pairs` is `{"excluded_order",
  "index_mapping"}`, `(2, X)` bead pairs) if the uv cache holds it.
- **Check:** `.venv/bin/pytest -q tests/torch_potentials/test_cgschnet_potential.py
  tests/torch_potentials/native/test_cgschnet_native.py -rs`; the full `.venv/bin/pytest -q` and ruff before
  committing.
- **Done:** `test_excluded_pairs_follow_each_frame`: a `CGSchNetPotential` over `_FakeExcludingSchNet` and a bond
  prior, its template carrying `excluded_pairs = {"excluded_order": 2, "index_mapping": <bonded pairs>}`, returns
  for a multi-frame batch (≥ 3 distinct frames) the energies of each frame evaluated alone, and `forces()` of the
  batch equal each frame's alone; the test fails on the code before the fix (run it first, record the failure in
  the commit message). The existing tests of both test files pass with their bodies unchanged. A template without
  `excluded_pairs` builds the same batch as before. `docs/potentials.md` says each frame excludes its own pairs.
- **Risks:** chunking (`max_batch_frames`) → the cache is per frame count, so the test also runs with
  `max_batch_frames=2` on 3 frames; `to(device)` → `_prepare_template` moves the `excluded_pairs` tensors, so the
  cached copy is never on the old device (`test_to_moves_dtype_and_clears_the_cache` must keep passing); a
  `deepcopy`'d template still holds the one-frame pairs → the replaced dict must not alias `self._template`'s.
- **Stop if:** the real mlcg `AtomicData` keeps `excluded_pairs` somewhere other than an attribute dict, or a key
  besides `excluded_order` and `index_mapping` carries per-pair data that would also need replicating.

1. In `_static_batch`, after the neighbour-list loop: if `getattr(self._template, "excluded_pairs", None)` is not
   `None`, set `data.excluded_pairs = {**excluded, "index_mapping": (pairs.unsqueeze(1) + offsets).reshape(2,
   n_frames * X)}`, the same frame-major offsets as the neighbour lists (`offsets` already exists).
2. In `_prepare_template`, move every tensor value of `excluded_pairs` to `self._device` (integer dtype kept), as
   for `neighbor_list`; absent `excluded_pairs` is left absent.
3. Move `_FakeExcludingSchNet` to `cgschnet_fakes.py` unchanged; the native test imports it from there.
4. Write the test (energies and forces, frames vs singles, plus the chunked case), one docs sentence.

Real mlcg does not import on macOS: as an extra check the executor may repeat decision 32's recipe (mlcg 0.3.0
from uv's cache, `pyg_lib.ops.radius` stubbed, `StandardSchNet(excluded_order=2)`); the authoritative check on a
real checkpoint is cluster-only and goes to "Not verified".

## A. AWSEM

### A4. `AwsemEngine.scoring_system` and virtual sites (sonnet + review) — code — **done**

- **Touches:** `src/md_simulations/engines/awsem.py` (`build_system` 67–157: force list extracted to
  `_forces(oa, param_path)`), new `src/md_simulations/torch_potentials/native/virtual_sites.py`, `src/md_simulations/torch_potentials/native/energy.py` (virtual-site hook),
  `src/md_simulations/torch_potentials/native/spec.py` (`system_spec` raises for virtual sites until then),
  new `tests/torch_potentials/native/test_awsem.py`.
- **Read:** openawsem `openAWSEM.py` 146–230 (virtual sites) and `prepare_pdb` (355–).
- **Check:** `.venv/bin/pytest -q tests/torch_potentials/native/test_awsem.py tests/test_engines.py -rs`.
- **Done:** `build_spec(awsem_config, villin_topology, positions)` maps CA/CB/O from the all-atom input and
  places N/C/H as `ThreeParticleAverageSite`; `build_system` output is unchanged; `positions=None` raises;
  `spec.n_input` equals the topology's atoms; no data root and a relative `memory_pdbs` raise "No data root"
  (decision 27).
- **Risks:** glycine's CB bead → check what `prepare_pdb` writes, `test_glycine`; chain termini without N/H
  sites → case.
- **Stop if:** `prepare_pdb` renumbers residues so the CA/CB/O source atoms can't be matched by
  (residue index, name).

### A5. AWSEM force-by-force parity (sonnet + review) — code — **done**

- **Touches:** `tests/torch_potentials/native/test_awsem.py`; kernel fixes limited to `src/md_simulations/torch_potentials/native/kernels/custom_*.py`.
- **Check:** `.venv/bin/pytest -q tests/torch_potentials/native -rs`.
- **Done:** every force of an AWSEM villin spec with rama, contact, beta, helical and electrostatics on passes
  parity (decision 19: `assert_parity` on the bead `System`, plus the `build_spec` spec against `system_spec`),
  and so does the associative-memory force of a spec with an absolute `memory_pdbs` entry (decision 33);
  batch invariance across two AWSEM systems.
- **Note:** decision 25: the contact force's `addExclusion(e, e)` self pairs compile (checked in the E10 review);
  a `z_dependent` contact term would raise on `z` and is out of scope.
- **Stop if:** a gap needs a new force class or a `Continuous*` table (decision 8).

The associative-memory term builds since the A4 review (decision 33: `_forces` supplies the names openawsem's
`templateTerms` does not import).

### P9. Cache pair lists per batch (sonnet + review) — real data — **done**

- **Touches:** `src/md_simulations/torch_potentials/native/batch.py` (`CollatedTerm` 54–72: new `cache` field),
  `src/md_simulations/torch_potentials/native/pairs.py` (`pair_list` 30–93, `_keep` 96–107, `chunk_bounds` 13–28),
  `src/md_simulations/torch_potentials/native/kernels/nonbonded.py` (`energy` 125–141),
  `src/md_simulations/torch_potentials/native/kernels/custom_nonbonded.py` (`_group_pairs` 154–168, `energy`
  171–198), `src/md_simulations/torch_potentials/native/kernels/custom_gb.py` (`energy` 173–250, the `isin` at 182
  and `pairs` 188–200), `src/md_simulations/torch_potentials/native/kernels/custom_hbond.py`
  (`_donor_acceptor_pairs` 161–198, `energy` 201–221), `tests/torch_potentials/native/test_batch.py`,
  `docs/potentials.md` (§ The native path, collation bullet l. 207; benchmark paragraph l. 101–109).
- **Read:** decisions 11, 24, 26, 35, 37; `src/md_simulations/torch_potentials/native/potential.py` (`_collated`
  127–137).
- **Check:** `.venv/bin/pytest -q tests/torch_potentials/native -rs`; `.venv/bin/ruff check . && .venv/bin/ruff
  format --check .`; `.venv/bin/python examples/torch_potentials/benchmark_native.py --device cpu --repeats 2`
  before and after; the full `.venv/bin/pytest -q` before committing.
- **Done:** every parity, double-backward and batch-invariance test passes unchanged; a new test evaluates the same
  `CollatedSystem` twice under `torch.profiler` (CPU) and asserts that the second pass records no op whose name
  contains `sort`, `unique` or `isin`, both for a NoCutoff fixture (nonbonded + custom_gb) and for a cutoff one
  (K8's `CutoffNonPeriodic` and a `custom_nonbonded`/`custom_hbond` system with a cutoff); docs/potentials.md
  states the cache and records the CPU benchmark before/after (B = 1, 64, 256); the CUDA run is the user's.
- **Risks:** a cached list reused for a different batch → the cache lives on the `CollatedTerm`, which one
  `collate` call creates, never on a module or on `NativePotential` itself; `to()` already drops collated
  batches (`test_to_clears_cache`). A cutoff list cached across calls → the cutoff fixture test moves a pair
  across `r_c` between two calls and checks the energy follows. `custom_nonbonded`'s orientation and per-group
  repetition (decision 24) and `custom_hbond`'s exclusion by list index (decision 26) → their existing cases.
- **Stop if:** caching the exclusion filter under a cutoff needs memory of the order of all candidate pairs (more
  than one block per run); report the numbers instead.

1. `CollatedTerm.cache: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)`, documented as
   memoised position-independent data of this group (pair lists, masks), filled by its kernel on first use.
2. `pair_list(..., cache: dict | None = None)`: without a cutoff, the returned `(i, j)` are stored under a key
   naming the call (`"pairs"`, plus `"pairs:noexcl"` for `custom_gb`'s exclusion-free list) and returned as is
   on later calls. With a cutoff, cache the run layout (`torch.unique(sizes)` result, `triu_indices` per size,
   run starts) and, per run, the positions within the run's candidate array that are excluded (a `(E_run,)` long,
   computed once with `isin`); a later call builds each run's candidates, clears those positions in an all-true
   mask by indexing and applies only `r < r_c`. The sort by owner is skipped where the runs already come in
   sample order, or its permutation is cached.
3. Kernels pass `term.cache`. `nonbonded`: nothing else. `custom_nonbonded`: without a cutoff cache the result
   of `_group_pairs` too; with one, `_group_pairs` and the swap stay per call. `custom_gb`: cache `atoms` (the
   `isin` at 182) and both lists of `pairs()`. `custom_hbond`: without a cutoff cache `(donor, acceptor)`; with
   one, cache `chunk_bounds` (a host sync) and each run's exclusion-kept candidate rows, so a call does only the
   distance selection.
4. The profiler test helper collects `prof.key_averages()` names; keep it in `test_batch.py`.
5. Record the before/after table in docs/potentials.md's benchmark paragraph (CPU, `--repeats 2`), with the date
   and machine; no threshold.

### P10. `torch.compile` experiment (sonnet + review) — real data — **done**

- **Touches:** `src/md_simulations/torch_potentials/native/energy.py` (`energy` 10–32),
  `src/md_simulations/torch_potentials/native/potential.py` (`__init__` 27–49, `__call__` 80–117),
  `examples/torch_potentials/benchmark_native.py` (`main` 146–237, `_native_step` 89–97, `_profile` 119–143),
  new `tests/torch_potentials/native/test_compile.py`, `docs/potentials.md` (`NativePotential` bullet l. 409–417,
  benchmark paragraph l. 101–109).
- **Read:** decision 37; P9's section; `src/md_simulations/torch_potentials/native/registry.py` (`kernel` 65–71).
- **Check:** `.venv/bin/pytest -q tests/torch_potentials/native -rs`;
  `.venv/bin/python examples/torch_potentials/benchmark_native.py --device cpu --repeats 2 --compile`;
  `.venv/bin/ruff check . && .venv/bin/ruff format --check .`; the full `.venv/bin/pytest -q` before committing.
- **Done:** `energy(pos, collated, *, compile=False)` and `NativePotential(..., compile=False)` exist and change
  nothing by default; with `compile=True`, `test_compile.py` shows energies and forces equal to eager within
  decision 5's tolerances on the ala2, villin (OBC2) and one cutoff fixture system, and either double backward
  equals eager or the module falls back to eager for it and the test pins that fallback; the tests skip with a
  reason where `torch.compile` cannot run (probe a one-line function once per session); the benchmark's
  `--compile` compiles the native path and states it in the header; docs/potentials.md records the CPU
  measurement and the double-backward behaviour; the default stays off (the user decides after the CUDA run).
- **Risks:** recompilation on every new pair count (dynamic shapes) → compile with `dynamic=True` and count
  recompiles over two batch sizes in the test (`torch._dynamo.utils.counters` or `torch._logging`); the pair build
  (data-dependent shapes, host syncs) inside the compiled region → keep it eager (P9's cache makes it a lookup
  without a cutoff; the benchmark has one, decision 38, so its pair count changes per call)
  and compile only the per-kernel energy given the pairs, so graph breaks stay out of the hot path; a
  module-level compiled function reused across devices/dtypes → key the compiled callables by kernel name only
  and let dynamo guard the rest.
- **Stop if:** compiled energies differ from eager beyond decision 5's tolerances, or `torch.compile` fails on
  the Mac for reasons unrelated to the code (report the error; do not pin a torch version).

1. Probe first, on the Mac: compile `kernel("nonbonded").energy` with `dynamic=True`, compare to eager and try
   `torch.autograd.grad(..., create_graph=True)` then a second grad. Record what happens in the ticket's commit
   message and in docs.
2. `energy(..., compile=False)`: with `compile=True` each group's `kernel(name).energy` is replaced by a
   `torch.compile(fn, dynamic=True)` wrapper held in a module-level dict keyed by kernel name (built lazily).
3. Double backward: if step 1 shows compiled graphs do not support it, `NativePotential(compile=True)` documents
   "first derivatives only" and raises a clear `RuntimeError` naming `compile=False` when a second derivative is
   taken (or evaluates eagerly when `torch.is_grad_enabled()` and the input's graph requires it, if that is
   simpler and pinned by a test). Either way the behaviour is written down exactly.
4. `--compile` flag on the benchmark: passes `compile=True` to `energy`; the warm-up step of `_timed` already
   absorbs the compile time; print it separately (time of the first step).
5. docs/potentials.md: the option, its default, the double-backward behaviour and the CPU numbers.

### P11. Mixed precision (sonnet + review) — real data — **done**

- **Touches:** `src/md_simulations/torch_potentials/native/batch.py` (`collate` 115–170, `_collate_group`
  173–231, `_cast` 93–96), the four pair kernels (`src/md_simulations/torch_potentials/native/kernels/nonbonded.py`,
  `custom_nonbonded.py`, `custom_gb.py`, `custom_hbond.py`, their `energy`),
  `src/md_simulations/torch_potentials/native/potential.py` (`__init__`, `_collated` cache key),
  `src/md_simulations/torch_potentials/build.py` (`build_potential` 236–326, `_build_native_potential` 371–407),
  `examples/torch_potentials/benchmark_native.py` (`--dtype` option in `main`), new
  `tests/torch_potentials/native/test_precision.py`, `docs/potentials.md`.
- **Read:** decisions 5, 35, 37, 39; P9's and P10's sections (their cache and compile seams stay intact).
- **Check:** `.venv/bin/pytest -q tests/torch_potentials/native -rs`;
  `.venv/bin/python examples/torch_potentials/benchmark_native.py --device cpu --repeats 2 --dtype mixed`;
  `.venv/bin/ruff check . && .venv/bin/ruff format --check .`; the full `.venv/bin/pytest -q` before committing.
- **Done:** `NativePotential(..., precision="mixed")` and `build_potential(..., precision="mixed")` exist, default
  `"double"` with every existing test unchanged; `test_precision.py` measures mixed vs double energies and forces
  on the ala2, villin (vacuum, OBC2, GBn2) and AWSEM fixtures, and the tolerance it asserts is the measured
  maximum rounded up, stated in docs/potentials.md (target: energies below 0.02 kJ/mol, an order below float32's
  0.2); energies come back float64 and double backward works in mixed; benchmark `--dtype mixed` runs and the
  header says so.
- **Risks:** positions or distances computed in float32 (catastrophic cancellation in `pos[i] - pos[j]` for
  large coordinates) → distances in float64, cast after `vector_norm`; a test translates a system by 10 nm and
  checks the mixed energy moves by less than the tolerance. Accumulation in float32 (the `index_add` into the
  `(B,)` totals, `custom_gb`'s computed-value sums) → cast each pair energy to `pos.dtype` before `index_add`,
  pinned by a 256-sample batch staying within tolerance. `precision="mixed"` with float32 inputs or on the ASE
  route → `ValueError` naming the option.
- **Stop if:** the measured mixed error on any fixture exceeds 0.05 kJ/mol (report the per-force numbers instead
  of loosening the target), or mixed needs edits outside the four pair kernels.

1. `collate(..., pair_dtype: torch.dtype | None = None)`: when set, floating `particle` and `params` tensors of
   groups whose kernel is `nonbonded`, `custom_nonbonded`, `custom_gb` or `custom_hbond` are cast to it
   (`meta` tables follow the parameters' dtype, as the expression compiler already does); every other group and
   the positions keep `dtype`.
2. Kernel rule, written in each of the four kernels' docstrings: distances (and `custom_hbond`'s coordinates
   differences) are computed in `pos.dtype` and cast to the parameters' dtype; the pair expression runs in that
   dtype; each pair energy is cast back to `pos.dtype` before it is summed. In double precision every cast is a
   no-op, so parity is untouched.
3. `NativePotential(..., precision: Literal["double", "mixed"] = "double")`: `"mixed"` collates with
   `pair_dtype=torch.float32` and requires the evaluation dtype to be float64 (`ValueError` otherwise); the
   precision joins the docstring, not the cache key (it is fixed per instance).
4. `build_potential(..., precision=None)`: passed to `NativePotential`; `ValueError` when it is not `None`/
   `"double"` and the route is not native.
5. Benchmark `--dtype {float64,float32,mixed}`: `mixed` = float64 positions with `pair_dtype=torch.float32`.
6. docs/potentials.md: the option, the measured tolerance, and that parity (decision 5) holds for double only.

### P12. Per-term energy decomposition (sonnet + review) — code — **done**

Lines at `8f0f22f`. Runs after P11's review. No kernel, default or existing result changes (decision 40).

- **Touches:** `src/md_simulations/torch_potentials/native/spec.py` (new `TermLabel`; `TermSpec` 20–45: `label`
  field; `system_spec` 87–109), `src/md_simulations/torch_potentials/native/batch.py` (`CollatedTerm` 53–86:
  `labels` field; `collate` 137–208; `_collate_group` 211–268),
  `src/md_simulations/torch_potentials/native/energy.py` (`energy` 101–132; new `energy_terms`),
  `src/md_simulations/torch_potentials/native/potential.py` (`__call__` 101–141; new `energy_terms` after
  `forces` 143–149), `src/md_simulations/torch_potentials/native/__init__.py` (exports),
  `src/md_simulations/torch_potentials/mapped.py` (new `energy_terms` after `forces` 99–107),
  `src/md_simulations/cgschnet/native.py` (`_make_term` 53–97, `cgschnet_spec_from_template` 123–156),
  `src/md_simulations/torch_potentials/build.py` (`_native_gap` 382–383, message only), new
  `tests/torch_potentials/native/test_terms.py`, `tests/torch_potentials/native/test_cgschnet_native.py` (one
  label case), `docs/potentials.md` (§ The native path: Specs bullet l. 302–310, Kernels bullet l. 353–359,
  `NativePotential` bullet l. 526–540; heavy-atom paragraph l. 64–87).
- **Read:** decisions 3, 5, 34, 39, 40; `tests/torch_potentials/native/parity.py` (`subsystem` 156–165,
  `openmm_terms` 167–205); `tests/torch_potentials/native/test_awsem.py` (`scored` 64–69, `_bead_positions`
  89–91); `tests/torch_potentials/native/test_virtual_hydrogens.py` (`ala2_built` 51–58, `_heavy` 67–69);
  `tests/torch_potentials/native/test_compile.py` (`_compile_runs` 25–32);
  `src/md_simulations/torch_potentials/build.py` (`build_calculator` 192–232, the `groups` semantics).
- **Check:** `.venv/bin/pytest -q tests/torch_potentials/native -rs`; `.venv/bin/ruff check . && .venv/bin/ruff
  format --check .`; the full `.venv/bin/pytest -q` before committing.
- **Done:** every existing test passes unchanged; `test_terms.py` shows, on every fixture system of
  `parity.build_fixture_systems()`, the AWSEM villin bead spec (all-atom input through `source`) and the ala2
  `MappedPotential` (heavy-atom input): the entries of `energy_terms` sum to `energy` (`rtol=1e-12`), each entry
  equals OpenMM Reference's energy of that force alone (`openmm_terms(system, pos)[label.index]`, decision 5's
  tolerances), every force without an entry has OpenMM energy 0, and AWSEM's three `beta_term_*` forces have
  three distinct entries; labels are unique per system and equal across two `system_spec` calls; a heterogeneous
  batch (villin amber14 + amber19 vacuum: CMAP in one sample; ala2 vacuum + OBC2: `CustomGBForce` in one) gives
  0 for the samples without the force, and a batch of ala2 with and without a force inserted at index 0 (the
  bonded groups merge, their labels differ) splits each group's energy per sample; `groups=` selects as
  OpenMM's `getState(groups=...)` on a system with forces in two groups; `energy_terms` works with
  `compile=True` (skipped where `torch.compile` cannot run, as in `test_compile.py`) and with
  `precision="mixed"` (entries sum to the mixed total); a CGSchNet spec labels its terms
  `"<k>:cgschnet:<name>"`, `k` the term's index before pruning (a pruned prior leaves a gap);
  docs/potentials.md documents `TermLabel`, `energy_terms`, `groups`, the per-sample rule and forces per term.
- **Risks:** a group merging members of different labels reported under one of them → the inserted-force batch
  above. The default path slowed or changed by the masking → `energy(groups=-1)` keeps today's loop (sum of
  the group energies, no mask), pinned by the existing parity and compile tests passing unchanged. A label
  landing in `key` and splitting groups → assert `len(collate(specs).groups)` is unchanged for the
  heterogeneous batches. `MappedPotential` over an ASE inner → `TypeError` test (build with `backend="ase"`).
- **Stop if:** a kernel's `from_force` returns more than one `TermSpec` for one force (one label would then name
  two terms; decision 40 assumes it does not), a fixture or AWSEM system has more than 32 forces
  (`openmm_terms` cannot isolate them), or a per-term energy misses OpenMM's beyond decision 5 while the total
  passes parity (report the force).

1. `spec.py`: `@dataclass(frozen=True) class TermLabel` with `index: int`, `kind: str`, `name: str`, `group:
   int` and `__str__` as decision 40 (a); `TermSpec.label: TermLabel | None = None` (not read by `term_key`).
   `system_spec`: for force `i`, `TermLabel(i, type(force).__name__, force.getName(), force.getForceGroup())` is
   set on each `TermSpec` `from_force` returns (`dataclasses.replace` or assignment); forces read by duck typing,
   still no openmm import.
2. `batch.py`: `CollatedTerm.labels: dict[TermLabel, Tensor] = field(default_factory=dict, compare=False)`,
   label → sorted `(S,)` long samples on `device`. `collate` passes the group name to `_collate_group`, which
   builds it from its `entries`; an unlabelled member gets `TermLabel(-1, term.kernel, <group name>, 0)`, whose
   `str` is replaced by the bare group name in `energy_terms`' keys.
3. `energy.py`: a private generator yields `(term, e)` per group after `_kernel_energy` and the shape check (the
   loop now in `energy`); with `groups != -1` it skips groups with no selected label and zeroes the samples of
   unselected labels. `energy(pos, collated, *, compile=False, groups=-1)` sums it (no mask at `-1`);
   `energy_terms(pos, collated, *, compile=False, groups=-1) -> dict[str, Tensor]` scatters each `e` to its labels
   (`e` itself when the group has one label covering all its samples, else `e` masked by `index_select`/zeros).
   One `_selected(groups)` helper turns `-1`/bitmask/set into a predicate; validate as `build_calculator` does.
4. `potential.py`: factor `__call__`'s checks and casting into one private method; `energy_terms(positions,
   groups=-1) -> dict[str, Tensor]`, each entry cast back and squeezed like `__call__`'s result; docstring:
   forces per term by one `autograd.grad(..., retain_graph=True)` each. `mapped.py`: `energy_terms(positions,
   groups=-1)` = `inner.energy_terms(self.place(positions), groups)`, `TypeError` if `inner` lacks it.
5. `cgschnet/native.py`: `_make_term(..., label)`; `cgschnet_spec_from_template` numbers the terms by their
   position in `models` (before `prune_empty_terms`) and passes `TermLabel(k, "cgschnet", name, 0)`.
6. `build.py`: `_native_gap`'s message for `groups` becomes "build_potential's native route takes no force
   groups (NativePotential.energy_terms(groups=...) selects them)"; the routing stays.
7. `__init__.py` exports `TermLabel` and `energy_terms`; docs/potentials.md as Done says, with a short example.

### P13. Sync-free `select` (sonnet + review) — real data — **done**

Lines at `ff52e5c`; P12 does not touch `expressions/`, but it moves docs/potentials.md lines. Decision 42 (a).

- **Touches:** `src/md_simulations/torch_potentials/native/expressions/compile.py` (module docstring 1–7,
  `_guarded` 270–287, `_select` 290–299), `tests/torch_potentials/native/test_expressions.py` (`test_select`
  250–256, `test_select_gradient_finite` 457–472, `test_select_gradient_all_or_none_selected` 474–480; new
  tests beside them), `tests/torch_potentials/native/test_compile.py` (one graph-break test), `docs/potentials.md`
  (the `select` sentence of the expressions bullet l. 512–516; the benchmark paragraph l. 126–131 naming the
  `argmax`; the compile section's "host syncs of the guarded `select`" l. 173–174).
- **Read:** decisions 22, 39, 42; `tests/torch_potentials/native/test_compile.py` (`_compile_runs` 25–32,
  `test_villin_kernels_stay_under_the_recompile_limit` 159–173).
- **Check:** `.venv/bin/pytest -q tests/torch_potentials/native -rs`; `.venv/bin/python
  examples/torch_potentials/benchmark_native.py --device cpu --repeats 2` and the same with `--compile`, before
  and after; `.venv/bin/ruff check . && .venv/bin/ruff format --check .`; the full `.venv/bin/pytest -q` before
  committing.
- **Done:** every existing expression, parity, double-backward and compile test passes unchanged; a new test
  evaluates a `select` expression with a vector condition (`OBC2_I` of the test module, and `select(x, 1/x, 0)`)
  with `torch.Tensor.__bool__`, `torch.Tensor.item` and `torch.argmax` monkeypatched to raise, and passes; where
  CUDA exists the same runs under `torch.cuda.set_sync_debug_mode("error")` (skipped otherwise, with a reason);
  a test in `test_compile.py` shows a `CompiledExpression` with a vector `select` compiles with
  `torch._dynamo.explain(...)` reporting `graph_break_count == 0` (skipped where `torch.compile` cannot run);
  `test_select_gradient_finite` gains the OBC2/GBn2 `I` expression at points on both sides of
  `r + sr2 = or1` and at `r = sr2` (first and second derivatives finite); docs/potentials.md states the new
  rule (both branches evaluated, unchosen entries at 1.0, no host sync) and records the CPU benchmark before/after
  (eager and `--compile`) with date and machine; the CUDA run is the user's.
- **Risks:** a singular fallback giving a NaN gradient at second order → the existing `test_select_gradient_finite`
  cases (`1/x`, `sqrt(x-1)`, `log(x-1)`) at `create_graph=True`, plus one whose fallback point 1.0 is itself
  singular (`select(step(x-2), 1/(x-1), 0)` at x = 0). A branch reading a variable of another shape than the
  condition (a per-term parameter beside a per-pair `r`, a scalar global) → replace only variables with more than
  one element, broadcast against the mask as today; `test_select` and the GB parity cases. A condition that is a
  Python number (`select(1, x, y)`) → choose in Python, no tensor; `test_select`'s third case.
- **Stop if:** any existing test needs a changed tolerance or expectation, or a parity case goes NaN.

1. `_guarded(node, mask, ctx)`: keep its signature; for each free name whose value is a tensor with more than one
   element, `env[name] = torch.where(mask.expand(shape), full, full.new_ones(()))` (shape as today). No
   `argmax`, no reads of the mask's values. Rewrite its docstring: the input-side `where` gives an unchosen entry
   a zero cotangent at every order, so the fallback need not be regular; the forward may be non-finite there and
   is discarded.
2. `_select(node, ctx)`: evaluate the condition; if it is not a `Tensor`, return the chosen branch's
   `_evaluate` (Python, no sync). Otherwise always `torch.where(mask, _guarded(a, mask, ctx), _guarded(b, ~mask,
   ctx))`, broadcast to `torch.broadcast_shapes` of the three; the `numel() == 1` and the `any`/`all` branches
   go. Docstring: no host sync.
3. Module docstring and docs: decision 22's "a host sync per `select`" is gone; note that
   `torch.autograd.detect_anomaly` may flag a discarded branch.
4. Tests as Done says; the sync test is a helper in `test_expressions.py` (a context manager patching the three
   names), not a fixture. `test_select_gradient_all_or_none_selected`'s docstring ("evaluates one branch only")
   may be reworded; its assertions stay.
5. Record in the commit message how many graph breaks `custom_gb.energy` shows under `torch._dynamo.explain` on
   the ala2 OBC2 fixture before and after (the `pair_list` break stays, decision 42 (d)).

### P14. `index_select` gathers (sonnet + review) — real data — **done**

Lines at `ff52e5c`; P12 moves `energy.py` (the `source` gather, l. 116 here). Decision 42 (b).

- **Touches:** `src/md_simulations/torch_potentials/native/geometry.py` (new `take`; `dihedral` 30–32),
  `src/md_simulations/torch_potentials/native/kernels/bonded.py` (`energy` 84–102: l. 88, 91),
  `kernels/custom_bonded.py` (`_geometry` 108–115), `kernels/custom_compound.py` (`energy` 100–112: l. 109),
  `kernels/custom_gb.py` (`_gather` 153–166: l. 165; `pairs` l. 211), `kernels/custom_hbond.py` (`energy`
  241–268: l. 258, 261, 262, 264), `kernels/custom_nonbonded.py` (`energy` 171–215: l. 199, 207),
  `kernels/nonbonded.py` (`energy` 125–151: l. 142, 143, 149), `src/md_simulations/torch_potentials/native/energy.py`
  (`energy`: `pos[collated.source.clamp(min=0)]`), `src/md_simulations/torch_potentials/native/virtual_sites.py`
  (`place_virtual_sites` 78–85: the `x[sites["parents"]]` gather), `tests/torch_potentials/native/test_batch.py`
  (new profiler test beside P9's), `docs/potentials.md` (benchmark paragraph; Kernels bullet).
- **Read:** decisions 23, 41, 42; P9's section (its profiler helper in `test_batch.py`);
  `src/md_simulations/torch_potentials/hydrogens.py` l. 43 (the `index_select` precedent).
- **Check:** `.venv/bin/pytest -q tests/torch_potentials/native -rs`; `.venv/bin/python
  examples/torch_potentials/benchmark_native.py --device cpu --repeats 2` before and after;
  `.venv/bin/ruff check . && .venv/bin/ruff format --check .`; the full `.venv/bin/pytest -q` before committing.
- **Done:** every parity, double-backward, batch-invariance, precision and compile test passes unchanged; no
  `pos[`/`x[` advanced-indexing gather of a differentiable tensor is left in `native/` (`rg -n 'pos\['` over
  `src/md_simulations/torch_potentials/native` lists only no-grad code, i.e. `pairs.py`'s cutoff selection); a new
  test runs forward and backward of `energy()` under `torch.profiler` (CPU) on the ala2 OBC2 fixture (`nonbonded`
  + `custom_gb`, cutoff) and on a `custom_nonbonded` fixture, B = 4, and asserts no op name contains `index_put`
  or `sort` (with P9's cache warm, i.e. on the second pass); docs/potentials.md records the CPU benchmark
  before/after with date and machine; the CUDA run is the user's.
- **Risks:** a 2-D index (`(k, M)` atoms, `(V, 3)` parents) passed whole → `take` flattens and reshapes, pinned
  by a unit test of `take` against `x[index]` for 1-D and 2-D indices and by AWSEM's virtual-site parity. Sums in
  another order moving a parity case past decision 5's tolerances → none expected (`index_add` of the same terms);
  stop if one does. A gather of a computed value inside `custom_gb` (differentiable, `(N,)`) → covered by the GB
  parity and double-backward cases.
- **Stop if:** the profiler test still sees `index_put` or `sort` from code outside **Touches**, or a gather needs a
  non-long or non-contiguous index (report it).

1. `geometry.take(x: Tensor, index: Tensor) -> Tensor`: rows of `x` along dim 0 at a long `index` of any shape,
   `x.index_select(0, index.reshape(-1)).reshape(*index.shape, *x.shape[1:])`; docstring: its backward is
   `index_add` (no sort), unlike `x[index]`'s `index_put` with accumulate.
2. Replace each listed gather of positions, parameters and computed values by `take(...)`; `dihedral` uses it.
   Integer bookkeeping (`term_batch[...]`, `particle_batch[i]`, pair and owner arrays) and the no-grad distance
   selection in `pairs.py` stay as they are; `virtual_sites`' `index_put` (no accumulate) stays.
3. The profiler test reuses P9's helper that collects `prof.key_averages()` names.
4. docs/potentials.md: one sentence in the Kernels bullet (gathers use `index_select`, why) and the benchmark rows.

### P15. `compile=` on `build_potential` (sonnet + review) — real data — **done**

Lines at `ff52e5c`; P12 changes only `_native_gap`'s message in `build.py`. Decisions 39 (c) and 42 (c).

- **Touches:** `src/md_simulations/torch_potentials/build.py` (`build_potential` 236–336: signature, docstring,
  the native call 310–319; `_require_native_precision` 339–345; `_build_native_potential` 391–429, the
  `NativePotential(...)` call l. 426), `tests/torch_potentials/native/test_compile.py` (new test),
  `docs/potentials.md` (compile section l. 133–179, "To try it" l. 177–179; `NativePotential` bullet l. 532–546).
- **Read:** decisions 39, 41, 42; `tests/torch_potentials/native/test_precision.py`
  (`test_build_potential_takes_precision_on_the_native_route_only` 211–235, the config pattern to copy).
- **Check:** `.venv/bin/pytest -q tests/torch_potentials/native/test_compile.py
  tests/torch_potentials/native/test_precision.py tests/torch_potentials/native/test_potential.py -rs`;
  `.venv/bin/ruff check . && .venv/bin/ruff format --check .`; the full `.venv/bin/pytest -q` before committing.
- **Done:** `build_potential(..., compile=False)` exists, keyword-only after `precision`; a test builds the ala2
  OBC2 config with `compile=True` and asserts the returned `NativePotential` evaluates compiled (its `_compile` is
  true) and, with `hydrogens="virtual"`, that the `MappedPotential`'s `inner` does; `compile=True` with
  `backend="ase"`, with `"auto"` falling back to ASE (explicit solvent, as `test_potential.py`'s case) and on the
  CGSchNet route raises `ValueError` naming `compile`; the default builds an eager potential; docs/potentials.md
  documents the option, the default, that second derivatives raise under it, the first-step cost (11–36 s on the
  user's RTX 4060) and decision 42's CUDA table, and drops "`build_potential` does not pass it on".
- **Risks:** the ASE fallback under `"auto"` silently ignoring `compile=True` → the explicit-solvent case above.
  The flag reaching `NativePotential` but not through `MappedPotential` → the `hydrogens="virtual"` case. A
  compiled test that compiles for minutes → assert the flag, do not evaluate a batch (the existing compile tests
  already evaluate).
- **Stop if:** passing the flag needs a change to `NativePotential` or `MappedPotential` themselves.

1. `build_potential(..., compile: bool = False)`; docstring `:param compile:` as `NativePotential`'s plus "first
   derivatives only; the first call compiles (seconds to a minute)".
2. Generalise `_require_native_precision` into `_require_native(route, *, precision, compile)` raising one
   `ValueError` per offending option (messages keep `precision=...`, new `compile=True is a native-potential
   option ...`); call it where `_require_native_precision` is called today (CGSchNet and ASE routes).
3. `_build_native_potential(..., compile: bool = False)` passes it to `NativePotential`; `_map_hydrogens` wraps
   that instance as today.
4. docs/potentials.md: the CUDA table of decision 42 (s/step and peak MiB at B = 64/256 for float64, mixed,
   float32 and both compiled rows, ASE row, max |dE|), the first-step cost, and "the default stays off"; replace the
   compile section's "On the CPU compilation does not pay" with decision 43's re-measured CPU numbers.

### P16. CUDA test failures: device-side constants and the out-of-int-range table index (sonnet + review) — real data — **done**

Lines at `7c9c0cf`. Decision 45. Evidence, from the user's run on Linux x86_64, RTX 4060, torch 2.13+cu130
(`.venv/bin/pytest -q tests/torch_potentials/native/test_expressions.py -rs`, 3 failures):
(1) `test_select_runs_under_cuda_sync_debug_mode` raised "called a synchronizing CUDA operation" at
`expressions/compile.py:41` in `_tensor`, `torch.tensor(x, dtype=like.dtype, device=like.device)`, for the literal
`0` of `select(x, 1/x, 0)` (via `_guarded`, l. 289). Every numeric literal of every compiled expression is a
host-to-device copy per call on CUDA, so this is a performance bug for all expressions with constants.
(2, 3) `test_discrete_table_clamps_like_openmm[1]` and `[2]` (l. 738) fail only at the point 1e30 (index 6): OpenMM
converts the index to a C++ int, which is undefined behaviour for 1e30; arm64 (the Mac, where E6 was verified)
saturates to `INT_MAX` (top end), x86_64 gives `INT_MIN` (bottom end). The native lookup clamps to the top end on
every platform.

- **Touches:** `src/md_simulations/torch_potentials/native/expressions/compile.py` (`_tensor` 35–41, its callers
  `_unary`/`_binary` 44–51 and `_evaluate` 254–269, `_guarded` 289, `CompiledExpression.__call__` 324),
  `src/md_simulations/torch_potentials/native/expressions/tables.py` (`lookup` 70–87, the scalar argument l. 74),
  `src/md_simulations/torch_potentials/native/kernels/cmap.py` (`energy` l. 105, `torch.as_tensor(..., device=)`
  per call), other `native/` files only if the audit finds a per-call host transfer on device data,
  `tests/torch_potentials/native/test_expressions.py` (`test_discrete_table_clamps_like_openmm` 730–742, new
  test beside the `select` tests), `docs/potentials.md` (discrete tables, l. 594–600).
- **Read:** decisions 22, 42 (a), 43; `tests/torch_potentials/native/test_expressions.py` (the P13 sync test and
  its patching helper, `test_select_runs_under_cuda_sync_debug_mode`).
- **Check:** `.venv/bin/pytest -q tests/torch_potentials/native -rs`; `.venv/bin/python
  examples/torch_potentials/benchmark_native.py --device cpu --repeats 2` (mixed precision) and the same with
  `--compile`, before and after, back to back; `.venv/bin/ruff check . && .venv/bin/ruff format --check .`; the full
  `.venv/bin/pytest -q` before committing. The CUDA sync-debug test and the full `tests/torch_potentials` run on
  CUDA are the user's.
- **Done:** all existing tests pass unchanged apart from the removed `1e30` point; a CPU-side test fails on the old
  code and passes on the new one: it patches `torch.tensor` (and `torch.as_tensor`) to raise, evaluates a
  compiled expression with constants (`select(x, 1/x, 0)`, `2*x + 1`, `x^2`, a `min`/`max` with a literal) after
  one warm-up call, and a discrete-table lookup with a float argument, and none of them calls the patched
  functions (CPU has no copy to see, so the call itself is the evidence); a constant is created on the input's
  device (`like.new_full(...)`, `torch.full_like` or a Python scalar where the torch op takes one, optionally cached
  per (value, dtype, device)); the audit of the per-call paths of `native/` (kernels, geometry, pairs, energy,
  batch, potential) for `torch.tensor(..., device=...)`, `.item()`, `bool(tensor)`, `.tolist()`, `.cpu()` fixes
  each that runs per call on device data and the commit message lists what remains and why (for example the
  batch-time `pair_list`/`chunk_bounds` syncs that a cached plan skips); the clamp test no longer uses `1e30`
  (the other out-of-range points stay) and its docstring says why; docs/potentials.md (discrete tables) states that
  an index beyond the int range is undefined in OpenMM and platform-dependent there, while the native lookup
  clamps; the CPU benchmark before/after (mixed, eager and `--compile`) is recorded in the commit message.
- **Risks:** a constant of the wrong dtype (a float32 or mixed-precision `like` given a float64 constant promotes
  the result) -> a test with a float32 and a float64 `like` asserts the result dtype; the gradient of an
  expression through a constant (`x^2`, `2*x`) and a double backward -> the existing gradient and double-backward
  tests; a constant cached across `torch.compile` calls, or across devices -> the existing `test_compile.py` cases
  and a key of (value, dtype, device); a `like` that is an integer tensor (a table index) -> the discrete-table
  tests.
- **Stop if:** an existing test needs a changed tolerance or expectation, or the audit finds a per-call sync that
  needs a change to the `Batch` or `CollatedTerm` structure.

1. `compile.py`: `_tensor(x, like)` returns a 0-dim tensor of `like`'s dtype and device made on the device
   (`like.new_full((), x)`), not by a host copy; with `like` `None` it stays `torch.tensor(x, dtype=float64)`.
   Docstring says why. Keep the broadcasting and gradient behaviour of today (a constant has no gradient).
2. `tables.py`: the float argument of `lookup` becomes a tensor made without a host copy of the device of the other
   arguments (or of `values` when all are floats); `cmap.py`'s `energy` takes its `coeff` through a per-(dtype,
   device) cache or `meta`'s tensor `.to(...)`, not `torch.as_tensor(...)` of a host array per call.
3. Audit: `rg -n 'torch\.(as_)?tensor\(|\.item\(\)|bool\(|\.tolist\(\)|\.cpu\(\)'
   src/md_simulations/torch_potentials/native` and sort each hit as build-time, per-batch (cached) or per call on
   device data; fix the last kind.
4. Tests as Done says: the no-`torch.tensor` test is a helper beside P13's sync helper, not a fixture; the clamp
   test drops `1e30` from `out_of_range` and says in its docstring that OpenMM's result there is undefined (arm64
   saturates high, x86_64 low).
5. docs/potentials.md as Done says; record the CPU benchmark before/after in the commit message.

### P17. Keep term caches under `torch.inference_mode` (sonnet + review) — real data — **done**

Lines at `58c0fac`. Decisions 38, 46. Evidence: P16's review. `energy.py` l. 148–157 replaces `term.cache` with `{}`
for every group on every call under `torch.inference_mode`, so `pair_list`'s plan and finished list
(`pairs.py` 118–156, `_plan`'s `.tolist()` syncs, `_keep`'s `isin().nonzero()`), `custom_gb`'s `atoms`
(`isin().nonzero()`, l. 192), `custom_hbond`'s layout, runs and pairs (l. 209–238), `custom_nonbonded`'s `grouped`
list (l. 192–197) and `cmap`'s `coeff/<dtype>/<device>` copy (l. 105–108) are rebuilt per call. Under `no_grad`
they persist. The user runs the potential in an energy-only evaluation loop of a training run and wants it fixed.

- **Touches:** `src/md_simulations/torch_potentials/native/energy.py` (`_group_energies` 148–157, `energy`'s
  docstring l. 180), `src/md_simulations/torch_potentials/native/pairs.py` (`_plan`, `_keep`, `pair_list`), `src/md_simulations/torch_potentials/native/batch.py` (the
  helper; `CollatedTerm.cache` docstring l. 62), `src/md_simulations/torch_potentials/native/kernels/custom_gb.py`, `custom_hbond.py`,
  `custom_nonbonded.py`, `cmap.py` (the cache fills listed above), `src/md_simulations/torch_potentials/native/potential.py` (`_collated`, if a
  first call under inference mode leaves the collated system unusable for autograd),
  `tests/torch_potentials/native/test_batch.py` (P9's inference test l. 603), `test_potential.py`,
  `test_compile.py` (l. 93), `docs/potentials.md` (l. 423), CLAUDE.md only if it states the old behaviour.
- **Read:** decisions 38, 46; P9's inference-mode test and the `pair_list` counting helper of P9's and P16's
  tests (patching `.tolist`, `torch.nonzero`, `Tensor.cpu`); `tests/torch_potentials/native/test_compile.py`.
- **Check:** `.venv/bin/pytest -q tests/torch_potentials/native -rs`; `.venv/bin/python
  examples/torch_potentials/benchmark_native.py --device cpu --repeats 2` before and after;
  `.venv/bin/ruff check . && .venv/bin/ruff format --check .`; the full `.venv/bin/pytest -q` before committing.
- **Done:** under `torch.inference_mode` a second `energy` call on one `CollatedSystem` does no pair-plan rebuild
  and no `.tolist()`, `.cpu()` or `nonzero` for cached data (counted by patching, as P9's and P16's tests do, over
  ala2/villin groups with a cutoff and without, a `custom_gb` group with fewer samples than the batch, a
  `custom_hbond` and a CMAP group), and the test fails on the old code; an entry first built under inference mode
  works in a later gradient call (energies and forces equal to a never-inference run) and one first built with
  autograd works in a later inference call; inference mode, then a grad call, then inference mode again gives
  correct energies and forces, also through `NativePotential` (whose first call is under inference mode);
  nothing position-dependent or requiring grad is cached (a test asserts every cache entry is a non-inference
  tensor with `requires_grad` false, or a plan/tuple of such); P9's test still passes; `test_compile.py` passes
  with no new graph break (compare `torch._dynamo.explain` or the existing break count before and after);
  docs/potentials.md says the caches persist under `no_grad` and `inference_mode`; a short CPU benchmark (energy
  only under inference mode, B = 64, before and after) is in the commit message.
- **Risks:** an entry built under inference mode with autograd later reading it (`Inference tensors cannot be saved
  for backward`) -> the mixed-mode tests above; a cache build that records autograd because
  `inference_mode(False)` re-enables grad -> the helper also enters `no_grad`; the helper inside a
  `torch.compile`d kernel (cmap, custom_gb run in the compiled region) adding a graph break per call -> check the
  cache first in plain Python and enter the helper only on a miss, and keep the break count; a tensor cached from
  `pos` (e.g. the cutoff's distances) -> only `batch`- and `term`-derived data is built in the helper; two modes
  sharing one entry across devices or dtypes -> keys are unchanged.
- **Stop if:** the fix needs a change to the `CollatedTerm` or `Batch` field structure, or a cached entry cannot
  be built without reading `pos`.

1. A helper beside `CollatedTerm` (in `batch.py`): `cached(cache, key, build)` returning `cache[key]`, or building
   it under `torch.inference_mode(False)` and `torch.no_grad()`, storing and returning it. Its docstring says
   why (decision 46).
2. Route each cache fill listed above through it, building only the position-independent part inside (for
   `pair_list` with a cutoff, the plan and each run's `excluded_at`; the cutoff selection stays per call and
   outside).
3. Delete the `inference` branch of `_group_energies` and the throwaway-cache sentence of `energy`'s docstring.
4. Tests as Done says, in `test_batch.py` / `test_potential.py`; the counting patch is a helper next to P9's.
5. docs/potentials.md l. 423 and the CGSchNet/compile mentions of inference mode (l. 187) as needed.

## Z. Close

### Z3. Docs and CLAUDE.md (sonnet) — code — **done**

- **Touches:** CLAUDE.md (§ Torch potentials l. 61–90, § Project shape `torch_potentials` bullet),
  `docs/potentials.md`, `README` if it names the ASE-only design.
- **Check:** `.venv/bin/ruff check . && .venv/bin/ruff format --check . && .venv/bin/pytest -q`.
- **Done:** CLAUDE.md describes the native package, the kernel contract, decision 2 and the import boundary, and
  no longer says "new engines get an ASE calculator"; the Goal's "Confirmed by" checks pass.

## Breaking changes

| What | Before | After | Migration |
|---|---|---|---|
| `build_potential` return type | always `Potential` (ASE) for OpenMM engines | `NativePotential` for non-periodic, fully covered systems | `backend="ase"` restores the old object; `.atoms` exists only there |
| `build_spec` constraints | always unconstrained (every bond a spring) | follows `config.constraints` (decision 28) | `constraints="none"` restores unconstrained scoring |
| `OpenMMEngine` interface | `build_system()` only | adds `scoring_system(topology, positions)` | subclasses outside this repo inherit a `NotImplementedError` |
| macOS lock | torch uninstallable on darwin | CPU torch on darwin | `uv sync` again |

## Not verified

- That a darwin-gated CPU torch keeps the Linux lock entries unchanged (F5 checks).
- OpenMM's handling of exceptions under `CutoffNonPeriodic` (reaction field, cutoff) (K8's parity decides).
- That `prepare_pdb` keeps residue indices, and what it writes for glycine's CB (A4 checks first).
- That openawsem's contact and burial `CustomGBForce` fit E10's semantics without new computation types (A5).
- That `mlcg`/`pyg_lib` resolve on macOS (F5 records it; otherwise C6 runs on the cluster).
- That C7's fix matches real mlcg on a real checkpoint with `excluded_order > 1` (cluster-only; locally the fakes
  and, optionally, decision 32's stubbed-radius recipe).
- That every hydrogen of the amber14/amber19/charmm36 fixture systems fits one of V5's placement classes, and that
  the non-rotor rule lands within 0.02 nm of `Modeller.addHydrogens` (V5 measures both first).
- P9–P11's speed-ups on CUDA: the tickets measure on the Mac CPU only; the cluster run is the user's.
- That `torch.compile` (inductor) works on the macOS dev machine and supports the kernels' double backward
  (P10 checks both first; AOTAutograd is known not to support double backward in general).
- That mixed precision stays well below float32's 0.2 kJ/mol, in particular through `CustomGBForce`'s chained
  computed values (P11 measures first).
- That every kernel's `from_force` returns at most one `TermSpec` per force (read in the code at `8f0f22f`, the
  bonded kernel included; P12 stops if not) and that the AWSEM villin system has at most
  32 forces, so `openmm_terms` can isolate each (P12 checks both first).
- P13–P15's speed-ups on CUDA (the tickets measure on the Mac CPU; the CUDA run is the user's), and that a
  sync-free `select` removes `custom_gb`'s `select` graph break under `torch.compile` (P13 counts the breaks).
- That no other op of the native backward sorts or calls `index_put` once the gathers use `index_select` (P14's
  profiler test decides).

## Open questions

- None blocking. Decision 5 (tolerances) is the one most worth a second look; decision 13 was revisited in
  decision 36.
- After P12: should `build_potential(groups=...)` take the native route instead of falling back to ASE
  (decision 40 keeps today's routing)?
- After P13–P15 and the user's CUDA run: should `precision="mixed"` (or `compile=True`) become a default
  (decision 42 keeps float64 and eager)?
