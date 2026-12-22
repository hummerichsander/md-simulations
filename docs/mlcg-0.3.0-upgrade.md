# Upgrading mlcg from the pinned commit to 0.3.0

> **Status (2026-12-10).** Written as an evaluation before any change; the text below is that
> evaluation, kept as the record. In this repo the upgrade has since landed: `pyproject.toml` pins
> mlcg to commit `31fc4e0`, an untagged commit on upstream `main` (there is no `v0.3.0` tag yet; swap
> in its commit once it exists), `uv.lock` resolves torch 2.13.0+cu130 for Python >=3.12 (it keeps
> 2.11.0+cu130 for 3.10/3.11, since mlcg is 3.12-only) with `pyg_lib`, and the CGSchNet regression
> tests pass on it. The superseded `force_mode` acceleration is removed (see "What happens to the
> `force_mode` work"). The matching pin in `simulations` and `split-flows-public` is the user's.

The three consumers pin mlcg to commit `b0162fe8604e2a14972e2906957ab8444a310a43` (the `v0.2.0` tag,
15 July 2026; the installed `dist-info` reports `0.1.4`, which disagrees with the tag — unresolved
and harmless). Upstream released **0.3.0 on 7 December 2026**. The interesting part of 0.3.0 is an
"optimized flash path" that directly supersedes the `force_mode` work in
`src/md_simulations/torch_potentials/cgschnet.py`.

## Verdict

Worth doing, but it is an **environment migration, not a pin bump**. The mlcg API surface is stable
and the checkpoints are safe; the whole cost sits in the forced torch bump and the three-repo
lockstep.

## Why it is worth it

`CGSchNetPotential.force_mode="cuda-graph"` refuses to run when the SchNet term is present, because
`radius_graph` has a data-dependent output size. That was judged fundamentally uncapturable. 0.3.0
solves it: `mlcg/nn/flash_models/radius.py` is a sync-free fixed-capacity CSR neighbour search
(`RadiusCSR`, Triton), so the **whole** model captures, SchNet included.

Upstream also found the same host-sync bug this repo works around, and guards against it directly:
their capture harness wraps warm-up in `_fail_on_host_sync()`
(`torch.cuda.set_sync_debug_mode("error")`), which is exactly a check for the
`int(index.max()) + 1` sync that `_patch_scatter_dim_size` exists to avoid.

Measured here (RTX 4060, ala2 6 beads, median of 50 calls) against what 0.3.0 offers structurally:

| | this repo's implementation | 0.3.0 |
| --- | --- | --- |
| priors graphed | 2.71 -> 0.34 ms (8.0x) | yes, plus fused Triton kernels |
| SchNet graphed | **refused** | yes |
| full model, batch 1 | 5.31 -> 2.55 ms (2.1x, compile only) | whole model captured |

The full model is 5.8 ms eager at six beads and almost entirely kernel-launch bound, so a whole-model
capture is where a large factor would come from. That is the case for upgrading. **It is a structural
argument, not a measurement**: 0.3.0 was never installed (see "Not verified").

### The flash path is not inference-only

Worth being explicit, because the opposite was concluded first and it changes the scope of the
refactor. `optimize_for_inference` calls `model.eval().requires_grad_(False)` and `GraphedModel`
replays under `torch.no_grad()`, which reads as inference-only. But `requires_grad_(False)` applies
to *parameters*, exactly as `CGSchNetPotential` already does, and forces are still produced inside
the captured region. More importantly `StandardSchNetFlash` documents its fused kernels as
"trainable, double backward"; only the cubic Hermite *filter tables* are inference-only, and
`train()` or `load_state_dict` drops them.

So `optimize={"flash": True, "cuda_graph": False}` should give differentiable, double-differentiable
fused kernels. The flash path is therefore relevant to the reweighting and distillation uses of
`CGSchNetPotential`, not only to the `cgschnet` MD engine. This needs confirming on the installed
version before the refactor leans on it.

### The new API

`mlcg.nn.flash_models.optimize_for_inference(model, data, optimize="auto", num_knots=None,
tolerance=..., margin=...)` returns `(callable, report)` — a new object, not an in-place change
(`prepare_for_inference` deep-copies). `"auto"` applies flash kernels, captures a CUDA graph, and
keeps `torch.compile` only if measured faster on `data`. A dict (`flash`, `compile`, `cuda_graph`;
missing key means on) controls the parts. For the MD side, mlcg and `mlcg-to-openmm` expose it as
`optimize="auto"` in the simulation YAML.

Constraints that matter: the CUDA graph fixes everything except positions, cell and `pbc`, so atom
types, `batch` and `ptr` must not change for the lifetime of the graph (the same constraint the
`cuda-graph` mode here already documents). Periodic data runs the standard path. Graphs whose
neighbour search overflows its capacity yield NaN energies.

## Compatibility: verified clean

Every pickled class reference was extracted from all 18 checkpoints under the lab repo's
`data/models/cgschnet/` and checked against the 0.3.0 tree, together with every mlcg symbol imported
anywhere in `src/`. **31 of 31 resolve at the same import path.**

The 12 pickled classes — `SumOut`, `GradientsOut`, `StandardSchNet`, `CFConv`, `InteractionBlock`,
`MLP`, `CosineCutoff`, `ExpNormalBasis`, `HarmonicBonds`, `HarmonicAngles`, `GeneralBonds`,
`GeneralAngles`, `Dihedral`, `Repulsion` — are all present and unmoved. `mlcg.nn.prior.Dihedral`
still re-exports from the package root, which `transferable_model_and_prior.pt` needs because it
pickles from there rather than from the submodule.

Two cosmetic moves, neither breaking: `mlcg/pl.py` became `mlcg/pl/__init__.py` (so
`from mlcg.pl import PLModel` still works), and the package moved to a `src/` layout, which does not
change import paths at all.

The ala2 and alaX models also satisfy the flash path's `supports()` check, which requires
`type(block) is InteractionBlock` with a flash-attached `CFConv`; and they are non-periodic, the
supported case.

**Consequence for the pin comment.** `[tool.uv.sources]` in this repo's `pyproject.toml` warns that
"the CGSchNet checkpoints are pickled against this mlcg/torch-geometric pair". On inspection that is
less load-bearing than it reads — the pickled class surface is stable across five months. The real
risk has moved to torch. The comment should be rewritten, not just re-pinned.

## What it costs

1. **torch 2.11.0 -> 2.13.0, unavoidable.** 0.3.0 pins `torch==2.13.0` in *every* extra (`cpu`,
   `cu126`, `cu130`, `cu132`, `rocm72`). There is no way to take 0.3.0 and keep 2.11.
2. **torch-cluster -> pyg_lib** (deprecated in 0.2.1). `no-build-isolation-package =
   ["torch-cluster"]` becomes `["pyg_lib"]`, and the flat pyg index moves from
   `torch-2.11.0+cu130.html` to `torch-2.13.0+cu130.html`. Contained: nothing in `src/` imports
   torch-cluster, only mlcg did.
3. **Three repos in lockstep, byte-identical.** `md-simulations`, `simulations` and
   `split-flows-public` all carry the same `[tool.uv.sources]` entry; two different URLs for one
   package is a hard uv error, not "parent wins". `descriptor-fields` does not take the cgschnet
   extra and is unaffected.
4. **A Cython build step.** 0.3.0's `setup.py` cythonizes `mlcg.datasets.cython.*` and needs
   `Python.h`; upstream sets `python-preference = "only-managed"` for that reason. This workspace
   already uses uv-managed interpreters, so it should be satisfied.
5. **No openmm-torch anywhere**, so the OpenMM engines are fully decoupled from the torch version.
   This removes the largest anticipated risk.

## Numerical changes that move results

Two 0.2.2 fixes change outputs rather than speed:

- **Triclinic cells.** `wrap_positions` and the priors' `compute_cell_shifts` used the wrong lattice
  convention; prior distances were off by up to ~9 A. Orthorhombic boxes unaffected.
- **TF32.** Neighbour-list cell products could round to TF32 (~0.01 A); those products no longer use
  matmul.

The CG systems here are non-periodic, so both should be no-ops for ala2 and friends. They are not
no-ops in general, and **nothing re-run after the bump is bit-comparable to what Beamtime already
holds**.

## Deprecation debt

`compute_statistics` and `fit_baseline_models` are both `@deprecated` as of 0.2.2 — "will be removed
in a future release", redirecting to a separate `mlcg-tk` package. Both are used by
`src/md_simulations/prep/cgschnet_priors.py`. They still work in 0.3.0, so this does not block the
upgrade, but the prior-fitting path is on a clock and belongs in the refactor plan's scope.

## What happens to the `force_mode` work

**Done.** `force_mode` (including the `cuda-graph` and `compile` modes), `_patch_scatter_dim_size`
and its module state are removed from `torch_potentials/cgschnet.py`, along with the seven
`force_mode` tests; `CGSchNetPotential.__call__` always runs mlcg eagerly. `prune_empty_terms` stays, because
mlcg's `QuarticBonds` still scatters without `dim_size` (see "Still to report upstream"). The flash path
has since returned for first derivatives only: `CGSchNetPotential.forces` takes it on CUDA in float32 (the
`fast_forces` switch) and the `cgschnet` engine takes it with `cuda_graph: true`; see
`docs/plans/cgschnet-fast-forces.md` and `docs/potentials.md`.

What was predicted before the removal, kept for the record: it degrades gracefully by construction,
and then should mostly be deleted.

- `_patch_scatter_dim_size` goes inert: 0.3.0 passes `dim_size=get_num_graphs(data)` as a keyword and
  the wrapper only fills a `dim_size` left `None`. Its `hasattr(module, "scatter")` guard correctly
  skips the new scatter-less `prior/repulsion.py`, which now uses `sum_per_graph`.
- `force_mode="cuda-graph"` and `"compile"` become redundant for the MD path, superseded by
  `optimize="auto"`.
- Recommendation: **remove** the patch and both accelerated modes after the upgrade, keeping the
  plumbing only if benchmarking shows it beats `optimize_for_inference` on batched reweighting, which
  is unlikely. The seven `force_mode` tests added to the since-retired
  `tests/torch_potentials/test_cgschnet_potential.py` go with them. Note those tests have never run under pytest (see below).

## Verified, and how to re-verify

Everything above about 0.3.0 comes from reading a shallow clone of `main`, not from fetched web
pages. The clone was made into the session scratchpad and **will not survive cleanup**; re-obtain it
with:

```
git clone --depth 1 --branch main https://github.com/ClementiGroup/mlcg.git <dir>
```

`github.com` is reachable from the sandbox; `api.github.com` is not, and `gh` is not installed.

The symbol check was a short `ast`-based script over the clone plus `pickletools` over the
checkpoints. It is worth re-running against the 0.3.0 tag rather than `main`, since `main` was read
and the tag was not.

## Not verified

Status after the upgrade (U1) and the removal (M1) is marked per item.

- **Wheel availability.** *Resolved:* `uv lock` produced torch 2.13.0+cu130 and `pyg-lib` for
  Python >=3.12 (3.10/3.11 keep torch 2.11.0+cu130, since mlcg is 3.12-only).
- **Any measurement on 0.3.0.** 0.3.0 is installed and the CGSchNet regression tests pass on it, but
  no speedup was measured: the `optimize="auto"` benchmark (staging step 4) has not been run.
- **Triton against the CUDA 13.1 driver cap.** The flash kernels are Triton, which compiles to cubin
  for the detected architecture rather than relying on driver PTX JIT, so the
  `CUDA_ERROR_UNSUPPORTED_PTX_VERSION` trap documented in `claude-instructions/cluster.md` should not
  apply. A 200-step `cgschnet` engine run on the local RTX 4060 (torch 2.13.0+cu130) ended with
  finite energies, but it ran the eager path; the flash kernels have not been launched, and nothing
  ran on a cluster node.
- **`main` vs the `v0.3.0` tag.** The pin is an untagged `main` commit (`31fc4e0`); the source claims
  here were read from `main` as of 2026-12-10.
- **The 18 checkpoints.** The symbol check (31 of 31) predicted all 18 load. Under the pinned stack 17
  load, unwrap and give a finite energy on one frame; `transferable_model_and_prior.pt` does not
  unpickle under torch-geometric 2.8.0 (`No module named 'torch_geometric.nn.conv.utils.inspector'`)
  — the lock pinned 2.8.0 before and after the upgrade — while its `.reexport.pt`, which every
  config uses, loads. The two-stack energy comparison of staging step 3 was not run; the trp-cage
  regression tests, which compare against output mlcg v0.2.0 produced, stand in for it.
- **The seven `force_mode` tests.** Never ran under pytest; they were deleted with `force_mode`, so
  this stays unverified.

## Suggested staging

Steps 1 and 2 are done (see the status note at the top), and step 3 is covered as described under
"Not verified". Steps 4 and 5 stay open and no longer gate anything: the engine field landed as `cuda_graph` (`docs/plans/cgschnet-fast-forces.md`), measured by `benchmark_cgschnet_engine.py` instead.

1. On a branch, bump the pin to the `0.3.0` tag in all three pyprojects at once, swap
   `torch-cluster` -> `pyg_lib`, and move the pyg index URL to the 2.13 line. Rewrite the pin comment
   (see "Compatibility").
2. Run `uv lock` and `uv sync --extra cgschnet --extra cu130` outside Claude Code. This either
   resolves or it does not, and it is the real gate.
3. **Checkpoint equivalence smoke test**: load all 18 checkpoints on both stacks and compare energies
   and forces on fixed frames. Expect float32-level differences; note eager is already
   non-deterministic at ~2.4e-4 kJ/mol/nm run to run (`scatter` atomics), which sets the floor for
   any tolerance. This step is what actually de-risks the upgrade, and the §"Compatibility" check
   predicts it passes.
4. Benchmark `optimize="auto"` against the table above, same harness
   (`simulations/scripts/distill_eam.py` has the timing code).
5. Confirm the flash kernels really are double-differentiable, then decide the fate of `force_mode`
   and delete what is superseded.

## Open questions for the refactor plan

- **Answered:** does `optimize="auto"` belong in the `cgschnet` engine config, or is it always-on?
  Neither: the field is `cuda_graph: bool | None` on `CGSchNetConfig` (`docs/plans/cgschnet-fast-forces.md`,
  Decision 7, which replaces the `Literal` `optimize` field of the cleanup plan's Decision 11, accepted
  2026-12-10). It turns into mlcg's `optimize={"flash": True, "compile": False, "cuda_graph": True}`, was off by
  default so that existing configs and recorded runs kept their numbers until the user turned it on, automatic
  where it can run, on 2026-12-21 (`false` keeps the plain model), and is recorded in Beamtime with
  the rest of the config. `"auto"` was rejected because it picks `torch.compile` by a timing at startup, so the
  config would not say what ran; always-on, because it silently changes MD throughput and float32 rounding of
  runs already recorded. The twice-differentiability gate does not apply, as MD needs first derivatives only.
- **Answered:** does `CGSchNetPotential` adopt the flash path, and does `force_mode` become a thinner
  wrapper over `optimize_for_inference`? `force_mode` is gone rather than wrapped. The flash path is
  adopted by `CGSchNetPotential.forces` (`fast_forces`, automatic on CUDA in float32) and by the engine's
  `cuda_graph` option, as the answer above says; `__call__` stays eager and twice differentiable.
- Is the `mlcg-tk` migration for `compute_statistics` / `fit_baseline_models` in scope for the same
  change, or a separate one? It touches `cgschnet_priors.py`, which is a larger surface than the
  upgrade itself.
- `simulations` holds configs pinned to specific checkpoints. Does the equivalence test gate a
  re-run of anything already recorded, or is the old data simply labelled as pre-bump?

## Still to report upstream

One genuine bug survives in 0.3.0, and the question of what to file is **deliberately left open** —
to be discussed rather than filed from this evaluation.

`mlcg/nn/prior/polynomial.py`, in `QuarticBonds.forward` (a prior added in 0.2.2):

```python
y = scatter(y, mapping_batch, dim=0, reduce="sum")
```

The base `Polynomial.forward` was fixed to pass `dim_size`; this override was missed. It reintroduces
one device-to-host sync per step and will break `optimize="auto"` capture for any model using
`QuarticBonds` — surfacing through upstream's own `_fail_on_host_sync` as a confusing error. Nothing
here uses `QuarticBonds`, so it costs this project nothing.

This is the only part of the earlier, larger issue draft that is still true; the rest was fixed
upstream between the Nov 25 `sum_per_graph` commit and the Dec 7 release, and that draft should be
discarded rather than filed.
