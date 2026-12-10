# Upgrading mlcg from the pinned commit to 0.3.0

> **Evaluation only (2026-12-10). Nothing has been changed in any repo.** This is a handover for a
> larger refactor plan: what the upgrade buys, what it costs, what was verified against real source
> and what was not. The decision, the pin bump and the lock are open.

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

It degrades gracefully by construction, and then should mostly be deleted.

- `_patch_scatter_dim_size` goes inert: 0.3.0 passes `dim_size=get_num_graphs(data)` as a keyword and
  the wrapper only fills a `dim_size` left `None`. Its `hasattr(module, "scatter")` guard correctly
  skips the new scatter-less `prior/repulsion.py`, which now uses `sum_per_graph`.
- `force_mode="cuda-graph"` and `"compile"` become redundant for the MD path, superseded by
  `optimize="auto"`.
- Recommendation: **remove** the patch and both accelerated modes after the upgrade, keeping the
  plumbing only if benchmarking shows it beats `optimize_for_inference` on batched reweighting, which
  is unlikely. The seven tests added in `tests/torch_potentials/test_cgschnet_potential.py` go with
  them. Note those tests have never run under pytest (see below).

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

- **Wheel availability.** `download.pytorch.org` and `data.pyg.org` are both outside the managed
  network allowlist, so the existence of `torch-2.13.0+cu130` cp312 wheels and a matching `pyg_lib`
  could not be confirmed. A `uv lock` outside Claude Code settles it in one command. This is the
  first thing to check; if it fails, nothing else matters.
- **Any measurement on 0.3.0.** `uv sync` runs outside Claude Code, so the version was never
  installed and no speedup was measured.
- **Triton against the CUDA 13.1 driver cap.** The flash kernels are Triton, which compiles to cubin
  for the detected architecture rather than relying on driver PTX JIT, so the
  `CUDA_ERROR_UNSUPPORTED_PTX_VERSION` trap documented in `claude-instructions/cluster.md` should not
  apply. That is reasoning, not a test, and it is the most likely thing to fail on first run.
- **`main` vs the `v0.3.0` tag.** All source claims here are against `main` as of 2026-12-10.
- **The seven `force_mode` tests.** Neither venv can run them (the simulations venv has torch but no
  pytest; the md-simulations venv has pytest but not the `torch-potentials` extra). All seven
  assertions were checked with a standalone driver against the real ala2 model and passed, but a real
  `pytest tests/torch_potentials/` has never run. Needs `uv sync --extra torch-potentials` outside
  Claude Code.

## Suggested staging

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

- Does `optimize="auto"` belong in the `cgschnet` engine config (a new field on the config model), or
  is it always-on? It changes MD throughput, so it is a physical-run-affecting knob and may want
  recording in Beamtime.
- Does `CGSchNetPotential` adopt the flash path, and if so does `force_mode` become a thinner wrapper
  over `optimize_for_inference` rather than its own implementation?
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
