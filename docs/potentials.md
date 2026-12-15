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

The one real limitation: on the ASE path you get first derivatives and nothing more. The
engine is opaque to autograd, so `backward` reconstructs the gradient from the forces the
engine reports, which means no Hessians and no double-backward. CGSchNet, below, is the
exception.

Adding an engine is a small job — write an ASE `Calculator` under
`torch_potentials/calculators/` and pass it to `Potential`; nothing else changes. If you
want the calculator without torch in the picture at all, `build_calculator` gives you that.
Working examples live in `examples/torch_potentials/`.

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
grow with frame count. Against mlcg's own simulation output it agrees to ~2e-3 kJ/mol on
energies and ~1e-4 relative on forces at float32
(`tests/torch_potentials/test_cgschnet_regression.py`).


