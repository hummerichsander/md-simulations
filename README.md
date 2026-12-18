# md-simulations

![Python Version](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

Run molecular dynamics from a YAML file. One config describes a system (force field, thermostat,
how long) and the same `md-sim run` command runs it, whether the engine underneath is OpenMM,
GROMACS or a machine-learned coarse-grained model, so switching engines does not mean rewriting
your setup. The package holds the engines, the typed config models, the differentiable torch
potentials and the `md-sim` command; per-system configs, job scripts and cluster knowledge live in
the repo that runs a campaign.

## Install

The base install (`numpy`, `pydantic`, `pyyaml`) is enough for configs, the workspace, the JSON
Schema and `md-sim check-job`. Add an extra for the rest:

```bash
pip install 'md-simulations[simulate]'           # run simulations: openmm, mdtraj, tqdm
pip install 'md-simulations[torch-potentials]'   # differentiable torch wrapper (torch, ase; no openmm)
pip install 'md-simulations[openmm-potentials]'  # AMBER/AWSEM configs, AMBER as native torch terms (adds the MD stack)
pip install 'md-simulations[mcp]'                # the agent server, `md-sim mcp`
```

## Quickstart

Run a config; every engine writes the same files (`trajectory.dcd`, `energies.csv`,
`forces.npy`, `initial_structure.pdb`, `final_structure.pdb`, `simulation_summary.txt`) to
`<data_root>/<output_subdir>/`:

```bash
md-sim config validate my-system.yaml
md-sim run my-system.yaml --data-root /path/to/data
```

Score a structure with the force field of a config, in torch (positions in nm, energies in
kJ/mol, forces in kJ/mol/nm):

```python
import mdtraj as md
import torch

from md_simulations.torch_potentials import build_potential

traj = md.load("data/pdbs/1UAO-cleaned.pdb")
pot = build_potential(traj.topology, "config.yaml", data_root="data")

x = torch.tensor(traj.xyz[0], requires_grad=True)  # (N, 3) nm
energy = pot(x)                                    # kJ/mol
energy.backward()
forces = -x.grad                                   # kJ/mol/nm
```

## Documentation

Start at [docs/index.md](docs/index.md): [the `md-sim` command](docs/cli.md),
[engines](docs/engines.md), [differentiable potentials](docs/potentials.md),
[analysis and workspaces](docs/analysis.md) and the [agent contract](docs/agents.md).

## Development

```bash
uv sync --extra simulate                 # the whole suite except tests/torch_potentials/
uv run pytest -q
uv run ruff check . && uv run ruff format --check .
```

`tests/torch_potentials/` needs `uv sync --extra torch-potentials` as well. See `CLAUDE.md` for
code conventions.

## Layout

```
src/md_simulations/   the package
tests/                the suite; needs no data root and no cluster
examples/             runnable end-to-end examples
docs/                 user guides, the agent contract, upgrade notes, plans
```
