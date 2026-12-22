"""``CGSchNetPotential`` and its checkpoint, on the fake mlcg modules: no mlcg, no data files.

The fakes are the contract: production code must reach an mlcg ``AtomicData`` through plain
attribute access and ``copy.deepcopy`` only, and must survive a prior that ``scatter``s without
``dim_size``. The one test against real mlcg output skips without mlcg and a data root."""

import copy
import logging
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import mdtraj as md
import numpy as np
import pytest
import torch
from torch import Tensor, nn

from md_simulations.cgschnet.potential import (
    CGSchNetCheckpoint,
    CGSchNetPotential,
    _check_backbone_embeddings,
    bead_permutation,
    prune_empty_terms,
    unwrap_energy_models,
)
from md_simulations.torch_potentials.protocol import PotentialLike
from md_simulations.units import NM_TO_ANG

from .fakes import (
    CALLER_ORDER,
    MODEL_ORDER,
    _bead_types,
    _checkpoint_config,
    _FakeSumOut,
    _six_bead_potential,
    _system,
    _topology,
    _write_checkpoint,
)


def test_potential_builds_from_a_checkpoint_directory(
    checkpoint_dir: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The checkpoint hands out independent templates and the potential built from it equals one bound by hand."""
    config = _checkpoint_config(model_energy_unit="kJ/mol", replica=1)
    ckpt = CGSchNetCheckpoint.load(config, checkpoint_dir)
    assert isinstance(ckpt.model, _FakeSumOut)
    assert len(ckpt.configurations) == 2
    assert ckpt.bead_topology.n_atoms == 6
    assert ckpt.energy_unit == "kJ/mol"
    assert list(ckpt.terms()) == ["SchNet", "bonds"]
    assert list(ckpt.terms(priors_only=True)) == ["bonds"]

    assert ckpt.template().atom_types[0].item() == 11
    assert ckpt.template(0).atom_types[0].item() == 1
    ckpt.template().neighbor_list.pop("bonds")
    assert "bonds" in ckpt.configurations[1].neighbor_list

    with caplog.at_level(logging.WARNING):
        initial = ckpt.initial(5)
    assert [d.atom_types[0].item() for d in initial] == [11, 1, 11, 1, 11]
    assert len({id(d.neighbor_list) for d in initial}) == 5
    initial[0].neighbor_list.pop("bonds")  # mlcg's prior specialization pops a key per copy
    assert "bonds" in initial[2].neighbor_list
    assert "exceeds available configurations" in caplog.text

    top = _topology(["ALA", "ALA"], MODEL_ORDER[:3])
    built = CGSchNetPotential.from_config(config, checkpoint_dir, top, device="cpu")
    models, template = _system(6)
    template.atom_types = _bead_types(1)
    by_hand = CGSchNetPotential(models, template, top, dtype=torch.float64, energy_to_kjmol=1.0)
    xyz = torch.rand(3, 6, 3, requires_grad=True)

    assert isinstance(built, PotentialLike)
    assert built.n_atoms == 6 and built.terms == ("SchNet", "bonds")
    assert torch.allclose(built(xyz), by_hand(xyz))
    gradient = torch.autograd.grad(built(xyz).sum(), xyz, create_graph=True)[0]
    hessian_vector = torch.autograd.grad((gradient * torch.randn_like(xyz)).sum(), xyz)[0]
    assert torch.isfinite(hessian_vector).all() and hessian_vector.abs().sum() > 0


@pytest.mark.parametrize("excluding", [False, True])
def test_batched_energies_and_forces_equal_per_frame(coords: Tensor, excluding: bool) -> None:
    """Chunked batches equal frame-by-frame evaluation and autograd, so no frame sees another's offsets or excluded pairs."""
    potential = _six_bead_potential(excluding=excluding, max_batch_frames=2)
    energies = potential(coords)
    assert energies.shape == (4,) and potential(coords[0]).shape == ()
    torch.testing.assert_close(energies, torch.stack([potential(frame) for frame in coords]))

    x = coords.clone().requires_grad_(True)
    torch.testing.assert_close(
        potential.forces(coords), -torch.autograd.grad(potential(x).sum(), x)[0]
    )
    torch.testing.assert_close(
        potential.forces(coords), torch.stack([potential.forces(frame) for frame in coords])
    )


def test_energies_and_forces_match_mlcg(trpcage: SimpleNamespace) -> None:
    """Energies and autograd forces reproduce mlcg's own ``LangevinSimulation`` output, which takes another code path."""
    potential = trpcage.build()
    assert potential.permutation is None  # the reference arrays are in the model's bead order
    x = torch.tensor(trpcage.coords_ang / NM_TO_ANG, dtype=torch.float32, requires_grad=True)
    energy = potential(x)
    forces = -torch.autograd.grad(energy.sum(), x)[0].numpy()

    # Measured at float32: 4.2e-3 kJ/mol on ~-435 kJ/mol and 0.32 kJ/mol/nm against forces up to ~3.9e3.
    np.testing.assert_allclose(energy.detach().numpy(), trpcage.energy, rtol=1e-4, atol=0.05)
    assert np.abs(forces - trpcage.forces).max() <= 1e-3 * np.abs(trpcage.forces).max()


def test_permutation_round_trips() -> None:
    """``perm[j]`` is the caller index feeding model slot ``j``: permuting the input equals letting the potential do it, in energy and gradient."""
    residues = ["ASP", "ALA", "GLY"]
    model_top = _topology(residues, MODEL_ORDER)
    caller_top = _topology(residues, CALLER_ORDER)
    assert bead_permutation(model_top, model_top) == list(range(model_top.n_atoms))

    perm = bead_permutation(model_top, caller_top)
    assert perm[:5] == [0, 1, 4, 2, 3]
    model_keys = [(a.residue.index, a.name) for a in model_top.atoms]
    caller_keys = [(a.residue.index, a.name) for a in caller_top.atoms]
    assert model_keys == [caller_keys[i] for i in perm]

    models, template = _system(model_top.n_atoms)
    shared = dict(dtype=torch.float64, energy_to_kjmol=1.0)
    identity = CGSchNetPotential(models, copy.deepcopy(template), model_top, None, **shared)
    permuted = CGSchNetPotential(models, copy.deepcopy(template), caller_top, perm, **shared)

    torch.manual_seed(1)
    x_caller = torch.randn(3, model_top.n_atoms, 3, requires_grad=True)
    x_model = x_caller.detach()[:, perm, :].clone().requires_grad_(True)
    e_caller, e_model = permuted(x_caller), identity(x_model)
    assert torch.allclose(e_caller, e_model)

    e_caller.sum().backward()
    e_model.sum().backward()
    assert torch.allclose(x_caller.grad[:, perm, :], x_model.grad)


def test_unpruned_empty_term_raises() -> None:
    """An empty term that escapes pruning raises, because mlcg's scatter would collapse the energy to length 0 and look plausible."""
    models, template = _system(6, empty_term=True)
    kept, neighbor_list, pruned = prune_empty_terms(models, template.neighbor_list)
    assert (
        pruned == ["ghost"] and set(kept) == {"SchNet", "bonds"} and set(neighbor_list) == {"bonds"}
    )

    top = _topology(["ALA", "ALA"], MODEL_ORDER[:3])
    unpruned = CGSchNetPotential(models, template, top, dtype=torch.float64)
    with pytest.raises(RuntimeError, match="empty interaction list"):
        unpruned(torch.randn(2, 6, 3))


def test_to_clears_the_cache(potential: CGSchNetPotential, coords: Tensor) -> None:
    """``to()`` re-casts the model and drops cached batches, which are pinned to the old dtype."""
    reference = potential(coords)
    assert potential._batch_cache

    potential.to(dtype=torch.float32)
    assert not potential._batch_cache
    energy = potential(coords.to(torch.float32))
    assert energy.dtype == torch.float32
    assert torch.allclose(energy.to(torch.float64), reference, atol=1e-5)


def test_module_does_not_import_mlcg() -> None:
    """Importing the module pulls in neither mlcg nor torch-geometric; a subprocess, since this session may have imported mlcg."""
    code = (
        "import sys, importlib;"
        "importlib.import_module('md_simulations.cgschnet.potential');"
        "importlib.import_module('md_simulations.cgschnet.fast_forces');"
        "assert 'mlcg' not in sys.modules, 'mlcg imported';"
        "assert 'torch_geometric' not in sys.modules, 'torch_geometric imported';"
        "print('ok')"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "ok" in result.stdout


def test_malformed_input_is_rejected(
    potential: CGSchNetPotential, coords: Tensor, checkpoint_dir: Path, tmp_path: Path
) -> None:
    """Every documented rejection of the potential, the bead permutation, pruning and the checkpoint raises."""
    models, template = _system(6)
    template.neighbor_list["bonds"]["index_mapping"] = torch.zeros((2, 0), dtype=torch.long)
    residues = ["ALA", "ALA"]
    duplicated = md.Topology()
    residue = duplicated.add_residue("ALA", duplicated.add_chain())
    for name in ("N", "CA", "CA"):
        duplicated.add_atom(name, md.element.carbon, residue)
    caps = _topology(residues, MODEL_ORDER)
    ckpt = CGSchNetCheckpoint.load(_checkpoint_config(), checkpoint_dir)
    priors_only = tmp_path / "priors_only"
    priors_only.mkdir()
    _write_checkpoint(priors_only, with_schnet=False)
    (checkpoint_dir / "cg.pdb").unlink()

    cases = [
        (
            lambda: potential(coords, unitcell_lengths=torch.ones(3)),
            NotImplementedError,
            "non-periodic",
        ),
        (lambda: potential(torch.zeros(6)), ValueError, "positions must be"),
        (lambda: potential(torch.zeros(4, 6, 2)), ValueError, "must end in"),
        (
            lambda: bead_permutation(_topology(["ALA"], MODEL_ORDER), caps),
            ValueError,
            "bead count mismatch",
        ),
        (
            lambda: bead_permutation(caps, _topology(residues, ("N", "CA", "CB", "C", "OXT"))),
            ValueError,
            "'O'",
        ),
        (
            lambda: bead_permutation(
                _topology(["ALA", "TRP"], MODEL_ORDER), _topology(["ALA", "PHE"], MODEL_ORDER)
            ),
            ValueError,
            "different systems",
        ),
        (
            lambda: bead_permutation(_topology(["ALA"], ("N", "CA", "CB")), duplicated),
            ValueError,
            "duplicate bead",
        ),
        (
            lambda: prune_empty_terms(models, template.neighbor_list),
            ValueError,
            "no prior term survived",
        ),
        (lambda: unwrap_energy_models(nn.Linear(1, 1)), ValueError, "models"),
        (
            lambda: _check_backbone_embeddings(caps, torch.arange(caps.n_atoms)),
            ValueError,
            "several embedding indices",
        ),
        (
            lambda: CGSchNetCheckpoint.load(_checkpoint_config(), checkpoint_dir),
            FileNotFoundError,
            "cg.pdb",
        ),
        (lambda: ckpt.template(2), ValueError, "out of range"),
        (lambda: ckpt.initial(0), ValueError, "n_replicas"),
        (
            lambda: CGSchNetCheckpoint.load(_checkpoint_config(), priors_only).terms(
                priors_only=True
            ),
            ValueError,
            "SchNet",
        ),
    ]
    for call, error, match in cases:
        with pytest.raises(error, match=match):
            call()
