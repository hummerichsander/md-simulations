"""``FastForces`` and ``CGSchNetPotential.forces``: condensed priors, fused kernels and a CUDA graph agree with autograd.

Needs mlcg, a CUDA device and a data root (``MD_DATA_ROOT``); only ``test_unsupported_reason`` runs
without them."""

import copy
from pathlib import Path

import numpy as np
import pytest
import torch

from md_simulations.cgschnet.fast_forces import FastForces, unsupported_reason
from md_simulations.units import KCALMOL_TO_KJMOL, NM_TO_ANG

FORCE_RTOL = 1e-3
# kcal/mol/A -> kJ/mol/nm, spelled out as in the regression test to check the conversion from outside.
FAST_TO_KJMOL_NM = KCALMOL_TO_KJMOL * NM_TO_ANG
FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
CONFIG = FIXTURES / "trpcage-cgschnet.yaml"
BEAD_PDB = FIXTURES / "2JOF_5B-CG.pdb"
COORDS = Path("trp-cage") / "CGSchNet_300K_2" / "_mlcg_raw" / "sim_coords_0000.npy"


def test_unsupported_reason() -> None:
    """Only CUDA in float32 is supported, and the reason names what is not."""
    assert unsupported_reason(torch.device("cuda"), torch.float32) is None
    assert "CUDA" in unsupported_reason(torch.device("cpu"), torch.float32)
    assert "float32" in unsupported_reason(torch.device("cuda"), torch.float64)


pytest.importorskip("mlcg", reason="requires the 'cgschnet-potentials' extra")

import mdtraj as md  # noqa: E402

from md_simulations.torch_potentials import build_potential  # noqa: E402


@pytest.fixture(scope="module")
def potential(data_root: Path):
    """The trp-cage potential on CUDA in float32, in the model's own bead order, forces by autograd."""
    return _build(data_root, md.load_topology(str(BEAD_PDB)), fast_forces=False)


@pytest.fixture(scope="module")
def reversed_order() -> list[int]:
    """The model bead index of each bead of the reordered topology: every residue's beads reversed."""
    top = md.load_topology(str(BEAD_PDB))
    return [atom.index for residue in top.residues for atom in reversed(list(residue.atoms))]


def _build(data_root: Path, topology: "md.Topology", **kwargs):
    """The trp-cage potential for ``topology``, skipping where CUDA or the data are missing."""
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    for path in (CONFIG, BEAD_PDB, data_root / COORDS):
        if not path.exists():
            pytest.skip(f"{path} not present (the data root is not part of the repo)")
    return build_potential(topology, CONFIG, data_root=data_root, **kwargs)


@pytest.fixture(scope="module")
def coords_ang(data_root: Path) -> torch.Tensor:
    """Eight trp-cage frames from mlcg's own simulation, ``(8, N, 3)`` float32 in Angstrom."""
    return torch.tensor(np.load(data_root / COORDS)[0, :8], dtype=torch.float32)


def current_forces(potential, x_ang: torch.Tensor) -> torch.Tensor:
    """The current path's forces in model units, ``(F, N, 3)`` in kcal/mol/A."""
    x_nm = x_ang.cuda() / NM_TO_ANG
    return potential.forces(x_nm) / FAST_TO_KJMOL_NM


def build(potential, x_ang: torch.Tensor) -> FastForces:
    """A ``FastForces`` bound to the potential's terms at ``x_ang``."""
    return FastForces(
        potential._models, potential._template, x_ang, device="cuda", dtype=torch.float32
    )


@pytest.mark.parametrize("n_frames", [1, 3, 8])
def test_forces_agree_with_the_current_path_and_the_graph_is_captured(
    potential, coords_ang: torch.Tensor, n_frames: int
) -> None:
    """Fast forces equal the autograd forces within 1e-3 of the largest force, after conversion."""
    x = coords_ang[:n_frames]
    fast = build(potential, x)
    reference = current_forces(potential, x)

    forces = fast(x)
    assert forces.shape == (n_frames, potential.n_atoms, 3)
    assert fast.graphed
    deviation = (forces * FAST_TO_KJMOL_NM - reference * FAST_TO_KJMOL_NM).abs().max()
    assert deviation <= FORCE_RTOL * reference.abs().max() * FAST_TO_KJMOL_NM
    fast.check(reference)


def test_frames_are_independent(potential, coords_ang: torch.Tensor) -> None:
    """Each frame of a batch gets its own prior indices and excluded pairs: frame k matches a single-frame evaluation."""
    # Evaluated away from the build positions, so a graph that ignored its input would fail.
    fast = build(potential, coords_ang[:3])
    x = coords_ang[5:8]
    forces = fast(x)
    for k in range(3):
        reference = current_forces(potential, x[k : k + 1])[0]
        assert (forces[k] - reference).abs().max() <= FORCE_RTOL * reference.abs().max()


def test_results_survive_the_next_call(potential, coords_ang: torch.Tensor) -> None:
    """A returned tensor is not overwritten by the next replay of the graph."""
    fast = build(potential, coords_ang[:2])
    first = fast(coords_ang[:2])
    kept = first.clone()
    fast(coords_ang[2:4])
    assert torch.equal(first, kept)


def test_buffers_follow_the_dtype(potential, coords_ang: torch.Tensor) -> None:
    """Under a float64 default dtype, every floating buffer and parameter of the fast model is float32."""
    assert torch.get_default_dtype() == torch.float64
    fast = build(potential, coords_ang[:1])
    module = getattr(fast._model, "model", fast._model)
    floating = [t for t in (*module.buffers(), *module.parameters()) if t.is_floating_point()]
    assert floating
    assert {t.dtype for t in floating} == {torch.float32}


def test_build_leaves_the_potential_unchanged(potential, coords_ang: torch.Tensor) -> None:
    """Condensing and fusing act on copies: the potential's terms, template and forces are as before."""
    terms = {name: module for name, module in potential._models.items()}
    state = {
        name: {k: v.clone() for k, v in module.state_dict().items()}
        for name, module in terms.items()
    }
    neighbor_list = copy.deepcopy(potential._template.neighbor_list)
    before = current_forces(potential, coords_ang[:2])

    build(potential, coords_ang[:2])

    assert potential._models.keys() == terms.keys()
    for name, module in potential._models.items():
        assert module is terms[name]
        assert module.state_dict().keys() == state[name].keys()
        assert all(torch.equal(v, state[name][k]) for k, v in module.state_dict().items())
    assert potential._template.neighbor_list.keys() == neighbor_list.keys()
    assert all(
        torch.equal(potential._template.neighbor_list[n]["index_mapping"], t["index_mapping"])
        for n, t in neighbor_list.items()
    )
    # Scatter-adds on CUDA are not deterministic, so equal up to summation order.
    after = current_forces(potential, coords_ang[:2])
    assert (after - before).abs().max() <= 1e-5 * before.abs().max()


def test_self_check_rejects_a_dropped_term(potential, coords_ang: torch.Tensor) -> None:
    """A build that lost a prior term fails the check against the full model's forces."""
    x = coords_ang[:2]
    models = dict(potential._models)
    del models[next(name for name in models if name != "SchNet")]
    fast = FastForces(models, potential._template, x, device="cuda", dtype=torch.float32)

    with pytest.raises(RuntimeError, match="deviate"):
        fast.check(current_forces(potential, x))


def test_call_rejects_another_shape(potential, coords_ang: torch.Tensor) -> None:
    """A frame count other than the build's is an error, not a silent rebuild."""
    fast = build(potential, coords_ang[:2])
    with pytest.raises(ValueError, match="like the build"):
        fast(coords_ang[:3])


@pytest.mark.parametrize("n_frames", [1, 3, 8])
@pytest.mark.parametrize("reordered", [False, True])
def test_forces_take_the_fast_path_unasked(
    data_root: Path,
    potential,
    reversed_order: list[int],
    coords_ang: torch.Tensor,
    n_frames: int,
    reordered: bool,
) -> None:
    """Without asking, ``forces`` replays a graph and agrees with autograd in the caller's bead order."""
    topology = md.load_topology(str(BEAD_PDB))
    order = reversed_order if reordered else list(range(potential.n_atoms))
    if reordered:
        topology = _reversed_topology(topology)
    fast = _build(data_root, topology)
    assert fast._fast_forces is None

    x_model = coords_ang[:n_frames].cuda() / NM_TO_ANG
    for x in (x_model, x_model.flip(0)):
        reference = potential.forces(x)[:, order]
        forces = fast.forces(x[:, order])
        assert forces.shape == reference.shape and forces.dtype == torch.float32
        assert (forces - reference).abs().max() <= FORCE_RTOL * reference.abs().max()
    assert fast._fast[n_frames].graphed
    assert not potential._fast


def _reversed_topology(topology: "md.Topology") -> "md.Topology":
    """A copy of ``topology`` whose residues list their beads in reverse."""
    out = md.Topology()
    chain = out.add_chain()
    for residue in topology.residues:
        new = out.add_residue(residue.name, chain, resSeq=residue.resSeq)
        for atom in reversed(list(residue.atoms)):
            out.add_atom(atom.name, atom.element, new)
    return out
