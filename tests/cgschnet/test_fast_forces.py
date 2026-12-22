"""``FastForces`` and the fast-force switch of ``CGSchNetPotential.forces``.

Most tests replace ``FastForces`` with a recording fake that runs on the CPU. The two that run the
real graph need mlcg, a CUDA device and a data root (``MD_DATA_ROOT``) and skip without them."""

import logging
from types import SimpleNamespace

import pytest
import torch
from torch import Tensor

import md_simulations.cgschnet.potential as potential_module
from md_simulations.cgschnet.fast_forces import FastForces, unsupported_reason
from md_simulations.cgschnet.potential import CGSchNetPotential, bead_permutation
from md_simulations.units import KCALMOL_TO_KJMOL, NM_TO_ANG

from .fakes import CALLER_ORDER, MODEL_ORDER, _system, _topology

FORCE_RTOL = 1e-3
FAST_TO_KJMOL_NM = KCALMOL_TO_KJMOL * NM_TO_ANG


@pytest.fixture
def fast(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Make the CPU potentials eligible for the fast path, with a recording fake in place of ``FastForces``.

    :return: ``counts`` (frame counts built), ``error`` (raised by a build) and ``scale`` (forces are
        multiplied by it, so ``2.0`` fails the check)."""
    log = SimpleNamespace(counts=[], error=None, scale=1.0)

    class FakeFastForces:
        """Model-order forces by autograd through the fake terms."""

        def __init__(self, models, template, positions, *, device, dtype) -> None:
            if log.error is not None:
                raise log.error
            log.counts.append(positions.shape[0])
            topology = SimpleNamespace(n_atoms=positions.shape[1])
            self._terms = CGSchNetPotential(
                models, template, topology, dtype=dtype, energy_to_kjmol=1.0
            )
            self._positions = positions

        def __call__(self, positions: Tensor) -> Tensor:
            x = positions.detach().clone().requires_grad_(True)
            with torch.enable_grad():
                return -log.scale * torch.autograd.grad(self._terms._energy(x).sum(), x)[0]

        def check(self, reference: Tensor) -> None:
            if not torch.allclose(self(self._positions), reference):
                raise RuntimeError("the fast forces deviate")

    monkeypatch.setattr(potential_module, "unsupported_reason", lambda device, dtype: None)
    monkeypatch.setattr(potential_module, "FastForces", FakeFastForces)
    return log


@pytest.fixture
def trpcage_cuda(trpcage: SimpleNamespace) -> SimpleNamespace:
    """The trp-cage potential in float32 with forces by autograd, or a skip without CUDA.

    :return: ``potential`` plus ``x`` (three reference frames, Angstrom, on the CPU)."""
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    potential = trpcage.build(fast_forces=False)
    # FastForces works in the model's bead order; the reference frames are in it too.
    assert potential.permutation is None
    return SimpleNamespace(
        potential=potential, x=torch.tensor(trpcage.coords_ang[:3], dtype=torch.float32)
    )


def _autograd_forces(potential: CGSchNetPotential, x: Tensor) -> Tensor:
    """``-dU/dx`` through ``__call__``, the reference for every fast-force test."""
    x = x.detach().requires_grad_(True)
    return -torch.autograd.grad(potential(x).sum(), x)[0]


def _reordered_potential(**kwargs) -> CGSchNetPotential:
    """A 15-bead potential on a reordered topology, with model energy in kcal/mol."""
    residues = ["ASP", "ALA", "GLY"]
    model_top, caller_top = _topology(residues, MODEL_ORDER), _topology(residues, CALLER_ORDER)
    models, template = _system(model_top.n_atoms)
    permutation = bead_permutation(model_top, caller_top)
    return CGSchNetPotential(
        models,
        template,
        caller_top,
        permutation,
        **{"dtype": torch.float64, "energy_to_kjmol": 4.184, **kwargs},
    )


def test_unsupported_reason_names_what_is_missing() -> None:
    """Only CUDA in float32 is supported, and the reason names what is not."""
    assert unsupported_reason(torch.device("cuda"), torch.float32) is None
    assert "CUDA" in unsupported_reason(torch.device("cpu"), torch.float32)
    assert "float32" in unsupported_reason(torch.device("cuda"), torch.float64)


def test_fast_forces_equal_the_autograd_forces(trpcage_cuda: SimpleNamespace) -> None:
    """The captured graph agrees with the autograd forces within 1e-3 of the largest force, and ``check`` accepts it."""
    potential, x = trpcage_cuda.potential, trpcage_cuda.x
    fast = FastForces(potential._models, potential._template, x, device="cuda", dtype=torch.float32)
    reference = potential.forces(x.cuda() / NM_TO_ANG) / FAST_TO_KJMOL_NM

    forces = fast(x)
    assert forces.shape == (3, potential.n_atoms, 3) and fast.graphed
    assert (forces - reference).abs().max() <= FORCE_RTOL * reference.abs().max()
    fast.check(reference)


def test_forces_undo_the_permutation(fast: SimpleNamespace) -> None:
    """On a reordered topology the fast forces equal autograd's, in the caller's bead order and units; a wrong direction gives plausible forces."""
    potential = _reordered_potential()
    x = torch.randn(3, potential.n_atoms, 3)

    torch.testing.assert_close(potential.forces(x), _autograd_forces(potential, x))
    assert fast.counts == [3]


def test_chunking_by_frame_count_does_not_change_the_forces(fast: SimpleNamespace) -> None:
    """Seven frames at ``max_batch_frames=3`` use graphs of 3 and 1 frames, each built once; ``fast_forces=False`` builds none."""
    potential = _reordered_potential(max_batch_frames=3)
    x = torch.randn(7, potential.n_atoms, 3)

    torch.testing.assert_close(potential.forces(x), _autograd_forces(potential, x))
    torch.testing.assert_close(potential.forces(x), _autograd_forces(potential, x))
    assert sorted(fast.counts) == [1, 3]
    single = potential.forces(x[0].float())
    assert single.shape == x[0].shape and single.dtype == torch.float32

    off = _reordered_potential(fast_forces=False)
    torch.testing.assert_close(off.forces(x), _autograd_forces(off, x))
    assert sorted(fast.counts) == [1, 3]


@pytest.mark.parametrize("failure", ["build", "check"])
def test_automatic_fast_forces_fall_back_with_one_warning(
    fast: SimpleNamespace, caplog: pytest.LogCaptureFixture, failure: str
) -> None:
    """A failed build or check warns once and uses autograd until ``to()``, which tries the fast path again."""
    potential = _reordered_potential()
    x = torch.randn(2, potential.n_atoms, 3)
    expected = _autograd_forces(potential, x)
    if failure == "build":
        fast.error = RuntimeError("no graph")
    else:
        fast.scale = 2.0

    with caplog.at_level(logging.WARNING, logger=potential_module.logger.name):
        for _ in range(2):
            torch.testing.assert_close(potential.forces(x), expected)
    assert len([r for r in caplog.records if "fast forces" in r.message]) == 1

    built = len(fast.counts)
    fast.error, fast.scale = None, 1.0
    potential.to(dtype=torch.float64)
    torch.testing.assert_close(potential.forces(x), expected)
    assert fast.counts[built:] == [2]


def test_required_fast_forces_raise_rather_than_fall_back(
    fast: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``fast_forces=True`` raises on the CPU, on a failed build and in ``to()`` before moving, and has no frame-count limit."""
    potential = _reordered_potential(fast_forces=True)
    for n in range(1, 6):
        potential.forces(torch.randn(n, potential.n_atoms, 3))
    assert fast.counts == [1, 2, 3, 4, 5]

    fast.error = RuntimeError("no graph")
    with pytest.raises(RuntimeError, match="no graph"):
        potential.forces(torch.randn(6, potential.n_atoms, 3))

    monkeypatch.setattr(
        potential_module,
        "unsupported_reason",
        lambda device, dtype: None if dtype == torch.float32 else f"the dtype is {dtype}",
    )
    potential = _reordered_potential(fast_forces=True, dtype=torch.float32)
    with pytest.raises(ValueError, match="float64"):
        potential.to(dtype=torch.float64)
    assert potential._models["SchNet"].scale.dtype == torch.float32

    monkeypatch.undo()
    with pytest.raises(ValueError, match="not CUDA"):
        _reordered_potential(fast_forces=True)


def test_to_drops_the_fast_path(fast: SimpleNamespace) -> None:
    """``to()`` discards the built graphs, which pin the old device and dtype."""
    potential = _reordered_potential()
    x = torch.randn(2, potential.n_atoms, 3)
    potential.forces(x)
    assert potential._fast

    potential.to(dtype=torch.float64)
    assert not potential._fast
    potential.forces(x)
    assert fast.counts == [2, 2]


def test_fast_forces_reject_a_check_failure_and_another_shape(
    trpcage_cuda: SimpleNamespace,
) -> None:
    """A build whose forces deviate fails ``check``, and a frame count other than the build's is an error, not a rebuild."""
    potential, x = trpcage_cuda.potential, trpcage_cuda.x
    fast = FastForces(potential._models, potential._template, x, device="cuda", dtype=torch.float32)
    reference = potential.forces(x.cuda() / NM_TO_ANG) / FAST_TO_KJMOL_NM

    with pytest.raises(RuntimeError, match="deviate"):
        fast.check(2 * reference)
    with pytest.raises(ValueError, match="like the build"):
        fast(x[:2])
