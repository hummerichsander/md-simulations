"""``registry``: every module of ``native/kernels/`` is a kernel, found by scanning the package."""

from types import SimpleNamespace

import pytest

from md_simulations.torch_potentials.native import UnsupportedForceError, register_kernel, registry
from md_simulations.torch_potentials.native.registry import kernel, kernel_for


@pytest.fixture
def isolated_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run a test against copies of the kernel tables, so a kernel it registers does not outlive it."""
    kernel_for("HarmonicBondForce")
    monkeypatch.setattr(registry, "_BY_NAME", dict(registry._BY_NAME))
    monkeypatch.setattr(registry, "_BY_FORCE", dict(registry._BY_FORCE))


def test_kernel_for_finds_the_scanned_kernel_that_claims_a_force_class() -> None:
    """A force class resolves to the kernel module named for it, which has the three kernel functions."""
    bonded = kernel_for("HarmonicBondForce")
    assert bonded is kernel("bonded")
    assert kernel_for("NonbondedForce") is kernel("nonbonded")
    assert bonded.FORCE_CLASSES and callable(bonded.from_force) and callable(bonded.energy)


def test_register_kernel_adds_one_found_by_class_and_by_name(isolated_registry) -> None:
    """A kernel registered from outside the package resolves like a scanned one."""
    fake = SimpleNamespace(FORCE_CLASSES=("FakeForce",), from_force=lambda f, s: [], energy=None)
    register_kernel("fake", fake)
    assert kernel_for("FakeForce") is fake and kernel("fake") is fake


def test_two_scanned_kernels_claiming_one_class_raise(monkeypatch: pytest.MonkeyPatch) -> None:
    """Discovery refuses two modules in ``native/kernels/`` that claim the same force class."""
    fakes = {
        name: SimpleNamespace(FORCE_CLASSES=("HarmonicBondForce",)) for name in ("bonds", "other")
    }
    monkeypatch.setattr(registry, "_discovered", False)
    monkeypatch.setattr(registry, "_BY_NAME", {})
    monkeypatch.setattr(registry, "_BY_FORCE", {})
    monkeypatch.setattr(
        registry.pkgutil, "iter_modules", lambda path: [SimpleNamespace(name=n) for n in fakes]
    )
    monkeypatch.setattr(
        registry.importlib, "import_module", lambda name: fakes[name.split(".")[-1]]
    )
    with pytest.raises(RuntimeError, match="'bonds' and 'other' both claim 'HarmonicBondForce'"):
        kernel_for("HarmonicBondForce")


def test_an_unknown_class_or_kernel_name_raises() -> None:
    """A force class with no kernel raises ``UnsupportedForceError`` naming it; an unknown kernel name a ``KeyError``."""
    with pytest.raises(UnsupportedForceError, match="MysteryForce"):
        kernel_for("MysteryForce")
    with pytest.raises(KeyError, match="no native kernel named 'nope'"):
        kernel("nope")
