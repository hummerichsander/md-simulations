"""Kernel discovery: every module in ``native/kernels/`` is a kernel, found by scanning the package.

A kernel module defines ``FORCE_CLASSES`` (OpenMM class names), ``from_force(force, system)``
returning ``list[TermSpec]`` and ``energy(pos, term, batch)`` returning ``(B,)``. Its kernel name
is its module name; ``register_kernel`` adds one from elsewhere."""

import importlib
import pkgutil
from types import ModuleType
from typing import Any

from md_simulations.torch_potentials.native import kernels as _kernels_package
from md_simulations.torch_potentials.native.spec import UnsupportedForceError

_BY_NAME: dict[str, Any] = {}
_BY_FORCE: dict[str, Any] = {}
_discovered = False


def _index(name: str, module: Any) -> None:
    """Record ``module`` under kernel ``name`` and each of its ``FORCE_CLASSES``."""
    _BY_NAME[name] = module
    for force_class in getattr(module, "FORCE_CLASSES", ()):
        _BY_FORCE[force_class] = module


def _discover() -> None:
    """Import each ``native.kernels.<module>`` once and index it.

    :raises RuntimeError: when two modules claim one force class."""
    global _discovered
    if _discovered:
        return
    claimed: dict[str, str] = {}
    for info in pkgutil.iter_modules(_kernels_package.__path__):
        module = importlib.import_module(f"{_kernels_package.__name__}.{info.name}")
        _BY_NAME.setdefault(info.name, module)
        for force_class in getattr(module, "FORCE_CLASSES", ()):
            if force_class in claimed:
                raise RuntimeError(
                    f"kernels {claimed[force_class]!r} and {info.name!r} both claim {force_class!r}"
                )
            claimed[force_class] = info.name
            _BY_FORCE.setdefault(force_class, module)
    _discovered = True


def register_kernel(name: str, module: ModuleType | Any) -> None:
    """Add a kernel defined outside ``native/kernels/`` (any object with the kernel functions)."""
    _discover()
    _index(name, module)


def kernel_for(class_name: str) -> ModuleType | Any:
    """Return the kernel that compiles OpenMM force class ``class_name``.

    :raises UnsupportedForceError: when no kernel handles it."""
    _discover()
    try:
        return _BY_FORCE[class_name]
    except KeyError:
        raise UnsupportedForceError(f"no native kernel for OpenMM force {class_name!r}") from None


def kernel(name: str) -> ModuleType | Any:
    """Return the kernel named ``name`` (a ``TermSpec.kernel``)."""
    _discover()
    try:
        return _BY_NAME[name]
    except KeyError:
        raise KeyError(f"no native kernel named {name!r}") from None
