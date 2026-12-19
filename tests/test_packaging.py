"""Pin the eager import set so the slim installs cannot regress.

``import md_simulations`` must not pull the ``simulate`` stack (openmm, beamtime, tqdm,
mdtraj) nor the ``torch-potentials`` one (torch, ase). Each check runs in a subprocess,
a clean interpreter rather than this session's polluted ``sys.modules``."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

from md_simulations.config.base import GromacsNativeConfig

FORBIDDEN = ("openmm", "beamtime", "tqdm", "mdtraj", "torch", "ase")

# Importing these must not pull the forbidden set either: the config/workspace layer and
# the CLI are what ``md-sim check-job`` and ``md-sim config`` run on a core install.
CORE_MODULES = (
    "md_simulations",
    "md_simulations.config",
    "md_simulations.workspace",
    "md_simulations.preflight",
    "md_simulations.cli",
    "md_simulations.tracking",
    "md_simulations.run_layout",
    "md_simulations.units",
)

# ``md_simulations.torch_potentials`` imports torch eagerly now, so its tests need the extra.
needs_torch = pytest.mark.skipif(
    importlib.util.find_spec("torch") is None, reason="requires the 'torch-potentials' extra"
)


def _run(code: str) -> subprocess.CompletedProcess:
    """Run ``code`` in a clean interpreter."""
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)


def _loaded_forbidden(module: str) -> list[str]:
    """Import ``module`` in a subprocess and list the forbidden top-level packages loaded."""
    proc = _run(
        f"import {module}; import sys, json; "
        "print(json.dumps(sorted(m.split('.')[0] for m in sys.modules)))"
    )
    assert proc.returncode == 0, proc.stderr
    loaded = set(json.loads(proc.stdout.splitlines()[-1]))
    return sorted(loaded & set(FORBIDDEN))


def test_eager_imports() -> None:
    """``import md_simulations`` imports none of the forbidden third-party packages."""
    assert _loaded_forbidden("md_simulations") == []


@pytest.mark.parametrize("module", CORE_MODULES[1:])
def test_core_layer_imports_are_clean(module: str) -> None:
    """The config, workspace, preflight and cli entry points import cleanly."""
    assert _loaded_forbidden(module) == []


@needs_torch
def test_annotations_do_not_import_engines() -> None:
    """``build`` keeps the engine names under TYPE_CHECKING, so nothing evaluates them."""
    proc = _run(
        "import sys; import md_simulations.torch_potentials.build as b; "
        "assert 'md_simulations.engines' not in sys.modules; "
        "print(b._build_openmm_system.__annotations__['return'])"
    )
    assert proc.returncode == 0, proc.stderr
    assert "BuiltSystem" in proc.stdout


@needs_torch
@pytest.mark.parametrize("first", ["md_simulations.engines", "md_simulations.torch_potentials"])
def test_import_order_both_ways(first: str) -> None:
    """Engines and torch_potentials import in either order without a circular import."""
    other = (
        "md_simulations.torch_potentials"
        if first == "md_simulations.engines"
        else "md_simulations.engines"
    )
    proc = _run(f"import {first}; import {other}; import md_simulations.cli")
    assert proc.returncode == 0, proc.stderr


@needs_torch
def test_cgschnet_potential_imports_before_torch_potentials() -> None:
    """The potential module imports first without a cycle, and the package still exports its class."""
    proc = _run(
        "import md_simulations.cgschnet.potential as p\n"
        "import md_simulations.torch_potentials as tp\n"
        "assert tp.CGSchNetPotential is p.CGSchNetPotential\n"
        "from md_simulations.torch_potentials import CGSchNetPotential\n"
    )
    assert proc.returncode == 0, proc.stderr


@needs_torch
def test_openmm_engine_dispatch_still_works(monkeypatch: pytest.MonkeyPatch) -> None:
    """The deferred import keeps the ``OpenMMEngine`` check and the engine factory live."""
    import md_simulations.engines as engines
    from md_simulations.torch_potentials.build import _build_openmm_system

    cfg = GromacsNativeConfig(
        system="t", output_subdir="t", input_gro="a.gro", top="a.top", mdp="m.mdp"
    )
    with pytest.raises(NotImplementedError, match="gromacs_native"):
        _build_openmm_system(cfg, "/data", True)

    sentinel = object()

    class _Stub(engines.OpenMMEngine):
        def __init__(self) -> None:
            pass

        def build_system(self):
            return sentinel

        def run(self) -> None:
            pass

    monkeypatch.setattr(engines, "build_engine", lambda *a, **k: _Stub())
    assert _build_openmm_system(cfg, "/data", True) is sentinel


_BLOCK_SIMULATE = (
    "import sys\n"
    "class Block:\n"
    "    def find_spec(self, name, path=None, target=None):\n"
    "        if name.split('.')[0] in ('openmm', 'beamtime'):\n"
    "            raise ModuleNotFoundError(f'No module named {name!r}', name=name)\n"
    "sys.meta_path.insert(0, Block())\n"
)


def test_engines_without_openmm_names_the_simulate_extra() -> None:
    """With openmm unimportable, ``import md_simulations.engines`` raises with the hint."""
    proc = _run(
        _BLOCK_SIMULATE + "try:\n"
        "    import md_simulations.engines\n"
        "except ModuleNotFoundError as exc:\n"
        "    assert 'simulate' in str(exc), exc\n"
        "    assert exc.name in ('openmm', 'beamtime'), exc.name\n"
        "    print('ok')\n"
        "else:\n"
        "    raise SystemExit('engines imported without openmm')\n"
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.split() == ["ok"]


def test_cgschnet_package_imports_no_torch_or_mlcg() -> None:
    """``import md_simulations.cgschnet`` is a docstring: no torch, mlcg or other forbidden package."""
    assert _loaded_forbidden("md_simulations.cgschnet") == []
    proc = _run("import md_simulations.cgschnet, sys; print('mlcg' in sys.modules)")
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.split() == ["False"]


def test_core_numpy_submodules_import_without_openmm() -> None:
    """Without openmm, core imports and its numpy-only submodules resolve, as cgschnet/dataset.py requires."""
    proc = _run(
        _BLOCK_SIMULATE + "import md_simulations.core\n"
        "from md_simulations.core.forces import FORCES_FILE, ForceWriter, read_forces\n"
        "from md_simulations.core.remd.exchange import swap_probability\n"
        "from md_simulations.core.logging import setup_logger\n"
        "import md_simulations.prep.migrate_forces, md_simulations.cgschnet.dataset\n"
        "assert 'openmm' not in sys.modules\n"
        "print('ok')\n"
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.split() == ["ok"]


@needs_torch
def test_torch_integrators_import_without_openmm() -> None:
    """``core.torch_integrators`` needs torch only: it loads with openmm blocked."""
    proc = _run(
        _BLOCK_SIMULATE + "from md_simulations.core.torch_integrators import LangevinBAOAB\n"
        "assert 'openmm' not in sys.modules\n"
        "print('ok')\n"
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.split() == ["ok"]


@needs_torch
def test_native_evaluation_modules_import_without_openmm() -> None:
    """The native spec, batch, pair, geometry, registry, energy, kernel and expression modules load without openmm.

    openmm is blocked rather than merely checked for: ``md_simulations.torch_potentials`` imports
    mdtraj, which loads openmm whenever it is installed."""
    proc = _run(
        _BLOCK_SIMULATE + "import md_simulations.torch_potentials.native\n"
        "from md_simulations.torch_potentials.native import batch, energy, geometry, pairs, registry, spec\n"
        "from md_simulations.torch_potentials.native import virtual_sites\n"
        "from md_simulations.torch_potentials.native import expressions\n"
        "registry.kernel_for('CMMotionRemover')\n"
        "assert 'openmm' not in sys.modules\n"
        "print('ok')\n"
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.split() == ["ok"]


def test_extras_module_is_stdlib_only() -> None:
    """``_extras`` imports only the stdlib and re-raises foreign errors untouched."""
    import ast

    from md_simulations import _extras

    tree = ast.parse(Path(_extras.__file__).read_text())
    imported = {
        (node.module if isinstance(node, ast.ImportFrom) else alias.name).split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, (ast.Import, ast.ImportFrom))
        for alias in getattr(node, "names", [None])
    }
    assert imported <= set(sys.stdlib_module_names), imported

    with pytest.raises(ModuleNotFoundError) as hinted:
        _extras.reraise_missing_extra(ModuleNotFoundError("x", name="openmm.app"), "HINT")
    assert hinted.value.args[0] == "HINT" and hinted.value.name == "openmm.app"

    other = ModuleNotFoundError("y", name="scipy")
    with pytest.raises(ModuleNotFoundError) as foreign:
        _extras.reraise_missing_extra(other, "HINT")
    assert foreign.value is other
