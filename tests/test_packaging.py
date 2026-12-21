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

FORBIDDEN = ("openmm", "beamtime", "tqdm", "mdtraj", "torch", "ase", "mlcg")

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
    "md_simulations.cgschnet",
)

# ``md_simulations.torch_potentials`` imports torch eagerly now, so its tests need the extra.
needs_torch = pytest.mark.skipif(
    importlib.util.find_spec("torch") is None, reason="requires the 'torch-potentials' extra"
)


def _run(code: str) -> subprocess.CompletedProcess:
    """Run ``code`` in a clean interpreter."""
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)


def test_core_install_imports_no_extras() -> None:
    """The config, workspace, preflight, cli and cgschnet entry points load no extra's package."""
    proc = _run(
        "import importlib, json, sys\n"
        f"for name in {CORE_MODULES!r}:\n"
        "    importlib.import_module(name)\n"
        "print(json.dumps(sorted(m.split('.')[0] for m in sys.modules)))"
    )
    assert proc.returncode == 0, proc.stderr
    loaded = set(json.loads(proc.stdout.splitlines()[-1]))
    assert sorted(loaded & set(FORBIDDEN)) == []


@needs_torch
def test_import_order_is_free() -> None:
    """Engines, torch_potentials and the cgschnet potential import in either order without a cycle."""
    orders = (
        "import md_simulations.engines; import md_simulations.torch_potentials; import md_simulations.cli",
        "import md_simulations.cgschnet.potential as p; import md_simulations.torch_potentials as tp; "
        "import md_simulations.engines; assert tp.CGSchNetPotential is p.CGSchNetPotential",
    )
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", code],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        for code in orders
    ]
    for proc in procs:
        # communicate, not wait: a failing import can fill the stderr pipe and deadlock wait()
        _, stderr = proc.communicate()
        assert proc.returncode == 0, stderr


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


@needs_torch
def test_modules_that_read_openmm_by_duck_typing_import_without_it() -> None:
    """Core's numpy-only parts, the torch integrators and the native evaluation modules load with openmm blocked.

    openmm is blocked rather than merely checked for: ``md_simulations.torch_potentials`` imports
    mdtraj, which loads openmm whenever it is installed."""
    proc = _run(
        _BLOCK_SIMULATE + "import md_simulations.core\n"
        "from md_simulations.core.forces import FORCES_FILE, ForceWriter, read_forces\n"
        "from md_simulations.core.remd.exchange import swap_probability\n"
        "from md_simulations.core.logging import setup_logger\n"
        "import md_simulations.prep.migrate_forces, md_simulations.cgschnet.dataset\n"
        "from md_simulations.core.torch_integrators import LangevinBAOAB\n"
        "import md_simulations.torch_potentials.native\n"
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
