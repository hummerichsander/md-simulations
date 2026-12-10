"""Install guidance for the optional extras, stdlib only so every entry point can import it."""

from typing import NoReturn

# Third-party modules that only the ``simulate`` extra installs. A ModuleNotFoundError
# for one of these gets the install hint; any other missing module is left untouched.
SIMULATE_MODULES: frozenset[str] = frozenset({"openmm", "beamtime", "tqdm", "mdtraj"})

TORCH_POTENTIALS_HINT = (
    "needs the 'torch-potentials' extra: install with "
    "`uv sync --extra torch-potentials` "
    "(or `pip install md-simulations[torch-potentials]`)."
)

# cgschnet cannot reuse TORCH_POTENTIALS_HINT: it needs the mlcg stack on top of torch, and
# mlcg pins Python ==3.12.*, so a 3.10/3.11 user following the generic hint would retry the
# install forever without ever being told why it resolves to nothing.
CGSCHNET_HINT = (
    "needs the 'cgschnet-potentials' extra on Python 3.12: install with "
    "`uv sync --extra cgschnet-potentials` "
    "(mlcg pins Python ==3.12.*, so it is unavailable on 3.10/3.11)."
)


def extra_hint(module: str, extra: str = "simulate") -> str:
    """Build the install hint that names ``module`` and the ``extra`` it needs."""
    return (
        f"{module} needs the '{extra}' extra: install with "
        f"`pip install 'md-simulations[{extra}]'` (or `uv sync --extra {extra}`)."
    )


def reraise_missing_extra(
    exc: ModuleNotFoundError, hint: str, modules: frozenset[str] = SIMULATE_MODULES
) -> NoReturn:
    """Raise ``hint`` as a ModuleNotFoundError if ``exc`` is a missing ``modules`` member, else re-raise ``exc``."""
    if (exc.name or "").split(".")[0] in modules:
        raise ModuleNotFoundError(hint, name=exc.name) from exc
    raise exc
