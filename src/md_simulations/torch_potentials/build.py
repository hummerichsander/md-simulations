"""Bridge simulation configs to ASE calculators and differentiable torch potentials.

OpenMM-family engines export an ASE ``Calculator`` (:func:`build_calculator`, ``ase`` only) that
:class:`Potential` makes differentiable (:func:`build_potential`, needs ``torch``); the same force
field also compiles to native torch terms (:func:`build_spec`, :class:`NativePotential`), which
:func:`build_potential` prefers where they cover the config. ``cgschnet`` has no ASE calculator;
its native torch module is returned by :func:`build_potential` only. All of them satisfy
:class:`~md_simulations.torch_potentials.protocol.PotentialLike`. The extras are imported lazily,
so this module imports on a core install."""

from __future__ import annotations

import contextlib
import logging
import os
import warnings
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from md_simulations._extras import CGSCHNET_HINT, TORCH_POTENTIALS_HINT
from md_simulations.config import load_config, resolve_data_root
from md_simulations.config.base import SimulationConfig
from md_simulations.torch_potentials.protocol import PotentialLike

if TYPE_CHECKING:
    import numpy as np
    from ase.calculators.calculator import Calculator

    from md_simulations.engines import BuiltSystem, OpenMMEngine
    from md_simulations.torch_potentials.native.spec import SystemSpec
    from md_simulations.torch_potentials.potential import Potential

EXTRA_HINT = TORCH_POTENTIALS_HINT
# cgschnet keeps its own wording: it needs the mlcg stack on top of torch, and mlcg pins
# Python ==3.12.*, so the generic hint would send a 3.10/3.11 user into an install that
# resolves to nothing.
CGSCHNET_EXTRA_HINT = CGSCHNET_HINT


@contextlib.contextmanager
def _silence_build() -> Iterator[None]:
    """Silence the verbose output emitted while building a calculator.

    The build is noisy on three channels the caller cannot otherwise control:
    ``md_simulations`` logs at INFO, ``openawsem`` prints to stdout, and Biopython
    emits deprecation warnings. This raises the ``md_simulations`` logger to
    WARNING, redirects stdout to ``os.devnull``, and ignores warnings for the
    duration, restoring all three on exit. Exceptions and WARNING+ logs still
    propagate.

    :yield: None."""
    pkg_logger = logging.getLogger("md_simulations")
    prev_level = pkg_logger.level
    pkg_logger.setLevel(logging.WARNING)
    try:
        with (
            warnings.catch_warnings(),
            open(os.devnull, "w") as devnull,
            contextlib.redirect_stdout(devnull),
        ):
            warnings.simplefilter("ignore")
            yield
    finally:
        pkg_logger.setLevel(prev_level)


def _openmm_engine(
    config: SimulationConfig, data_root: str | Path | None, *, needs_root: bool = True
) -> OpenMMEngine:
    """Build the config's engine, rejecting engines with no OpenMM bridge.

    :param data_root: Data root for resolving inputs, or ``None`` for the usual precedence.
    :param needs_root: ``False`` when scoring a caller's topology: a missing root is then no error
        here and the engine gets ``None``, so only an input resolved against it raises.
    :raises NotImplementedError: If the config's engine has no calculator bridge."""
    # Imported here, not at module scope: the engines pull in openmm, and
    # ``import md_simulations`` must stay free of it (the ``simulate`` extra).
    from md_simulations.engines import OpenMMEngine, build_engine

    root: Path | None
    try:
        root = resolve_data_root(config, str(data_root) if data_root is not None else None)
    except ValueError:
        if needs_root:
            raise
        root = None

    logger = logging.getLogger("md_simulations.torch_potentials")
    if not logger.handlers:
        logger.addHandler(logging.NullHandler())

    engine = build_engine(config, root, logger)
    if not isinstance(engine, OpenMMEngine):
        raise NotImplementedError(
            f"calculator export is not yet supported for engine {config.engine!r}"
        )
    return engine


def _build_openmm_system(
    config: SimulationConfig,
    data_root: str | Path | None,
    quiet: bool,
) -> BuiltSystem:
    """Build the engine's ``BuiltSystem``, rejecting engines with no OpenMM bridge.

    :raises NotImplementedError: If the config's engine has no calculator bridge."""
    with _silence_build() if quiet else contextlib.nullcontext():
        return _openmm_engine(config, data_root).build_system()


def _with_constraints(config: SimulationConfig, constraints: str | None) -> SimulationConfig:
    """The config with ``constraints`` replaced (validated), or itself for ``None``.

    :raises ValueError: If the config's engine has no ``constraints`` field, or the value is unknown."""
    if constraints is None:
        return config
    if "constraints" not in type(config).model_fields:
        raise ValueError(
            f"engine {config.engine!r} has no 'constraints' setting to override "
            f"(got constraints={constraints!r})"
        )
    return type(config).model_validate({**config.model_dump(), "constraints": constraints})


def build_spec(
    config: SimulationConfig | str | Path,
    topology: object,
    positions: object | None = None,
    data_root: str | Path | None = None,
    *,
    constraints: str | None = None,
    quiet: bool = True,
) -> SystemSpec:
    """Compile the native-torch spec of a caller's exact all-atom topology under the config's force field.

    The system is parameterised as is: no added atoms, no box, and the config's constraints, so
    ``constraints: hbonds`` leaves out the X-H bond springs and the energy equals the engine's own
    system (and the ASE potential). No constraint terms are compiled. Pass ``constraints="none"`` to
    score with every bond a spring, e.g. samples whose X-H bonds vary. See
    ``OpenMMEngine.scoring_system`` for what each engine does with the config.

    :param topology: An OpenMM or mdtraj ``Topology`` whose atoms are the system's particles.
    :param positions: ``(n_atoms, 3)`` in nm, for engines that need them to parameterise.
    :param constraints: Overrides the config's ``constraints`` for this call; ``None`` keeps it.
    :return: A spec whose ``source`` maps input atoms to particles (``None`` when the identity).
    :raises NotImplementedError: If the config's engine cannot parameterise a caller's topology.
    :raises ValueError: If ``constraints`` is unknown or the engine has no such setting.
    :raises UnsupportedForceError: If a force of the system has no native kernel."""
    config = load_config(config) if isinstance(config, (str, Path)) else config
    config = _with_constraints(config, constraints)
    built, source, topology = _scoring_system(config, topology, positions, data_root, quiet)
    return _compile_spec(built, source, topology)


def _scoring_system(
    config: SimulationConfig,
    topology: object,
    positions: object | None,
    data_root: str | Path | None,
    quiet: bool,
) -> tuple[BuiltSystem, np.ndarray | None, object]:
    """The engine's scoring ``System`` of the caller's topology, as ``build_spec`` compiles it.

    :param config: The config with its constraints already overridden (``_with_constraints``).
    :return: The built system, the input atom of each particle (``None`` for the identity), and the
        OpenMM topology (``topology`` converted when it was an mdtraj one)."""
    if hasattr(topology, "to_openmm"):  # an mdtraj Topology
        topology = topology.to_openmm()
    with _silence_build() if quiet else contextlib.nullcontext():
        engine = _openmm_engine(config, data_root, needs_root=False)
        built, source = engine.scoring_system(topology, positions)  # type: ignore[arg-type]
    return built, source, topology


def _compile_spec(built: BuiltSystem, source: np.ndarray | None, topology: object) -> SystemSpec:
    """Compile the scoring system to a spec, mapping input atoms to particles when ``source`` is set."""
    try:
        from md_simulations.torch_potentials.native.spec import system_spec
    except ModuleNotFoundError as exc:  # pragma: no cover - needs a core-only install
        raise ModuleNotFoundError(f"building a spec {EXTRA_HINT}") from exc

    spec = system_spec(built.system)
    if source is not None:
        import torch

        spec.source = torch.as_tensor(source, dtype=torch.long)
        spec.n_input = topology.getNumAtoms()  # type: ignore[attr-defined]
    return spec


def build_calculator(
    config: SimulationConfig | str | Path,
    data_root: str | Path | None = None,
    *,
    platform: str | None = None,
    groups: int | set[int] = -1,
    quiet: bool = True,
) -> Calculator:
    """Build an ASE calculator from a simulation config.

    :param data_root: Data root for resolving inputs; falls back to the usual
        ``MD_DATA_ROOT`` env var / ``config.data_root`` precedence when ``None``.
    :param platform: Optional OpenMM platform name (e.g. ``"CUDA"``, ``"CPU"``).
    :param groups: OpenMM force groups to include (bitmask or set of indices); ``-1`` is all.
    :param quiet: Suppress the build output (``md_simulations`` INFO logs, ``openawsem`` stdout,
        Biopython warnings).
    :raises NotImplementedError: If the config's engine has no calculator bridge."""
    config = load_config(config) if isinstance(config, (str, Path)) else config
    if config.engine == "cgschnet":
        # Checked before build_engine: there is no ASE calculator to build, and
        # CGSchNetEngine would only be constructed to be thrown away.
        raise NotImplementedError(
            "cgschnet has no ASE calculator: its mlcg model is neither TorchScriptable "
            "nor an ASE backend. It is natively differentiable instead, so use "
            "build_potential() to get a CGSchNetPotential."
        )

    built = _build_openmm_system(config, data_root, quiet)

    try:
        from md_simulations.torch_potentials.calculators.openmm import OpenMMCalculator
    except ModuleNotFoundError as exc:  # pragma: no cover - needs a core-only install
        raise ModuleNotFoundError(f"building a calculator {EXTRA_HINT}") from exc

    return OpenMMCalculator.from_system(
        built.system,
        built.positions,
        box_vectors=built.box_vectors,
        groups=groups,
        platform=platform,
    )


def build_potential(
    topology: mdtraj.Topology,  # noqa: F821
    config: SimulationConfig | str | Path,
    data_root: str | Path | None = None,
    *,
    platform: str | None = None,
    groups: int | set[int] = -1,
    quiet: bool = True,
    backend: Literal["auto", "native", "ase"] = "auto",
    constraints: str | None = None,
    hydrogens: Literal["virtual"] | None = None,
    rotors: Literal["staggered"] = "staggered",
    precision: Literal["double", "mixed"] | None = None,
    compile: bool = False,
    fast_forces: bool | None = None,
) -> PotentialLike:
    """Build a torch-differentiable potential (nm in, kJ/mol out) from a simulation config.

    ``cgschnet`` is the native, batched, twice differentiable ``CGSchNetPotential``. For
    OpenMM-family engines ``backend`` picks the route: ``"native"`` compiles the force field into
    torch terms (:class:`NativePotential`, batched, twice differentiable, no ASE) and ``"ase"`` is
    ``Potential(topology, build_calculator(config))``. ``"auto"`` takes the native potential where
    it covers the config (an AMBER config with ``implicit_solvent: true``, no force groups, every
    force having a kernel) and the ASE one otherwise.

    Both routes score the config's system, constraints included (``constraints: hbonds`` leaves
    out the X-H bond springs), and agree. ``constraints="none"`` overrides the config for this call
    on either route, to score with every bond a spring (potentials and forces that need the X-H
    degrees of freedom); ``None``, the default, keeps the config's value.

    :param topology: mdtraj ``Topology`` whose atoms match the config's system.
    :param platform: An OpenMM platform name for the ASE route. The native route reads ``cpu``,
        ``cuda`` (or ``cuda:N``) and ``mps`` as its torch device, any other name as the CPU, and
        ``None`` as following the positions' device.
    :param groups: OpenMM force groups; the native route and cgschnet take none, so anything other
        than the default ``-1`` selects the ASE route (an error for those two). On the native route,
        ``NativePotential.energy_terms(groups=...)`` selects them.
    :param backend: ``"auto"``, ``"native"`` or ``"ase"``.
    :param constraints: Overrides the config's ``constraints`` for this call (both routes).
    :param hydrogens: ``None`` (the default) scores the topology as given. ``"virtual"`` returns a
        :class:`MappedPotential` over the heavy atoms: ``pot(x_heavy)`` places every hydrogen at the
        force field's geometry (``pot.place``) and scores the full-atom system with the route
        above; ``topology`` stays the full topology, ``pot.input_atoms`` holds the heavy-atom
        indices that fix the input order. Only for ``engine: amber``.
    :param rotors: How rotatable groups (methyl, hydroxyl, amine) are oriented when
        ``hydrogens="virtual"``; ``"staggered"`` is the only value.
    :param precision: Passed to :class:`NativePotential`: ``"mixed"`` evaluates its pair kernels in
        float32 from float64 distances (see ``docs/potentials.md`` for the error). ``None`` and
        ``"double"`` are the full float64 evaluation and work on every route.
    :param compile: Passed to :class:`NativePotential` (inside a :class:`MappedPotential` too):
        evaluate through ``torch.compile``; first derivatives only (a second one raises); the first
        call compiles (seconds to a minute). Off by default; a native-potential option.
    :param fast_forces: A cgschnet option, passed to :class:`CGSchNetPotential`: ``None`` takes mlcg's
        fused kernels and a CUDA graph for ``forces`` on CUDA in float32, ``True`` requires them,
        ``False`` always uses autograd.
    :raises NotImplementedError: If the config's engine has no potential bridge, or
        ``backend="native"`` is asked for a config the native path does not score as configured.
    :raises ValueError: On an unknown ``backend``, ``hydrogens``, ``rotors`` or ``precision``,
        ``precision="mixed"`` or ``compile=True`` where the route is not native (the ASE route, or
        when ``"auto"`` falls back to it, and ``cgschnet``), ``fast_forces`` other than ``None`` on a
        route other than cgschnet, ``fast_forces=True`` where the fast path cannot run, ``constraints``
        unknown or not a setting of the config's engine (AWSEM, CGSchNet), or ``hydrogens="virtual"``
        for an engine other than ``amber``."""
    if backend not in ("auto", "native", "ase"):
        raise ValueError(f"backend must be 'auto', 'native' or 'ase', got {backend!r}")
    if hydrogens not in (None, "virtual"):
        raise ValueError(f"hydrogens must be None or 'virtual', got {hydrogens!r}")
    if precision not in (None, "double", "mixed"):
        raise ValueError(f"precision must be None, 'double' or 'mixed', got {precision!r}")
    config = load_config(config) if isinstance(config, (str, Path)) else config
    if hydrogens == "virtual":
        _check_virtual_hydrogens(config, rotors)
    config = _with_constraints(config, constraints)
    if config.engine == "cgschnet":
        _require_native("the cgschnet potential", precision=precision, compile=compile)
        if backend == "ase":
            build_calculator(config)  # raises the NotImplementedError naming cgschnet
        return _build_cgschnet_potential(
            topology, config, data_root, platform, groups, quiet, fast_forces
        )
    if fast_forces is not None:
        raise ValueError(
            f"fast_forces={fast_forces!r} is a cgschnet option and does not apply to the "
            f"{config.engine!r} engine; leave fast_forces unset"
        )

    if backend != "ase":
        reason = _native_gap(config, groups)
        if reason is not None and backend == "native":
            raise NotImplementedError(f"backend='native' cannot score this config: {reason}")
        if reason is None:
            native = _build_native_potential(
                topology,
                config,
                data_root,
                platform,
                quiet,
                strict=backend == "native",
                rotors=rotors if hydrogens else None,
                precision=precision or "double",
                compile=compile,
            )
            if native is not None:
                return native

    _require_native("the ASE route", precision=precision, compile=compile)
    try:
        from md_simulations.torch_potentials.potential import Potential
    except ModuleNotFoundError as exc:  # pragma: no cover - needs a core-only install
        raise ModuleNotFoundError(f"building a potential {EXTRA_HINT}") from exc

    ase = Potential(
        topology,
        build_calculator(config, data_root, platform=platform, groups=groups, quiet=quiet),
    )
    if not hydrogens:
        return ase
    built, _, scoring_topology = _scoring_system(config, topology, None, data_root, quiet)
    return _map_hydrogens(ase, built.system, scoring_topology, rotors)


def _require_native(route: str, *, precision: str | None, compile: bool) -> None:
    """Raise ``ValueError`` naming a native-only option (``precision="mixed"``, ``compile=True``) set
    on a non-native ``route``."""
    if precision not in (None, "double"):
        raise ValueError(
            f"precision={precision!r} is a native-potential option and does not apply to {route}; "
            "use backend='native' or leave precision unset"
        )
    if compile:
        raise ValueError(
            f"compile=True is a native-potential option and does not apply to {route}; "
            "use backend='native' or leave compile unset"
        )


def _check_virtual_hydrogens(config: SimulationConfig, rotors: str) -> None:
    """Validate ``hydrogens="virtual"`` against the config's engine and the ``rotors`` value.

    :raises ValueError: For an engine other than ``amber`` (the others have no explicit hydrogens
        or no scoring system) or an unknown ``rotors``."""
    try:
        from md_simulations.torch_potentials.hydrogens import ROTORS
    except ModuleNotFoundError as exc:  # pragma: no cover - needs a core-only install
        raise ModuleNotFoundError(f"placing hydrogens {EXTRA_HINT}") from exc

    if rotors not in ROTORS:
        raise ValueError(f"rotors must be one of {ROTORS}, got {rotors!r}")
    if config.engine != "amber":
        raise ValueError(
            f"hydrogens='virtual' needs engine 'amber' (explicit hydrogens and a scoring system), "
            f"got engine {config.engine!r}"
        )


def _map_hydrogens(
    inner: PotentialLike, system: object, topology: object, rotors: str
) -> PotentialLike:
    """Wrap ``inner`` in a :class:`MappedPotential` whose placement is read from ``system``."""
    from md_simulations.torch_potentials.hydrogens import HydrogenPlacement
    from md_simulations.torch_potentials.mapped import MappedPotential

    return MappedPotential(inner, HydrogenPlacement.from_system(system, topology, rotors=rotors))


def _native_gap(config: SimulationConfig, groups: int | set[int]) -> str | None:
    """Why the native path cannot score ``config`` as it means, or ``None`` when it can.

    Only engines whose ``scoring_system`` builds the configured system qualify; explicit solvent
    does not, since the native path would score it in vacuum."""
    if groups != -1:
        return (
            "build_potential's native route takes no force groups "
            "(NativePotential.energy_terms(groups=...) selects them)"
        )
    if config.engine != "amber":
        return f"engine {config.engine!r} has no native scoring system yet"
    if not config.implicit_solvent:  # type: ignore[attr-defined]
        return "explicit solvent is periodic and would be scored in vacuum"
    return None


def _build_native_potential(
    topology: mdtraj.Topology,  # noqa: F821
    config: SimulationConfig,
    data_root: str | Path | None,
    platform: str | None,
    quiet: bool,
    *,
    strict: bool,
    rotors: str | None = None,
    precision: Literal["double", "mixed"] = "double",
    compile: bool = False,
) -> PotentialLike | None:
    """Compile the config for ``topology`` into a :class:`NativePotential` on the platform's device.

    :param strict: Raise when a force has no native kernel instead of returning ``None``.
    :param rotors: When not ``None``, wrap the potential in a :class:`MappedPotential` whose
        placement is read from the very ``System`` the spec was compiled from.
    :param precision: The :class:`NativePotential` precision.
    :param compile: Whether the :class:`NativePotential` evaluates through ``torch.compile``.
    :return: The potential, or ``None`` when ``strict`` is off and a force has no kernel.
    :raises UnsupportedForceError: If ``strict`` and a force of the system has no native kernel."""
    try:
        from md_simulations.torch_potentials.native.potential import NativePotential
        from md_simulations.torch_potentials.native.spec import UnsupportedForceError
    except ModuleNotFoundError as exc:  # pragma: no cover - needs a core-only install
        raise ModuleNotFoundError(f"building a potential {EXTRA_HINT}") from exc

    built, source, scoring_topology = _scoring_system(config, topology, None, data_root, quiet)
    try:
        spec = _compile_spec(built, source, scoring_topology)
    except UnsupportedForceError as exc:
        if strict:
            raise
        logging.getLogger("md_simulations.torch_potentials").info(
            "native backend skipped, using ASE: %s", exc
        )
        return None
    native = NativePotential(
        spec, topology, device=_torch_device(platform), precision=precision, compile=compile
    )
    if rotors is None:
        return native
    return _map_hydrogens(native, built.system, scoring_topology, rotors)


def _torch_device(platform: str | None) -> str | None:
    """The torch device a platform name means (``cpu``, ``cuda[:N]``, ``mps``, else ``cpu``).

    ``None`` stays ``None``, so the potential follows the device of the positions."""
    if platform is None:
        return None
    name = platform.lower()
    return name if name in ("cpu", "mps") or name.split(":")[0] == "cuda" else "cpu"


def _build_cgschnet_potential(
    topology: mdtraj.Topology,  # noqa: F821
    config: SimulationConfig,
    data_root: str | Path | None,
    platform: str | None,
    groups: int | set[int],
    quiet: bool,
    fast_forces: bool | None,
) -> PotentialLike:
    """Build the native cgschnet potential, bypassing the ASE/engine path entirely.

    :param platform: An OpenMM-style platform name or a torch device; ``None`` defers
        to ``config.device``.
    :param groups: Must be the default ``-1``.
    :param fast_forces: See :func:`build_potential`.
    :raises ValueError: If ``groups`` selects a force-group subset.
    :raises ModuleNotFoundError: If the mlcg stack is unavailable."""
    if groups != -1:
        raise ValueError(
            f"force groups are an OpenMM concept; cgschnet has none (got groups={groups!r})."
        )

    root = resolve_data_root(config, str(data_root) if data_root is not None else None)

    logger = logging.getLogger("md_simulations.torch_potentials")
    if not logger.handlers:
        logger.addHandler(logging.NullHandler())

    try:
        from md_simulations.cgschnet.potential import CGSchNetPotential
    except ModuleNotFoundError as exc:  # pragma: no cover - needs a core-only install
        raise ModuleNotFoundError(f"building a potential {EXTRA_HINT}") from exc

    with _silence_build() if quiet else contextlib.nullcontext():
        try:
            return CGSchNetPotential.from_config(
                config,
                root,
                topology,
                device=None if platform is None else platform.lower(),
                fast_forces=fast_forces,
            )
        except ModuleNotFoundError as exc:
            # torch.load unpickles mlcg classes, so a missing mlcg surfaces here as a
            # bare "No module named 'mlcg'" from deep inside the unpickler.
            raise ModuleNotFoundError(
                f"building a cgschnet potential {CGSCHNET_EXTRA_HINT}"
            ) from exc


def build_potential_terms(
    topology: mdtraj.Topology,  # noqa: F821
    config: SimulationConfig | str | Path,
    data_root: str | Path | None = None,
    *,
    platform: str | None = None,
    quiet: bool = True,
) -> dict[str, Potential]:
    """Build one potential per OpenMM force, so an energy can be read term by term.

    Every force gets its own force group *before* the ``Context`` is created (OpenMM snapshots the
    assignments at construction). The potentials share one ``Context`` but carry their own
    calculator, since ASE only recomputes when positions, cell or pbc change. Terms without energy
    (``CMMotionRemover``) appear as zero, so the terms sum to ``build_potential``'s total.

    :param topology: mdtraj ``Topology`` whose atoms match the config's system.
    :return: Force name -> :class:`Potential`, in system order; repeated classes are suffixed
        ``#2``, ``#3``, ...
    :raises NotImplementedError: If the config's engine has no calculator bridge.
    :raises ValueError: If the system has more than 32 forces, OpenMM's group limit."""
    config = load_config(config) if isinstance(config, (str, Path)) else config
    try:
        from md_simulations.torch_potentials.calculators.openmm import OpenMMCalculator
        from md_simulations.torch_potentials.potential import Potential
    except ModuleNotFoundError as exc:  # pragma: no cover - needs a core-only install
        raise ModuleNotFoundError(f"building a potential {EXTRA_HINT}") from exc

    built = _build_openmm_system(config, data_root, quiet)

    num_forces = built.system.getNumForces()
    if num_forces > 32:
        raise ValueError(
            f"system has {num_forces} forces but OpenMM allows only 32 force groups; "
            "a per-term split is not possible for this system."
        )

    names: list[str] = []
    seen: dict[str, int] = {}
    for i in range(num_forces):
        force = built.system.getForce(i)
        force.setForceGroup(i)
        name = type(force).__name__
        seen[name] = seen.get(name, 0) + 1
        names.append(name if seen[name] == 1 else f"{name}#{seen[name]}")

    # one Context for all of them; the first calculator is what creates it.
    first = OpenMMCalculator.from_system(
        built.system,
        built.positions,
        box_vectors=built.box_vectors,
        groups={0},
        platform=platform,
    )
    calculators = [first] + [
        OpenMMCalculator(first.context, groups={i}) for i in range(1, num_forces)
    ]

    return {name: Potential(topology, calc) for name, calc in zip(names, calculators)}
