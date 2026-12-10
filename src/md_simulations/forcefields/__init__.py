"""Bundled custom OpenMM force-field XML files and a name resolver."""

from pathlib import Path

_FF_DIR = Path(__file__).parent


def resolve_forcefield_files(files: list[str]) -> list[str]:
    """Resolve force-field entries, rewriting names bundled in ``forcefields/`` to absolute paths.

    OpenMM built-in names (e.g. ``amber14-all.xml``) pass through unchanged."""
    resolved = []
    for f in files:
        bundled = _FF_DIR / f
        resolved.append(str(bundled) if bundled.is_file() else f)
    return resolved
