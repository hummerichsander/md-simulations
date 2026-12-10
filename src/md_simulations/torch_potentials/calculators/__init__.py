"""Engine-specific ASE calculators -- the extension point for new engines.

A new engine is one module here; ``Potential`` and ``bridge`` stay untouched. Nothing is
re-exported, so importing this package drags in no engine: import the one you need from its module."""
