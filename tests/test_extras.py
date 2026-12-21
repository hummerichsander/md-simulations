import pytest

from md_simulations._extras import (
    CGSCHNET_HINT,
    SIMULATE_MODULES,
    TORCH_POTENTIALS_HINT,
    extra_hint,
    reraise_missing_extra,
)


def test_extra_hint_names_the_module_and_the_extra() -> None:
    """The hint says which module needs which extra, with the install command for it."""
    hint = extra_hint("openmm")
    assert hint.startswith("openmm needs the 'simulate' extra")
    assert "md-simulations[simulate]" in hint
    assert "uv sync --extra prep" in extra_hint("pandas", "prep")


def test_the_torch_hints_name_their_extra() -> None:
    """The two torch hints tell the install command, and the CGSchNet one names the Python it needs."""
    assert "--extra torch-potentials" in TORCH_POTENTIALS_HINT
    assert "--extra cgschnet-potentials" in CGSCHNET_HINT
    assert "3.12" in CGSCHNET_HINT


def test_a_missing_listed_module_becomes_the_hint() -> None:
    """A ModuleNotFoundError for a module of the extra, or one of its submodules, is raised again with the hint."""
    for name in ("openmm", "openmm.app"):
        original = ModuleNotFoundError(f"No module named {name!r}", name=name)
        with pytest.raises(ModuleNotFoundError, match="simulate") as info:
            reraise_missing_extra(original, extra_hint("openmm"))
        assert info.value.name == name
        assert info.value.__cause__ is original
    assert "openmm" in SIMULATE_MODULES


def test_any_other_missing_module_is_left_alone() -> None:
    """A ModuleNotFoundError for a module outside the list propagates unchanged, whatever the hint."""
    original = ModuleNotFoundError("No module named 'numpy'", name="numpy")
    with pytest.raises(ModuleNotFoundError) as info:
        reraise_missing_extra(original, "hint")
    assert info.value is original
    with pytest.raises(ModuleNotFoundError, match="hint"):
        reraise_missing_extra(original, "hint", modules=frozenset({"numpy"}))
