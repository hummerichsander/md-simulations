"""``reexport``: a legacy checkpoint is unpickled through shims and saved again with its parameters untouched."""

import sys
import types
from pathlib import Path

import pytest
import torch
from torch import Tensor, nn

pytest.importorskip("torch_geometric", reason="requires the 'cgschnet-potentials' extra")

from torch_geometric.nn import MessagePassing  # noqa: E402

from md_simulations.cgschnet.reexport import _install_legacy_pyg_shims, main, reexport  # noqa: E402

INSPECTOR = "torch_geometric.nn.conv.utils.inspector"


class _Conv(MessagePassing):
    """A convolution with one parameter, so a lost state is visible."""

    def __init__(self) -> None:
        super().__init__(aggr="add")
        self.weight = nn.Parameter(torch.arange(3.0))

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        """Pass the weighted features along the edges."""
        return self.propagate(edge_index, x=x * self.weight)


class _Model(nn.Module):
    """A model with a message-passing layer and a linear one."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = _Conv()
        self.out = nn.Linear(3, 1)


@pytest.fixture(autouse=True)
def _restore_the_shims(monkeypatch: pytest.MonkeyPatch) -> None:
    """Undo what ``_install_legacy_pyg_shims`` patches: ``MessagePassing.__setstate__`` and two ``sys.modules`` entries."""
    monkeypatch.setattr(MessagePassing, "__setstate__", MessagePassing.__setstate__, raising=False)
    for name in ("torch_geometric.nn.conv.utils", INSPECTOR):
        monkeypatch.setitem(sys.modules, name, sys.modules.get(name, types.ModuleType(name)))


@pytest.fixture
def model_file(tmp_path: Path) -> Path:
    """A saved ``_Model`` with distinctive parameters."""
    torch.manual_seed(0)
    path = tmp_path / "legacy.pt"
    torch.save(_Model(), path)
    return path


def _parameters(path: Path) -> dict[str, Tensor]:
    """The state dict of the model saved at ``path``, whether bare or under a ``model`` key."""
    obj = torch.load(path, map_location="cpu", weights_only=False)
    return (obj["model"] if isinstance(obj, dict) else obj).state_dict()


def test_reexport_keeps_every_parameter(
    model_file: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The re-exported model has the parameters of the original, and the checksum that says so is printed."""
    out = tmp_path / "new.pt"

    reexport(str(model_file), str(out))

    before, after = _parameters(model_file), _parameters(out)
    assert before.keys() == after.keys()
    assert all(torch.equal(before[k], after[k]) for k in before)
    assert "Parameter checksum" in capsys.readouterr().out


def test_reexport_unwraps_a_model_key(model_file: Path, tmp_path: Path) -> None:
    """A checkpoint stored as ``{"model": ...}`` is saved as the bare model."""
    wrapped = tmp_path / "wrapped.pt"
    torch.save({"model": torch.load(model_file, weights_only=False)}, wrapped)
    out = tmp_path / "new.pt"

    reexport(str(wrapped), str(out))

    assert isinstance(torch.load(out, weights_only=False), _Model)


def test_main_reads_the_model_file_and_writes_the_output(
    model_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The command line is ``model_file -o out``."""
    out = tmp_path / "new.pt"
    monkeypatch.setattr(sys, "argv", ["md-sim-cgschnet-reexport", str(model_file), "-o", str(out)])

    main()

    assert out.is_file()


def test_the_shim_rebuilds_a_message_passing_layer_from_legacy_state() -> None:
    """After the shim, a layer pickled with a pre-2.5 inspector regains the framework attributes and keeps its parameters."""
    conv = _Conv()
    state = dict(conv.__dict__)
    del state["inspector"]
    _install_legacy_pyg_shims()
    legacy = sys.modules[INSPECTOR].Inspector()
    legacy.__setstate__({"params": {}})
    assert legacy.anything is None
    state["inspector"] = legacy

    rebuilt = _Conv.__new__(_Conv)
    rebuilt.__setstate__(state)

    assert hasattr(rebuilt, "inspector") and rebuilt.inspector is not legacy
    assert torch.equal(rebuilt.weight, conv.weight)
