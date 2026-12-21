import json

import pytest

from md_simulations.cli._output import EXIT_FAILURE, EXIT_USAGE, emit, fail


def test_emit_json_is_one_object_that_starts_with_ok(capsys) -> None:
    """JSON mode prints one line, ``ok`` first, and an ``ok`` in the payload wins."""
    emit({"a": 1}, json_mode=True)
    assert capsys.readouterr().out == '{"ok": true, "a": 1}\n'
    emit({"ok": False, "a": 1}, json_mode=True, human="ignored")
    assert json.loads(capsys.readouterr().out) == {"ok": False, "a": 1}


def test_emit_human_prints_the_text_or_key_value_lines(capsys) -> None:
    """Human mode prints the given text, ``key: value`` lines for ``None`` and nothing for ``""``."""
    emit({"a": 1, "b": "x"}, json_mode=False)
    assert capsys.readouterr().out == "a: 1\nb: x\n"
    emit({"a": 1}, json_mode=False, human="text")
    assert capsys.readouterr().out == "text\n"
    emit({"a": 1}, json_mode=False, human="")
    assert capsys.readouterr().out == ""


def test_fail_json_prints_the_error_envelope_and_exits(capsys) -> None:
    """JSON failure is one ``{"ok": false, "error": {"type", "message"}}`` object on stdout."""
    with pytest.raises(SystemExit) as exc:
        fail(KeyError("k"), json_mode=True, code=EXIT_USAGE)
    assert exc.value.code == EXIT_USAGE
    captured = capsys.readouterr()
    assert json.loads(captured.out) == {
        "ok": False,
        "error": {"type": "KeyError", "message": "'k'"},
    }
    assert captured.err == ""
    with pytest.raises(SystemExit):
        fail(ValueError("v"), json_mode=True, error_type="Custom")
    assert json.loads(capsys.readouterr().out)["error"]["type"] == "Custom"


def test_fail_human_writes_prog_and_message_to_stderr(capsys) -> None:
    """Human failure keeps stdout empty and exits 1 unless told otherwise."""
    with pytest.raises(SystemExit) as exc:
        fail(ValueError("broken"), json_mode=False, prog="md-sim thing")
    assert exc.value.code == EXIT_FAILURE
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == "md-sim thing: broken\n"
