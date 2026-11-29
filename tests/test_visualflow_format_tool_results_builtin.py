"""Format Tool Results (`data_format_tool_results`): one digest line per tool result.

A failed call that has its own text (a command: what it printed and the failure line, in
`output.rendered`) shows that text, not only its error sentence.
"""
from __future__ import annotations

from abstractruntime.visualflow_compiler.visual.builtins import data_format_tool_results


def _result(name: str, *, success: bool, output, error=None) -> dict:
    return {"call_id": "c1", "name": name, "success": success, "output": output, "error": error}


def _digest(result: dict) -> str:
    return data_format_tool_results({"tool_results": [result]})


def test_a_failed_command_shows_what_it_printed() -> None:
    rendered = "exit_code: 1\nbuilding\nerror[E0425]: not found\n\n❌ Command failed (exit code 1)"
    out = {"success": False, "error": "Command failed (exit code 1)", "command": "cargo build", "rendered": rendered}

    digest = _digest(_result("shell_exec", success=False, output=out, error="Command failed (exit code 1)"))

    head, _, text = digest.partition(" : ")
    assert head.endswith("[FAILURE]")
    assert text == rendered  # the error sentence is already its last line: said once


def test_a_failed_call_whose_text_does_not_say_why_shows_the_error_first() -> None:
    error = "Command timed out after 2s; the session survives"
    rendered = "[timed out — the foreground process may still be running.]\nstarted"
    out = {"success": False, "error": error, "command": "sleep 30", "timed_out": True, "rendered": rendered}

    digest = _digest(_result("shell_exec", success=False, output=out, error=error))

    assert digest.partition(" : ")[2] == f"{error}\n{rendered}"


def test_a_failed_call_without_text_shows_its_error() -> None:
    structured = _digest(_result("web_search", success=False, output={"success": False, "error": "no backend answered"},
                                 error="no backend answered"))
    assert structured.partition(" : ")[2] == "no backend answered"
    plain = _digest(_result("read_file", success=False, output=None, error="File not found"))
    assert plain.partition(" : ")[2] == "File not found"


def test_a_successful_command_shows_its_text() -> None:
    out = {"success": True, "error": None, "command": "echo hi", "rendered": "exit_code: 0\nhi"}

    digest = _digest(_result("shell_exec", success=True, output=out))

    head, _, text = digest.partition(" : ")
    assert head.endswith("[SUCCESS]") and text == "exit_code: 0\nhi"
