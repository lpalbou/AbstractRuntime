"""`rendering.tool_results`: the one rule for what a tool result reads as."""
from __future__ import annotations

import json

import pytest

from abstractruntime.rendering.tool_results import rendered_text, tool_result_text

pytestmark = pytest.mark.basic

FAILED = "exit_code: 1\nbuilding\nerror[E0425]: not found\n\n❌ Command failed (exit code 1)"
TIMED_OUT = "[timed out — the foreground process may still be running.]\nstarted"


def test_a_tools_own_text_is_the_text_for_a_success_and_for_a_failure() -> None:
    ok = {"success": True, "exit_code": 0, "rendered": "exit_code: 0\nhi\n"}
    assert tool_result_text(output=ok, failed=False) == "exit_code: 0\nhi"
    failed = {"success": False, "error": "Command failed (exit code 1)", "rendered": FAILED}
    assert tool_result_text(output=failed, error="Command failed (exit code 1)", failed=True) == FAILED
    # No test on the prose: the text is the tool's, whatever the error sentence says.
    timed_out = {"success": False, "error": "Command timed out after 2s", "rendered": TIMED_OUT}
    assert tool_result_text(output=timed_out, error="Command timed out after 2s", failed=True) == TIMED_OUT


def test_a_failure_without_its_own_text_is_the_error_sentence_then_the_output() -> None:
    explained = {"success": False, "error": "no backend answered", "backends_tried": ["a", "b"]}
    sentence, _, rest = tool_result_text(output=explained, error="no backend answered", failed=True).partition("\n")
    assert sentence == "no backend answered" and json.loads(rest) == explained
    assert tool_result_text(output="partial text", error="it stopped", failed=True) == "it stopped\npartial text"
    assert tool_result_text(output=["a", 1], error="bad", failed=True) == 'bad\n["a", 1]'
    assert tool_result_text(output=None, error="File not found", failed=True) == "File not found"
    assert tool_result_text(output={}, error="File not found", failed=True) == "File not found"
    assert tool_result_text(output={"rendered": "   "}, error="e", failed=True) == 'e\n{"rendered": "   "}'
    assert tool_result_text(output=None, error=None, failed=True) == "Tool execution failed"
    assert tool_result_text(output=None, error={"code": 7}, failed=True) == '{"code": 7}'  # never a repr


def test_a_success_without_its_own_text_is_its_output() -> None:
    assert tool_result_text(output="plain", failed=False) == "plain"
    assert tool_result_text(output=None, failed=False) == ""
    assert tool_result_text(output={"é": [1, 2]}, failed=False) == '{"é": [1, 2]}'
    assert tool_result_text(output={"a": 1}, failed=False, json_indent=2) == '{\n  "a": 1\n}'


def test_rendered_text_is_only_a_non_empty_string_of_an_object() -> None:
    assert rendered_text({"rendered": " x \n"}) == "x"
    for output in ({"rendered": ""}, {"rendered": {"$artifact": "a1"}}, {"other": 1}, "rendered", None, ["rendered"]):
        assert rendered_text(output) is None
