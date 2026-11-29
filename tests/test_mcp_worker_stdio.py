from __future__ import annotations

from pathlib import Path

import pytest


def test_mcp_worker_list_and_call(tmp_path: Path) -> None:
    pytest.importorskip("abstractcore")

    from abstractruntime.integrations.abstractcore.mcp_worker import build_worker_state, handle_mcp_request

    state = build_worker_state(toolsets=["files"])

    init = handle_mcp_request(req={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-11-25"}}, state=state)
    assert init is not None
    assert init["result"]["protocolVersion"] == "2025-11-25"

    listed = handle_mcp_request(req={"jsonrpc": "2.0", "id": 2, "method": "tools/list"}, state=state)
    assert listed is not None
    tools = listed["result"]["tools"]
    assert isinstance(tools, list) and tools
    names = {t.get("name") for t in tools if isinstance(t, dict)}
    assert "list_files" in names

    (tmp_path / "hello.txt").write_text("hello")
    call = handle_mcp_request(
        req={
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "list_files",
                "arguments": {"directory_path": str(tmp_path), "pattern": "*", "recursive": False, "include_hidden": False, "head_limit": 50},
            },
        },
        state=state,
    )
    assert call is not None
    assert call["result"]["isError"] is False
    content = call["result"]["content"]
    assert isinstance(content, list) and content and content[0]["type"] == "text"
    assert "hello.txt" in str(content[0].get("text") or "")



# ---------------------------------------------------------------------------
# What the client reads is what the tool result reads as (`rendering.tool_results`)
# ---------------------------------------------------------------------------

def _command_like(command: str) -> dict:
    """Shaped like AbstractCore's `shell_exec` result for a non-zero exit: `rendered` ends with the failure."""
    return {
        "success": False,
        "error": "Command failed (exit code 1)",
        "command": command,
        "return_code": 1,
        "rendered": "exit_code: 1\nbuilding\nerror[E0425]: not found\n\n❌ Command failed (exit code 1)",
    }


def _timed_out_like(command: str) -> dict:
    """Shaped like `shell_exec`'s result for a timeout: `rendered` is its timed-out notice and the output so far."""
    return {
        "success": False,
        "error": "Command timed out after 2s; the session survives",
        "command": command,
        "timed_out": True,
        "rendered": "[timed out — the foreground process may still be running.]\nstarted",
    }


def _explained(query: str) -> dict:
    """A failure with a structured explanation and no text of its own."""
    return {"success": False, "error": "no backend answered", "query": query, "backends_tried": ["a", "b"]}


def _plain(text: str) -> str:
    return "Error: nothing to do"


def _succeeded_like(command: str) -> dict:
    """Shaped like `shell_exec`'s result for a command that succeeds."""
    return {"success": True, "error": None, "command": command, "exit_code": 0, "rendered": "exit_code: 0\nalpha\nbeta\n"}


def _object(key: str) -> dict:
    return {"key": key, "items": [1, 2]}


def _error_object(code: int) -> dict:
    """A provider's error body handed back as it came: `error` is an object."""
    return {"error": {"code": code, "reasons": ["quota"]}}


def _worker_state():
    from abstractruntime.integrations.abstractcore.mcp_worker import McpWorkerState
    from abstractruntime.integrations.abstractcore.tool_executor import MappingToolExecutor

    tool_map = {"command_like": _command_like, "timed_out_like": _timed_out_like, "explained": _explained, "plain": _plain,
                "succeeded_like": _succeeded_like, "object": _object, "error_object": _error_object}
    return McpWorkerState(tools=[], executor=MappingToolExecutor(tool_map))


def _call(state, name: str, arguments: dict) -> dict:
    from abstractruntime.integrations.abstractcore.mcp_worker import handle_mcp_request

    response = handle_mcp_request(
        req={"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": arguments}},
        state=state,
    )
    assert response is not None
    return response["result"]


def test_mcp_worker_failed_call_sends_the_tools_own_text() -> None:
    import json

    state = _worker_state()

    # A command result: `rendered` is the text a model reads (the output and the failure).
    failed = _call(state, "command_like", {"command": "cargo build"})
    assert failed["isError"] is True
    assert failed["content"] == [{"type": "text", "text": _command_like("cargo build")["rendered"]}]
    assert failed["structuredContent"] == _command_like("cargo build")  # the whole result, where MCP puts it

    # A timed-out command: its text is its notice and the output so far, as the tool wrote it.
    timed_out = _call(state, "timed_out_like", {"command": "sleep 30"})
    assert timed_out["isError"] is True
    assert timed_out["content"][0]["text"] == "[timed out — the foreground process may still be running.]\nstarted"
    assert timed_out["structuredContent"]["error"] == "Command timed out after 2s; the session survives"

    # Any other structured failure: the error line, then the tool's explanation as JSON.
    explained = _call(state, "explained", {"query": "q"})
    assert explained["isError"] is True
    first_line, _, rest = explained["content"][0]["text"].partition("\n")
    assert first_line == "no backend answered"
    assert json.loads(rest) == _explained("q")

    # A failure with nothing but its sentence is that sentence.
    plain = _call(state, "plain", {"text": "x"})
    assert plain == {"content": [{"type": "text", "text": "nothing to do"}], "isError": True}


def test_mcp_worker_successful_call_sends_the_tools_own_text_and_the_object() -> None:
    import json

    state = _worker_state()

    # A command that succeeds reads as its text (not as a JSON dump with that text escaped inside).
    ok = _call(state, "succeeded_like", {"command": "printf"})
    assert ok["isError"] is False
    assert ok["content"] == [{"type": "text", "text": "exit_code: 0\nalpha\nbeta"}]
    assert ok["structuredContent"] == _succeeded_like("printf")

    # An object without a text of its own: JSON as before, and the object itself.
    obj = _call(state, "object", {"key": "k"})
    assert obj["isError"] is False and json.loads(obj["content"][0]["text"]) == _object("k")
    assert obj["structuredContent"] == _object("k")


def test_mcp_worker_answers_a_tool_whose_error_is_an_object() -> None:
    """`{"error": {...}}` is a failed call (it used to raise `TypeError: unhashable type` in the executor)."""
    import json

    result = _call(_worker_state(), "error_object", {"code": 429})

    assert result["isError"] is True
    sentence, _, rest = result["content"][0]["text"].partition("\n")
    assert json.loads(sentence) == {"code": 429, "reasons": ["quota"]}
    assert json.loads(rest) == _error_object(429)


def test_mcp_worker_failed_call_keeps_its_output_through_the_remote_executor() -> None:
    """Worker -> `McpToolExecutor`: the failed result's `error` is the text the worker sent."""
    from abstractruntime.integrations.abstractcore.tool_executor import McpToolExecutor

    state = _worker_state()

    class _Client:
        def call_tool(self, *, name: str, arguments: dict) -> dict:
            return _call(state, name, arguments)

    executor = McpToolExecutor(server_id="srv", mcp_url="http://mcp.test/", mcp_client=_Client())
    out = executor.execute(tool_calls=[{"name": "mcp::srv::command_like", "arguments": {"command": "cargo build"}, "call_id": "c1"}])

    result = out["results"][0]
    assert result["success"] is False and result["call_id"] == "c1"
    lines = result["error"].splitlines()
    assert lines[0] == "exit_code: 1" and "error[E0425]: not found" in lines
    assert lines[-1].endswith("Command failed (exit code 1)")

    ok = executor.execute(tool_calls=[{"name": "mcp::srv::succeeded_like", "arguments": {"command": "printf"}, "call_id": "c2"}])
    assert ok["results"][0]["success"] is True and ok["results"][0]["output"] == "exit_code: 0\nalpha\nbeta"
