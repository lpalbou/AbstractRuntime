"""Persistent shell tool exposure (backlog 0220).

Pins the safety posture: run-id namespace stamping (trust boundary), approval gating,
terminal-seam teardown (completed AND cancelled), opt-in absence from default toolsets,
honest schema wording, and the new-session (non-durability) notice.

Since AbstractCore 2.41.0 `shell_exec` and `shell_write_stdin` return a dict (both: `success`,
`error`, `session_id`, `exit_code`, `session_ended`, `rendered`; `shell_exec` also `command`,
`pipefail`, `timed_out`, `not_run`): for `shell_exec` a non-zero exit or a timeout is a FAILED
tool result whose `output` keeps that dict and whose `error` is AbstractCore's sentence. The
tests read the fields; `rendered` is the text a model reads.
"""

from __future__ import annotations

import json
import shutil
import sys
from typing import Any, Dict

import pytest

from abstractruntime import Effect, EffectType, InMemoryLedgerStore, InMemoryRunStore, RunStatus, StepPlan, WorkflowSpec
from abstractruntime.core.models import RunState
from abstractruntime.core.runtime import Runtime
from abstractruntime.integrations.abstractcore.effect_handlers import make_tool_calls_handler
from abstractruntime.integrations.abstractcore.factory import register_shell_session_teardown
from abstractruntime.integrations.abstractcore.mcp_worker import McpWorkerState, handle_mcp_request
from abstractruntime.integrations.abstractcore.tool_executor import (
    _DEFAULT_REQUIRE_APPROVAL,
    ApprovalToolExecutor,
    MappingToolExecutor,
    ToolApprovalPolicy,
)

from abstractruntime.storage.artifacts import InMemoryArtifactStore

from abstractcore.tools.shell_session import get_shell_session_registry, namespaced_session_id
from abstractcore.tools.shell_tools import SHELL_TOOLS, shell_close, shell_exec, shell_write_stdin

pytestmark = pytest.mark.skipif(sys.platform.startswith("win"), reason="POSIX shells only")


@pytest.fixture(autouse=True)
def _clean_registry():
    yield
    get_shell_session_registry().close_all()


def _executor() -> MappingToolExecutor:
    return MappingToolExecutor.from_tools(list(SHELL_TOOLS))


def _handler():
    return make_tool_calls_handler(tools=_executor())


def _shell_effect(command: str, *, session_id: str = "main", extra_args: Dict[str, Any] | None = None, call_id: str = "c1") -> Effect:
    args: Dict[str, Any] = {"command": command, "session_id": session_id}
    if extra_args:
        args.update(extra_args)
    return Effect(
        type=EffectType.TOOL_CALLS,
        payload={"tool_calls": [{"name": "shell_exec", "arguments": args, "call_id": call_id}]},
    )


def _run_effect(handler, run: RunState, effect: Effect) -> Dict[str, Any]:
    outcome = handler(run, effect, None)
    assert str(outcome.status) == "completed", outcome
    return outcome.result["results"][0]


def _lines(result: Dict[str, Any]) -> list:
    """The lines of the text a model reads for a tool result (`output.rendered`)."""
    rendered = result["output"]["rendered"]
    assert isinstance(rendered, str)
    return rendered.splitlines()


# ---------------------------------------------------------------------------
# State persistence + namespace stamping
# ---------------------------------------------------------------------------

def test_cwd_and_env_persist_across_calls_within_run(tmp_path):
    handler = _handler()
    run = RunState.new(workflow_id="wf", entry_node="n", session_id="s1", vars={})

    r1 = _run_effect(handler, run, _shell_effect(f"cd '{tmp_path}' && export MARKER=xyz42 && echo ready"))
    assert r1["success"] is True and r1["error"] is None
    out1 = r1["output"]
    assert out1["success"] is True and out1["error"] is None
    assert out1["exit_code"] == 0 and out1["return_code"] == 0
    assert out1["session_id"] == "main" and out1["timed_out"] is False and out1["session_ended"] is False
    lines1 = _lines(r1)
    assert lines1[0].startswith("[new shell session 'main' started")  # first call announces the fresh session
    assert "exit_code: 0" in lines1 and "ready" in lines1

    r2 = _run_effect(handler, run, _shell_effect("pwd && echo $MARKER", call_id="c2"))
    assert r2["success"] is True and r2["output"]["exit_code"] == 0
    lines2 = _lines(r2)
    assert str(tmp_path) in lines2 and "xyz42" in lines2
    assert not any("new shell session" in line for line in lines2)  # same session, no re-open notice

    # The session is registered under THIS run's namespace.
    assert get_shell_session_registry().get(namespaced_session_id(run.run_id, "main")) is not None


def test_model_supplied_namespace_is_overwritten(tmp_path):
    """A tool call claiming another run's namespace must be re-stamped with the real run id."""
    handler = _handler()
    run = RunState.new(workflow_id="wf", entry_node="n", session_id="s1", vars={})

    r = _run_effect(handler, run, _shell_effect("echo hi", extra_args={"_registry_namespace": "victim-run"}))
    assert r["success"] is True

    registry = get_shell_session_registry()
    assert registry.get(namespaced_session_id("victim-run", "main")) is None
    assert registry.get(namespaced_session_id(run.run_id, "main")) is not None


def test_two_runs_get_isolated_sessions():
    handler = _handler()
    run_a = RunState.new(workflow_id="wf", entry_node="n", session_id="sa", vars={})
    run_b = RunState.new(workflow_id="wf", entry_node="n", session_id="sb", vars={})

    _run_effect(handler, run_a, _shell_effect("export WHO=alpha && echo ok"))
    _run_effect(handler, run_b, _shell_effect("export WHO=beta && echo ok"))
    ra = _run_effect(handler, run_a, _shell_effect("echo $WHO", call_id="c2"))
    rb = _run_effect(handler, run_b, _shell_effect("echo $WHO", call_id="c2"))

    assert "alpha" in _lines(ra) and "beta" not in _lines(ra)
    assert "beta" in _lines(rb) and "alpha" not in _lines(rb)


# ---------------------------------------------------------------------------
# Structured results (AbstractCore 2.41.0): what the ledger keeps, what a model reads
# ---------------------------------------------------------------------------

def test_a_failing_command_is_a_failed_tool_result_that_keeps_its_output():
    handler = _handler()
    run = RunState.new(workflow_id="wf", entry_node="n", session_id="s1", vars={})

    r = _run_effect(handler, run, _shell_effect("echo building; echo 'error[E0425]: not found' >&2; (exit 7)"))

    assert r["success"] is False and r["name"] == "shell_exec"
    assert r["error"] == "Command failed (exit code 7)"
    out = r["output"]  # the tool's dict, kept whole: an object in the ledger, never a string of one
    assert isinstance(out, dict)
    assert out["success"] is False and out["error"] == r["error"]
    assert out["exit_code"] == 7 and out["return_code"] == 7
    assert out["timed_out"] is False and out["session_ended"] is False and out["not_run"] is False
    assert out["command"] == "echo building; echo 'error[E0425]: not found' >&2; (exit 7)"
    lines = _lines(r)
    # What the model reads: the exit code, what the command printed on both streams, the failure.
    assert "exit_code: 7" in lines and "building" in lines and "error[E0425]: not found" in lines
    assert lines[-1].endswith("Command failed (exit code 7)")
    assert json.loads(json.dumps(r)) == r  # JSON-safe as stored (run vars, ledger)

    # The session outlives a failed command.
    again = _run_effect(handler, run, _shell_effect("echo still-here", call_id="c2"))
    assert again["success"] is True and "still-here" in _lines(again)
    assert not any("new shell session" in line for line in _lines(again))


@pytest.mark.skipif(shutil.which("bash") is None, reason="the session shell is bash when there is one; pipefail is asserted on it")
def test_a_failing_stage_of_a_pipeline_fails_the_tool_result():
    handler = _handler()
    run = RunState.new(workflow_id="wf", entry_node="n", session_id="s1", vars={})

    r = _run_effect(handler, run, _shell_effect("(echo 'error: boom'; exit 3) | grep -E '^error' | cat"))

    out = r["output"]
    assert out["pipefail"] is True
    assert r["success"] is False and out["exit_code"] == 3 and r["error"] == "Command failed (exit code 3)"
    assert "error: boom" in _lines(r)


def test_a_timed_out_command_is_a_failed_tool_result_and_the_session_survives():
    handler = _handler()
    run = RunState.new(workflow_id="wf", entry_node="n", session_id="s1", vars={})

    r = _run_effect(handler, run, _shell_effect("echo started; sleep 30", extra_args={"timeout": 1}))

    assert r["success"] is False
    assert r["error"].startswith("Command timed out after 1s")
    out = r["output"]
    assert out["timed_out"] is True and out["success"] is False and out["error"] == r["error"]
    assert out["exit_code"] is None and out["return_code"] is None and out["session_ended"] is False
    lines = _lines(r)
    assert any(line.startswith("[timed out") for line in lines) and "started" in lines  # the output so far is kept

    # The next call interrupts what is still running and runs in the SAME session.
    nxt = _run_effect(handler, run, _shell_effect("echo after-timeout", call_id="c2"))
    assert nxt["success"] is True and "after-timeout" in _lines(nxt)
    assert not any("new shell session" in line for line in _lines(nxt))


def test_a_long_failing_output_stays_inline_with_its_head_and_its_end(monkeypatch):
    """AbstractCore bounds the text (head and latest output); the runtime's offload of large tool
    outputs (256 KB by default) therefore never replaces `rendered` by an attachment reference."""
    monkeypatch.delenv("ABSTRACTRUNTIME_MAX_INLINE_BYTES", raising=False)
    store = InMemoryArtifactStore()
    handler = make_tool_calls_handler(tools=_executor(), artifact_store=store)
    run = RunState.new(workflow_id="wf", entry_node="n", session_id="s1", vars={})

    r = _run_effect(handler, run, _shell_effect("seq 1 40000; echo THE-END; false"))

    out = r["output"]
    assert r["success"] is False and out["exit_code"] == 1
    assert out["output_truncated"] is True
    lines = _lines(r)
    assert "1" in lines and "2" in lines  # the head
    assert "40000" in lines and "THE-END" in lines  # the end, where the failure is explained
    assert "20000" not in lines  # the middle is what was left out
    assert lines[-1].endswith("Command failed (exit code 1)")
    assert len(json.dumps(out, ensure_ascii=False).encode("utf-8")) < 256 * 1024  # under the inline bound
    assert "output_offloaded_artifact_ids" not in r and store.list_all() == []


# ---------------------------------------------------------------------------
# One presenter (`rendering.tool_results`): what a real `shell_exec` result reads as, everywhere
# ---------------------------------------------------------------------------

_FAILING = "echo building; echo 'error[E0425]: not found' >&2; (exit 3)"
_SUCCEEDING = "printf 'alpha\\nbeta\\n'"


def _real_results() -> tuple:
    """(failed, succeeded): two real `shell_exec` results through the TOOL_CALLS handler."""
    handler = _handler()
    run = RunState.new(workflow_id="wf", entry_node="n", session_id="s1", vars={})
    failed = _run_effect(handler, run, _shell_effect(_FAILING, call_id="c1"))
    ok = _run_effect(handler, run, _shell_effect(_SUCCEEDING, call_id="c2"))
    assert failed["success"] is False and ok["success"] is True
    return failed, ok


def _assert_failed_text(text: str) -> None:
    lines = text.splitlines()
    assert "exit_code: 3" in lines and "building" in lines and "error[E0425]: not found" in lines
    assert lines[-1].endswith("Command failed (exit code 3)")
    assert '"rendered"' not in text and "\\n" not in text  # the text itself, not a dump with it escaped inside


def _assert_ok_text(text: str) -> None:
    lines = text.splitlines()
    assert "exit_code: 0" in lines and "alpha" in lines and "beta" in lines
    assert '"rendered"' not in text and "\\n" not in text


def test_mcp_worker_sends_what_the_command_printed():
    state = McpWorkerState(tools=[], executor=_executor())

    def call(command: str) -> Dict[str, Any]:
        response = handle_mcp_request(
            req={"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                 "params": {"name": "shell_exec", "arguments": {"command": command}}},
            state=state,
        )
        return response["result"]

    try:
        failed, ok = call(_FAILING), call(_SUCCEEDING)
    finally:
        shell_close()
    assert failed["isError"] is True
    _assert_failed_text(failed["content"][0]["text"])
    assert failed["structuredContent"]["exit_code"] == 3 and failed["structuredContent"]["success"] is False
    assert ok["isError"] is False
    _assert_ok_text(ok["content"][0]["text"])
    assert ok["structuredContent"]["exit_code"] == 0 and ok["structuredContent"]["command"] == _SUCCEEDING


def test_format_tool_results_shows_what_the_command_printed():
    from abstractruntime.visualflow_compiler.visual.builtins import data_format_tool_results

    failed, ok = _real_results()

    failed_head, _, failed_text = data_format_tool_results({"tool_results": [failed]}).partition(" : ")
    assert failed_head.endswith("[FAILURE]")
    _assert_failed_text(failed_text)
    ok_head, _, ok_text = data_format_tool_results({"tool_results": [ok]}).partition(" : ")
    assert ok_head.endswith("[SUCCESS]")
    _assert_ok_text(ok_text)


def test_agent_node_transcript_shows_what_the_command_printed():
    """What the model reads on its next turn: the command's text, not a JSON dump of the result's fields."""
    from abstractruntime.visualflow_compiler.compiler import compile_visualflow

    failed, ok = _real_results()
    spec = compile_visualflow({"id": "t", "name": "t", "entryNode": "node-agent", "edges": [],
                               "nodes": [{"id": "node-agent", "type": "agent", "data": {"agentConfig": {}}}]})
    run = RunState.new(workflow_id=spec.workflow_id, entry_node="node-agent", vars={"context": {}})
    run.vars["_temp"] = {"agent": {"node-agent": {
        "phase": "subworkflow",
        "resolved_inputs": {"task": "Build it.", "context": {}, "provider": "lmstudio", "model": "dummy",
                            "include_context": True, "tools": ["shell_exec"]},
        "sub": {"sub_run_id": "sub-1", "output": {"answer": "Done.", "iterations": 2}, "node_traces": {"act": {"steps": [{
            "ts": "2026-01-13T00:00:00+00:00", "node_id": "act", "status": "completed",
            "effect": {"type": "tool_calls", "payload": {"tool_calls": [
                {"name": "shell_exec", "arguments": {"command": _FAILING}, "call_id": "c1"},
                {"name": "shell_exec", "arguments": {"command": _SUCCEEDING}, "call_id": "c2"}]}},
            "result": {"results": [failed, ok]},
        }]}}},
    }}}

    spec.nodes["node-agent"](run, None)

    observations = [m["content"] for m in run.vars["context"]["messages"]
                    if (m.get("metadata") or {}).get("kind") == "tool_observation"]
    assert len(observations) == 2
    assert observations[0].startswith("[shell_exec]: Error: args=")
    _assert_failed_text(observations[0].partition("\n")[2])  # after the args line
    assert observations[1].startswith("[shell_exec]: args=")
    _assert_ok_text(observations[1].partition("\n")[2])


def _call_tool_flow(command: str) -> Dict[str, Any]:
    return {
        "id": "call-shell", "name": "call-shell", "entryNode": "node-1",
        "nodes": [
            {"id": "node-1", "type": "on_flow_start",
             "data": {"inputs": [], "outputs": [{"id": "exec-out", "label": "", "type": "execution"}]}},
            {"id": "node-2", "type": "call_tool", "data": {
                "inputs": [{"id": "exec-in", "label": "", "type": "execution"},
                           {"id": "tool_call", "label": "tool_call", "type": "object"},
                           {"id": "allowed_tools", "label": "allowed_tools", "type": "array"}],
                "outputs": [{"id": "exec-out", "label": "", "type": "execution"},
                            {"id": "result", "label": "result", "type": "any"},
                            {"id": "success", "label": "success", "type": "boolean"}],
                "pinDefaults": {"tool_call": {"name": "shell_exec", "arguments": {"command": command}, "call_id": "c1"},
                                "allowed_tools": ["shell_exec"]}}},
            {"id": "node-3", "type": "on_flow_end", "data": {
                "inputs": [{"id": "exec-in", "label": "", "type": "execution"},
                           {"id": "tool_result", "label": "tool_result", "type": "any"},
                           {"id": "tool_success", "label": "tool_success", "type": "boolean"}],
                "outputs": []}},
        ],
        "edges": [
            {"id": "e1", "source": "node-1", "target": "node-2", "sourceHandle": "exec-out", "targetHandle": "exec-in"},
            {"id": "e2", "source": "node-2", "target": "node-3", "sourceHandle": "exec-out", "targetHandle": "exec-in"},
            {"id": "e3", "source": "node-2", "target": "node-3", "sourceHandle": "result", "targetHandle": "tool_result"},
            {"id": "e4", "source": "node-2", "target": "node-3", "sourceHandle": "success", "targetHandle": "tool_success"},
        ],
    }


def test_call_tool_node_result_is_what_the_command_printed():
    from abstractruntime.visualflow_compiler import compile_visualflow

    def run_flow(command: str) -> Dict[str, Any]:
        runtime = _runtime_with_shell()
        spec = compile_visualflow(_call_tool_flow(command))
        state = runtime.tick(workflow=spec, run_id=runtime.start(workflow=spec, vars={}))
        assert state.status == RunStatus.COMPLETED
        return state.output

    failed = run_flow(_FAILING)
    assert failed["tool_success"] is False and isinstance(failed["tool_result"], str)
    _assert_failed_text(failed["tool_result"])

    ok = run_flow(_SUCCEEDING)  # a success keeps the tool's object, as before
    assert ok["tool_success"] is True and ok["tool_result"]["exit_code"] == 0
    _assert_ok_text(ok["tool_result"]["rendered"])


def test_agent_trace_report_shows_what_the_command_printed():
    from abstractruntime.rendering import render_agent_trace_markdown

    failed, ok = _real_results()
    report = render_agent_trace_markdown({"sub_run_id": "sub-1", "workflow_id": "wf-1", "node_traces": {"act": {
        "node_id": "act", "updated_at": "2026-01-01T00:00:01Z", "steps": [{
            "ts": "2026-01-01T00:00:01Z", "node_id": "act", "status": "completed",
            "effect": {"type": "tool_calls", "result_key": "_temp.tools", "payload": {"tool_calls": [
                {"name": "shell_exec", "arguments": {"command": "build"}, "call_id": "c1"},
                {"name": "shell_exec", "arguments": {"command": "print"}, "call_id": "c2"}]}},
            "result": {"mode": "executed", "results": [failed, ok]},
        }]}}})

    assert "- **success**: false" in report and "- **error**: Command failed (exit code 3)" in report
    assert failed["output"]["rendered"].strip() in report and ok["output"]["rendered"].strip() in report
    assert '"rendered"' not in report


# ---------------------------------------------------------------------------
# Approval gating
# ---------------------------------------------------------------------------

def test_shell_tools_require_approval_by_default():
    assert {"shell_exec", "shell_write_stdin", "shell_close"} <= _DEFAULT_REQUIRE_APPROVAL
    tools = ApprovalToolExecutor(delegate=_executor(), policy=ToolApprovalPolicy())
    out = tools.execute(tool_calls=[{"name": "shell_exec", "arguments": {"command": "echo hi"}, "call_id": "c1"}])
    assert out.get("mode") == "approval_required"


def test_approval_resume_executes_shell_with_stamped_namespace():
    """Full wait/resume path: the approved-resume executes with the namespace stamped at plan time."""
    tools = ApprovalToolExecutor(delegate=_executor(), policy=ToolApprovalPolicy())
    runtime = Runtime(
        run_store=InMemoryRunStore(),
        ledger_store=InMemoryLedgerStore(),
        effect_handlers={EffectType.TOOL_CALLS: make_tool_calls_handler(tools=tools)},
    )
    runtime.set_tool_executor_for_resume(tools)
    register_shell_session_teardown(runtime)

    def tools_node(run, ctx) -> StepPlan:
        del ctx
        return StepPlan(
            node_id="tools",
            effect=Effect(
                type=EffectType.TOOL_CALLS,
                payload={"tool_calls": [{"name": "shell_exec", "arguments": {"command": "echo approved-run"}, "call_id": "c1"}]},
                result_key="tool_results",
            ),
            next_node="wait_forever",
        )

    def wait_forever(run, ctx) -> StepPlan:
        del ctx
        return StepPlan(
            node_id="wait_forever",
            effect=Effect(type=EffectType.WAIT_EVENT, payload={"wait_key": "park"}),
            next_node="wait_forever",
        )

    workflow = WorkflowSpec(workflow_id="shell_approval_test", entry_node="tools", nodes={"tools": tools_node, "wait_forever": wait_forever})

    run_id = runtime.start(workflow=workflow)
    state = runtime.tick(workflow=workflow, run_id=run_id)
    assert state.status == RunStatus.WAITING
    assert state.waiting is not None and state.waiting.details.get("mode") == "approval_required"

    # The stored wait carries the stamped namespace (not model-controllable).
    stored_calls = state.waiting.details.get("tool_calls")
    assert stored_calls and stored_calls[0]["arguments"]["_registry_namespace"] == run_id

    resumed = runtime.resume(workflow=workflow, run_id=run_id, wait_key=state.waiting.wait_key, payload={"approved": True}, max_steps=5)
    tool_results = resumed.vars.get("tool_results")
    results = tool_results.get("results") if isinstance(tool_results, dict) else None
    assert results and results[0]["success"] is True and results[0]["output"]["exit_code"] == 0
    assert "approved-run" in _lines(results[0])
    # Session exists under the run's namespace while the run is alive (parked, not terminal).
    assert get_shell_session_registry().get(namespaced_session_id(run_id, "main")) is not None

    # Cancel (terminal transition) tears the session down.
    runtime.cancel_run(run_id, reason="test cleanup")
    assert get_shell_session_registry().get(namespaced_session_id(run_id, "main")) is None


# ---------------------------------------------------------------------------
# Terminal teardown (completed + cancelled)
# ---------------------------------------------------------------------------

def _runtime_with_shell() -> Runtime:
    tools = _executor()
    runtime = Runtime(
        run_store=InMemoryRunStore(),
        ledger_store=InMemoryLedgerStore(),
        effect_handlers={EffectType.TOOL_CALLS: make_tool_calls_handler(tools=tools)},
    )
    runtime.set_tool_executor_for_resume(tools)
    register_shell_session_teardown(runtime)
    return runtime


def test_completed_run_closes_its_sessions():
    runtime = _runtime_with_shell()

    def tools_node(run, ctx) -> StepPlan:
        del ctx
        return StepPlan(
            node_id="tools",
            effect=Effect(
                type=EffectType.TOOL_CALLS,
                payload={"tool_calls": [{"name": "shell_exec", "arguments": {"command": "sleep 300 & echo started"}, "call_id": "c1"}]},
                result_key="tool_results",
            ),
            next_node="done",
        )

    def done_node(run, ctx) -> StepPlan:
        del ctx
        return StepPlan(node_id="done", complete_output={"ok": True})

    workflow = WorkflowSpec(workflow_id="shell_teardown_test", entry_node="tools", nodes={"tools": tools_node, "done": done_node})
    run_id = runtime.start(workflow=workflow)

    state = runtime.tick(workflow=workflow, run_id=run_id, max_steps=5)
    assert state.status == RunStatus.COMPLETED
    # Terminal seam closed the namespace (background `sleep` reaped by killpg).
    assert get_shell_session_registry().get(namespaced_session_id(run_id, "main")) is None


# ---------------------------------------------------------------------------
# Opt-in exposure + schema honesty + non-durability notice
# ---------------------------------------------------------------------------

def test_shell_tools_absent_from_default_toolsets(monkeypatch):
    monkeypatch.delenv("ABSTRACT_ENABLE_SHELL_TOOLS", raising=False)
    from abstractruntime.integrations.abstractcore.default_tools import get_default_toolsets

    toolsets = get_default_toolsets()
    assert "shell" not in toolsets
    names = {t.__name__ for spec in toolsets.values() for t in spec["tools"]}
    assert "shell_exec" not in names


def test_shell_tools_env_opt_in(monkeypatch):
    monkeypatch.setenv("ABSTRACT_ENABLE_SHELL_TOOLS", "1")
    from abstractruntime.integrations.abstractcore.default_tools import build_default_tool_map, get_default_toolsets

    toolsets = get_default_toolsets()
    assert "shell" in toolsets
    tool_map = build_default_tool_map()
    assert {"shell_exec", "shell_write_stdin", "shell_close"} <= set(tool_map)


def test_schema_wording_is_honest_and_namespace_hidden():
    d = shell_exec._tool_definition
    text = f"{d.description} {d.when_to_use or ''}".lower()
    # Round 12: the session IS sandboxed to the run's workspaces now; the schema says so.
    assert "sandboxed under a workspace policy" in text and "not a sandbox" not in text
    assert "not durable" in text
    assert "persist" in text
    assert "_registry_namespace" not in d.parameters  # trust-boundary arg hidden from the model
    assert "_sandbox" not in d.parameters  # the sandbox stamp too
    assert "_registry_namespace" not in shell_write_stdin._tool_definition.parameters
    assert "_registry_namespace" not in shell_close._tool_definition.parameters


def test_write_stdin_without_session_gives_actionable_error():
    out = shell_write_stdin(input="hello", session_id="ghost", _registry_namespace="nowhere")
    assert out["success"] is False and out["session_id"] == "ghost"
    assert out["error"].startswith("no active shell session 'ghost'") and "shell_exec" in out["error"]
    assert out["rendered"] == f"Error: {out['error']}"


def test_write_stdin_without_session_is_a_failed_tool_result():
    r = _run_effect(_handler(), RunState.new(workflow_id="wf", entry_node="n", session_id="s1", vars={}), Effect(
        type=EffectType.TOOL_CALLS,
        payload={"tool_calls": [{"name": "shell_write_stdin", "arguments": {"input": "hello", "session_id": "ghost"}, "call_id": "c1"}]},
    ))
    assert r["success"] is False and r["error"].startswith("no active shell session 'ghost'")
    assert r["output"]["error"] == r["error"] and r["output"]["session_id"] == "ghost"


def test_write_stdin_feeds_interactive_process():
    ns = "test-ns-stdin"
    try:
        first = shell_exec(command="cat", timeout=2, _registry_namespace=ns)
        # cat waits on the tty: honest timeout, session survives
        assert first["timed_out"] is True and first["success"] is False and first["session_ended"] is False
        assert first["exit_code"] is None and first["error"].startswith("Command timed out after 2s")
        echoed = shell_write_stdin(input="marco-polo", read_timeout=3, _registry_namespace=ns)
        assert echoed["success"] is True and echoed["error"] is None and echoed["session_ended"] is False
        assert echoed["exit_code"] is None  # an interactive read has no exit code
        assert "marco-polo" in echoed["rendered"].splitlines()
    finally:
        shell_close(_registry_namespace=ns)


def test_shell_close_reports_state():
    ns = "test-ns-close"
    assert shell_exec(command="echo hi", _registry_namespace=ns)["success"] is True
    assert "closed" in shell_close(_registry_namespace=ns)
    assert "nothing to close" in shell_close(_registry_namespace=ns)
