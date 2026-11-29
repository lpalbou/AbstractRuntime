"""Two runs of ONE compiled workflow ticking at the same moment keep their own data.

A compiled flow is one object for every run of its workflow, and a host ticks different runs of one
workflow on several threads (the gateway runner: four). The runtime locks per run only. So what a
run works out on the data wires lives with the run, never on the compiled flow:

- its node outputs and its variables as pure nodes read them (another run executing a node while
  this one resolves its inputs used to replace both: a run completed with the other run's data);
- the pure nodes it is resolving (two runs resolving the same pure node used to be reported as
  "Data edge cycle detected");
- the output record of a node that failed (a failing node used to report the record that node made
  the last time it executed, in whatever run);
- the permission mode in a Code node's execution record.

A run's data is handed to the node functions as an argument (`RunData`, held by the run's in-memory
`RunState`): there is no "current run" anywhere to look up. And what belongs to the compiled workflow
(a literal node's value, a value configured on a node) reaches a run as a copy.

The interleavings are forced with events, never with sleeps: a waiting time below is only how long
a broken build is given before the test fails, no assertion depends on how long anything took.
"""

from __future__ import annotations

import copy
import dataclasses
import gc
import sys
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor

import pytest

from abstractruntime.core.models import EffectType, RunState
from abstractruntime.core.runtime import EffectOutcome, Runtime
from abstractruntime.storage.in_memory import InMemoryLedgerStore, InMemoryRunStore
from abstractruntime.visualflow_compiler.compiler import _sync_effect_results_to_node_outputs, compile_flow
from abstractruntime.visualflow_compiler.visual import builtins as visual_builtins
from abstractruntime.visualflow_compiler.visual import executor as visual_executor
from abstractruntime.visualflow_compiler.visual.executor import visual_to_flow
from abstractruntime.visualflow_compiler.visual.models import load_visualflow_json

pytestmark = pytest.mark.basic

X = {"id": "exec-in", "type": "execution"}
O = {"id": "exec-out", "type": "execution"}
PATIENCE = 30  # seconds a blocked step is given before a broken build fails the test


def _edge(s, sh, t, th):
    return {"source": s, "sourceHandle": sh, "target": t, "targetHandle": th}


def _node(nid, ntype, inputs=(), outputs=(), **data):
    return {"id": nid, "type": ntype, "data": {"nodeType": ntype, "inputs": list(inputs), "outputs": list(outputs), **data}}


def _pin(name, kind="string"):
    return {"id": name, "label": name, "type": kind}


def _compile(flow_id, nodes, edges):
    vf = load_visualflow_json({"id": flow_id, "name": flow_id, "entryNode": "start", "nodes": nodes, "edges": edges})
    return compile_flow(visual_to_flow(vf))


def _runtime():
    return Runtime(run_store=InMemoryRunStore(), ledger_store=InMemoryLedgerStore())


class _Gate:
    """Where a test stops one run in the middle of a step, lets another run act, and releases it."""

    def __init__(self) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()

    def block(self) -> None:
        self.entered.set()
        assert self.release.wait(PATIENCE), "the test never released the gate"


# ---- node outputs, run variables, the false cycle ---------------------------------------------
#
#   start -> A -> C -> end
#
# A (executed) remembers which run it ran for. C (executed) reads, in this order: P (a pure node,
# where the test stops run ONE), then A's output, then the run variable `tag` through Get Variable.


def _gated_flow(monkeypatch, gates):
    real_uppercase = visual_builtins.BUILTIN_HANDLERS["uppercase"]

    def gated_uppercase(inputs):
        gate = gates.get(inputs.get("text"))
        if gate is not None:
            gate.block()
        return real_uppercase(inputs)

    monkeypatch.setitem(visual_builtins.BUILTIN_HANDLERS, "uppercase", gated_uppercase)
    nodes = [
        _node("start", "on_flow_start", outputs=[O, _pin("tag")]),
        _node("A", "code", inputs=[X, _pin("tag")], outputs=[O, _pin("output", "object")], codeBody="return {'v': tag}"),
        _node("P", "uppercase", inputs=[_pin("text")], outputs=[_pin("result")]),
        _node("G", "get_var", inputs=[_pin("name")], outputs=[_pin("value", "any")], pinDefaults={"name": "tag"}),
        _node(
            "C",
            "code",
            inputs=[X, _pin("upper"), _pin("v"), _pin("own")],
            outputs=[O, _pin("output", "object")],
            codeBody="return {'seen': v, 'var': own, 'upper': upper}",
        ),
        _node("end", "on_flow_end", inputs=[X, _pin("seen"), _pin("var"), _pin("upper")]),
    ]
    edges = [
        _edge("start", "exec-out", "A", "exec-in"),
        _edge("A", "exec-out", "C", "exec-in"),
        _edge("C", "exec-out", "end", "exec-in"),
        _edge("start", "tag", "A", "tag"),
        _edge("start", "tag", "P", "text"),
        _edge("P", "result", "C", "upper"),
        _edge("A", "v", "C", "v"),
        _edge("G", "value", "C", "own"),
        _edge("C", "seen", "end", "seen"),
        _edge("C", "var", "end", "var"),
        _edge("C", "upper", "end", "upper"),
    ]
    return _compile("two-runs", nodes, edges)


def _own(tag):
    return {"seen": tag, "var": tag, "upper": tag.upper(), "success": True}


def test_a_run_keeps_its_node_outputs_and_variables_while_another_run_executes(monkeypatch):
    gates = {"one": _Gate()}
    wf = _gated_flow(monkeypatch, gates)
    rt = _runtime()
    one = rt.start(workflow=wf, vars={"tag": "one"})
    two = rt.start(workflow=wf, vars={"tag": "two"})

    with ThreadPoolExecutor(1) as pool:
        ticking = pool.submit(rt.tick, workflow=wf, run_id=one, max_steps=50)
        try:
            # Run ONE is inside C, resolving its first input (P).
            assert gates["one"].entered.wait(PATIENCE)
            # Run TWO executes `start` and `A` on this thread, then stops.
            state = rt.tick(workflow=wf, run_id=two, max_steps=2)
            assert state.status.value == "running" and state.current_node == "C"
        finally:
            gates["one"].release.set()
        # ONE goes on with C's other inputs: A's output and the variable must be its own.
        finished = ticking.result(PATIENCE)

    assert finished.status.value == "completed", finished.error
    assert finished.output == _own("one")
    state = rt.tick(workflow=wf, run_id=two, max_steps=50)
    assert state.status.value == "completed", state.error
    assert state.output == _own("two")


def test_two_runs_resolving_the_same_pure_node_is_not_a_data_edge_cycle(monkeypatch):
    gates = {"one": _Gate()}
    wf = _gated_flow(monkeypatch, gates)
    rt = _runtime()
    one = rt.start(workflow=wf, vars={"tag": "one"})
    two = rt.start(workflow=wf, vars={"tag": "two"})

    with ThreadPoolExecutor(1) as pool:
        ticking = pool.submit(rt.tick, workflow=wf, run_id=one, max_steps=50)
        try:
            # Run ONE is in the middle of evaluating P.
            assert gates["one"].entered.wait(PATIENCE)
            # Run TWO evaluates the same P for itself, to the end of the run.
            state = rt.tick(workflow=wf, run_id=two, max_steps=50)
        finally:
            gates["one"].release.set()
        finished = ticking.result(PATIENCE)

    assert state.status.value == "completed", state.error
    assert "error" not in state.output, state.output  # was: "Data edge cycle detected at 'P'"
    assert state.output == _own("two")
    assert finished.status.value == "completed", finished.error
    assert finished.output == _own("one")


# ---- four threads, no forced order -------------------------------------------------------------


@pytest.fixture
def frequent_thread_switches():
    """Threads take turns after a few bytecodes instead of 5 ms, so runs interleave inside a step."""
    previous = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        yield
    finally:
        sys.setswitchinterval(previous)


def test_many_runs_of_one_workflow_on_four_threads_each_see_their_own_data(frequent_thread_switches):
    # The same shape with a chain of pure nodes between C's first input and its others, and no gate.
    chain = 12
    nodes = [
        _node("start", "on_flow_start", outputs=[O, _pin("tag")]),
        _node("A", "code", inputs=[X, _pin("tag")], outputs=[O, _pin("output", "object")], codeBody="return {'v': tag}"),
        _node("G", "get_var", inputs=[_pin("name")], outputs=[_pin("value", "any")], pinDefaults={"name": "tag"}),
        _node(
            "C",
            "code",
            inputs=[X, _pin("upper"), _pin("v"), _pin("own")],
            outputs=[O, _pin("output", "object")],
            codeBody="return {'seen': v, 'var': own, 'upper': upper}",
        ),
        _node("end", "on_flow_end", inputs=[X, _pin("seen"), _pin("var"), _pin("upper")]),
    ]
    edges = [
        _edge("start", "exec-out", "A", "exec-in"),
        _edge("A", "exec-out", "C", "exec-in"),
        _edge("C", "exec-out", "end", "exec-in"),
        _edge("start", "tag", "A", "tag"),
    ]
    source = ("start", "tag")
    for i in range(chain):
        pure = f"P{i}"
        nodes.append(_node(pure, "uppercase" if i % 2 == 0 else "lowercase", inputs=[_pin("text")], outputs=[_pin("result")]))
        edges.append(_edge(source[0], source[1], pure, "text"))
        source = (pure, "result")
    edges += [
        _edge(source[0], source[1], "C", "upper"),
        _edge("A", "v", "C", "v"),
        _edge("G", "value", "C", "own"),
        _edge("C", "seen", "end", "seen"),
        _edge("C", "var", "end", "var"),
        _edge("C", "upper", "end", "upper"),
    ]
    wf = _compile("many-runs", nodes, edges)
    rt = _runtime()
    tags = [f"t{i}" for i in range(240)]
    runs = [(rt.start(workflow=wf, vars={"tag": tag}), tag) for tag in tags]

    def tick(pair):
        run_id, tag = pair
        state = rt.tick(workflow=wf, run_id=run_id, max_steps=50)
        return tag, state.status.value, state.output

    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(tick, runs))

    # The chain ends on a lowercase node (12 nodes, the last one odd).
    wrong = [(tag, status, output) for tag, status, output in results if status != "completed" or output != {"seen": tag, "var": tag, "upper": tag.lower(), "success": True}]
    assert wrong == [], f"{len(wrong)} of {len(results)} runs did not end with their own data; first: {wrong[0]}"


# ---- the output record of a failed node ---------------------------------------------------------


def test_a_failing_node_reports_its_failure_not_what_that_node_did_in_an_earlier_run():
    # X executes after its input P is resolved; P refuses the run tagged "bad".
    nodes = [
        _node("start", "on_flow_start", outputs=[O, _pin("tag")]),
        _node(
            "P",
            "code",
            inputs=[_pin("tag")],
            outputs=[_pin("output", "any")],
            codeBody="if tag == 'bad':\n    raise ValueError('refused')\nreturn tag",
        ),
        _node("X", "code", inputs=[X, _pin("checked")], outputs=[O, _pin("output", "object")], codeBody="return {'v': checked}"),
        _node("end", "on_flow_end", inputs=[X, _pin("v")]),
    ]
    edges = [
        _edge("start", "exec-out", "X", "exec-in"),
        _edge("X", "exec-out", "end", "exec-in"),
        _edge("start", "tag", "P", "tag"),
        _edge("P", "output", "X", "checked"),
        _edge("X", "v", "end", "v"),
    ]
    wf = _compile("failing-node", nodes, edges)
    rt = _runtime()

    good = rt.tick(workflow=wf, run_id=rt.start(workflow=wf, vars={"tag": "good"}), max_steps=50)
    assert good.status.value == "completed" and good.output == {"v": "good", "success": True}

    bad = rt.tick(workflow=wf, run_id=rt.start(workflow=wf, vars={"tag": "bad"}), max_steps=50)
    assert bad.status.value == "completed", bad.error
    # Was: {"v": "good", "success": True, "output": {"v": "good"}, ..., "error": "...refused"}.
    assert bad.output.get("success") is False, bad.output
    assert "refused" in bad.output.get("error", ""), bad.output
    assert bad.output.get("node") == "X"
    assert "good" not in repr(bad.output), bad.output


# ---- the permission mode in a Code node's execution record --------------------------------------


def test_a_code_execution_record_carries_the_permissions_of_its_own_run(monkeypatch):
    # The Code node's permission mode comes from a pin, so it differs between the two runs.
    monkeypatch.setenv("ABSTRACTRUNTIME_CODE_FULL_ACCESS", "1")
    gate = _Gate()
    real_create_code_handler = visual_executor.create_code_handler

    def gated_create_code_handler(code, function_name="transform", *, permissions="sandbox"):
        run_code = real_create_code_handler(code, function_name, permissions=permissions)

        def gated(payload):
            if payload.get("tag") == "one":
                gate.block()
            return run_code(payload)

        return gated

    monkeypatch.setattr(visual_executor, "create_code_handler", gated_create_code_handler)
    nodes = [
        _node("start", "on_flow_start", outputs=[O, _pin("tag"), _pin("permissions")]),
        _node("X", "code", inputs=[X, _pin("tag"), _pin("permissions")], outputs=[O, _pin("output", "object")], codeBody="return {'v': tag}"),
        _node("end", "on_flow_end", inputs=[X, _pin("v")]),
    ]
    edges = [
        _edge("start", "exec-out", "X", "exec-in"),
        _edge("X", "exec-out", "end", "exec-in"),
        _edge("start", "tag", "X", "tag"),
        _edge("start", "permissions", "X", "permissions"),
        _edge("X", "v", "end", "v"),
    ]
    wf = _compile("code-permissions", nodes, edges)
    rt = _runtime()
    one = rt.start(workflow=wf, vars={"tag": "one", "permissions": "full_access"})
    two = rt.start(workflow=wf, vars={"tag": "two", "permissions": "sandbox"})

    with ThreadPoolExecutor(1) as pool:
        ticking = pool.submit(rt.tick, workflow=wf, run_id=one, max_steps=50)
        try:
            # Run ONE is inside X's code, with full access.
            assert gate.entered.wait(PATIENCE)
            # Run TWO executes the same X in the sandbox.
            state = rt.tick(workflow=wf, run_id=two, max_steps=50)
        finally:
            gate.release.set()
        finished = ticking.result(PATIENCE)

    assert state.status.value == "completed" and state.output == {"v": "two", "success": True}
    assert finished.status.value == "completed" and finished.output == {"v": "one", "success": True}

    def recorded_permissions(run_state):
        return run_state.vars["_temp"]["node_outputs"]["X"]["execution"]["permissions"]

    assert recorded_permissions(state) == "sandbox"
    assert recorded_permissions(finished) == "full_access"


def test_a_code_node_that_raises_saves_the_record_of_that_failure():
    # X itself raises for the run tagged "bad" (the test above is about a failure before X ran).
    nodes = [
        _node("start", "on_flow_start", outputs=[O, _pin("tag")]),
        _node(
            "X",
            "code",
            inputs=[X, _pin("tag")],
            outputs=[O, _pin("output", "object")],
            codeBody="if tag == 'bad':\n    raise ValueError('refused')\nreturn {'v': tag}",
        ),
        _node("end", "on_flow_end", inputs=[X, _pin("v")]),
    ]
    edges = [
        _edge("start", "exec-out", "X", "exec-in"),
        _edge("X", "exec-out", "end", "exec-in"),
        _edge("start", "tag", "X", "tag"),
        _edge("X", "v", "end", "v"),
    ]
    wf = _compile("code-own-failure", nodes, edges)
    rt = _runtime()
    good = rt.tick(workflow=wf, run_id=rt.start(workflow=wf, vars={"tag": "good"}), max_steps=50)
    assert good.status.value == "completed" and good.output == {"v": "good", "success": True}

    bad = rt.tick(workflow=wf, run_id=rt.start(workflow=wf, vars={"tag": "bad"}), max_steps=50)
    assert bad.status.value == "completed", bad.error
    saved = bad.vars["_temp"]["node_outputs"]["X"]
    # The Code node's own record of the failure: no result, its error, how it executed.
    assert saved["success"] is False and saved["output"] is None and saved["result"] is None
    assert "refused" in saved["error"]
    assert saved["execution"]["permissions"] == "sandbox"
    assert "good" not in repr(saved)
    assert bad.output["success"] is False and "refused" in bad.output["error"] and "execution" in bad.output


# ---- the Agent node comes back without resolving its inputs again ----------------------------


def test_an_agent_answer_lands_in_its_own_run_when_another_run_was_synced_in_between():
    vf = load_visualflow_json(
        {
            "id": "agent-resume",
            "name": "agent-resume",
            "entryNode": "node-agent",
            "nodes": [{"id": "node-agent", "type": "agent", "data": {"nodeType": "agent", "agentConfig": {}}}],
            "edges": [],
        }
    )
    flow = visual_to_flow(vf)
    agent_node = compile_flow(flow).nodes["node-agent"]

    def run_with(answer=None):
        run = RunState.new(workflow_id=flow.flow_id, entry_node="node-agent", vars={"context": {}})
        if answer is not None:
            # The node already started its subworkflow, which has answered: the next call ends the node.
            run.vars["_temp"] = {
                "agent": {
                    "node-agent": {
                        "phase": "subworkflow",
                        "resolved_inputs": {"task": "t", "context": {}, "provider": "p", "model": "m", "include_context": False, "tools": []},
                        "sub": {"sub_run_id": "sub-a", "output": {"answer": answer, "iterations": 1}, "node_traces": {}},
                    }
                }
            }
        return run

    a, b = run_with("answer of A"), run_with()
    _sync_effect_results_to_node_outputs(b, flow)  # run B is the last run whose data was synced
    agent_node(a, None)  # then run A's Agent node comes back with its answer

    assert flow.run_data(a).node_outputs["node-agent"]["response"] == "answer of A"
    assert "node-agent" not in flow.run_data(b).node_outputs
    assert a.vars["_last_output"]["response"] == "answer of A"


# ---- one step per tick, on a store that loads a new RunState every time ----------------------


class _ReloadingRunStore(InMemoryRunStore):
    """Hands a NEW `RunState` object at every load, like a store that reads the run from disk."""

    def load(self, run_id):
        run = super().load(run_id)
        return dataclasses.replace(run) if run is not None else None


def test_two_runs_ticked_one_step_at_a_time_on_a_reloading_store_keep_their_own_data():
    # start -> If(take) -true-> X -> J ; -false-> J.  J reads X's output: a run that skipped X has none.
    nodes = [
        _node("start", "on_flow_start", outputs=[O, _pin("tag"), _pin("take", "boolean")]),
        _node("if", "if", inputs=[X, _pin("condition", "boolean")], outputs=[{"id": "true", "type": "execution"}, {"id": "false", "type": "execution"}]),
        _node("X", "code", inputs=[X, _pin("tag")], outputs=[O, _pin("output", "object")], codeBody="return {'v': tag}"),
        _node("J", "code", inputs=[X, _pin("v"), _pin("tag")], outputs=[O, _pin("output", "object")], codeBody="return {'seen': v, 'tag': tag}"),
        _node("end", "on_flow_end", inputs=[X, _pin("seen"), _pin("tag")]),
    ]
    edges = [
        _edge("start", "exec-out", "if", "exec-in"),
        _edge("start", "take", "if", "condition"),
        _edge("if", "true", "X", "exec-in"),
        _edge("if", "false", "J", "exec-in"),
        _edge("X", "exec-out", "J", "exec-in"),
        _edge("J", "exec-out", "end", "exec-in"),
        _edge("start", "tag", "X", "tag"),
        _edge("X", "v", "J", "v"),
        _edge("start", "tag", "J", "tag"),
        _edge("J", "seen", "end", "seen"),
        _edge("J", "tag", "end", "tag"),
    ]
    wf = _compile("one-step-at-a-time", nodes, edges)
    rt = Runtime(run_store=_ReloadingRunStore(), ledger_store=InMemoryLedgerStore())
    took = rt.start(workflow=wf, vars={"tag": "a", "take": True})
    skipped = rt.start(workflow=wf, vars={"tag": "b", "take": False})

    states = {}
    for _ in range(40):
        for run_id in (took, skipped):
            states[run_id] = rt.tick(workflow=wf, run_id=run_id, max_steps=1)
        if all(state.status.value != "running" for state in states.values()):
            break

    assert states[took].status.value == "completed", states[took].error
    assert states[took].output == {"seen": "a", "tag": "a", "success": True}
    assert states[skipped].status.value == "completed", states[skipped].error
    # The run that never executed X does not see the output X left in the other run.
    assert states[skipped].output == {"seen": None, "tag": "b", "success": True}


# ---- what belongs to the compiled workflow reaches a run as a copy -----------------------------


def test_a_literal_is_the_same_for_every_run_whatever_a_run_did_to_its_value():
    # Literal JSON -> Set Variable `state` -> Set Variable `state.who` (changes the object in place).
    literal = {"count": 0, "who": None}
    nodes = [
        _node("start", "on_flow_start", outputs=[O, _pin("tag")]),
        {"id": "L", "type": "literal_json", "data": {"nodeType": "literal_json", "literalValue": copy.deepcopy(literal)}},
        _node("S1", "set_var", inputs=[X, _pin("name"), _pin("value", "any")], outputs=[O, _pin("value", "any")], pinDefaults={"name": "state"}),
        _node("S2", "set_var", inputs=[X, _pin("name"), _pin("value", "any")], outputs=[O, _pin("value", "any")], pinDefaults={"name": "state.who"}),
        _node("G", "get_var", inputs=[_pin("name")], outputs=[_pin("value", "any")], pinDefaults={"name": "state"}),
        _node("end", "on_flow_end", inputs=[X, _pin("state", "object")]),
    ]
    edges = [
        _edge("start", "exec-out", "S1", "exec-in"),
        _edge("S1", "exec-out", "S2", "exec-in"),
        _edge("S2", "exec-out", "end", "exec-in"),
        _edge("L", "value", "S1", "value"),
        _edge("start", "tag", "S2", "value"),
        _edge("G", "value", "end", "state"),
    ]
    vf = load_visualflow_json({"id": "literal", "name": "literal", "entryNode": "start", "nodes": nodes, "edges": edges})
    flow = visual_to_flow(vf)
    wf = compile_flow(flow)

    # Two runtimes ("two people") share the one compiled workflow.
    first_runtime, second_runtime = _runtime(), _runtime()
    alice = first_runtime.tick(workflow=wf, run_id=first_runtime.start(workflow=wf, vars={"tag": "alice"}), max_steps=20)
    assert alice.output == {"state": {"count": 0, "who": "alice"}, "success": True}
    bob = second_runtime.tick(workflow=wf, run_id=second_runtime.start(workflow=wf, vars={"tag": "bob"}), max_steps=20)

    assert bob.output == {"state": {"count": 0, "who": "bob"}, "success": True}
    # The compiled workflow's literal is what was authored, and the finished run kept its own result
    # (with the in-memory store its output is the very object the run built).
    assert flow._static_node_outputs["L"] == {"value": literal}
    assert alice.output == {"state": {"count": 0, "who": "alice"}, "success": True}
    assert alice.vars["state"] is not bob.vars["state"]


APPEND = "items.append(tag)\nreturn {'got': items}"
APPEND_IN_SCHEMA = "tags = items['properties']['score']['tags']\ntags.append(tag)\nreturn {'got': tags}"


LITERAL_ARRAY = {"id": "L", "type": "literal_array", "data": {"nodeType": "literal_array", "literalValue": ["fixed"]}}


def _changing_flow(source_node, source_pin, code_body, through_pure_node=False):
    # A Code node changes, in place, the list it is handed: it appends the run's tag.
    nodes = [
        _node("start", "on_flow_start", outputs=[O, _pin("tag")]),
        source_node,
        _node("U", "code", inputs=[X, _pin("items", "any"), _pin("tag")], outputs=[O, _pin("output", "object")], codeBody=code_body),
        _node("end", "on_flow_end", inputs=[X, _pin("got", "array")]),
    ]
    edges = [
        _edge("start", "exec-out", "U", "exec-in"),
        _edge("U", "exec-out", "end", "exec-in"),
        _edge("start", "tag", "U", "tag"),
        _edge("U", "got", "end", "got"),
    ]
    if through_pure_node:
        # The value passes through a pure node (Coalesce hands on its first input as it is).
        nodes.append(_node("C", "coalesce", inputs=[_pin("a", "any"), _pin("b", "any")], outputs=[_pin("result", "any")]))
        edges += [_edge(source_node["id"], source_pin, "C", "a"), _edge("C", "result", "U", "items")]
    else:
        edges.append(_edge(source_node["id"], source_pin, "U", "items"))
    return _compile("changing", nodes, edges)


@pytest.mark.parametrize(
    "source_node, source_pin, code_body, through_pure_node",
    [
        (LITERAL_ARRAY, "value", APPEND, False),
        (LITERAL_ARRAY, "value", APPEND, True),
        (
            {"id": "V", "type": "var_decl", "data": {"nodeType": "var_decl", "literalValue": {"name": "unset", "type": "array", "default": ["fixed"]}}},
            "value",
            APPEND,
            False,
        ),
        (
            _node(
                "E",
                "edit_json_schema",
                inputs=[_pin("schema", "object")],
                outputs=[_pin("schema", "object")],
                literalValue={"type": "object", "properties": {"score": {"type": "integer", "tags": ["fixed"]}}},
            ),
            "schema",
            APPEND_IN_SCHEMA,
            False,
        ),
    ],
    ids=["literal array", "literal array through a pure node", "variable declaration default", "schema configured on a node"],
)
def test_a_list_from_the_compiled_workflow_starts_the_same_in_every_run(source_node, source_pin, code_body, through_pure_node):
    wf = _changing_flow(source_node, source_pin, code_body, through_pure_node)
    rt = _runtime()
    outputs = [rt.tick(workflow=wf, run_id=rt.start(workflow=wf, vars={"tag": tag}), max_steps=20).output for tag in ("a", "b", "c")]
    assert outputs == [{"got": ["fixed", tag], "success": True} for tag in ("a", "b", "c")]


@pytest.mark.parametrize(
    "through_pure_node",
    [False, True],
    ids=["read by an executed node", "read by a pure node"],
)
def test_a_literal_is_copied_all_the_way_down(through_pure_node):
    literal = {"id": "L", "type": "literal_json", "data": {"nodeType": "literal_json", "literalValue": {"a": {"k": ["fixed"]}}}}
    wf = _changing_flow(literal, "value", "tags = items['a']['k']\ntags.append(tag)\nreturn {'got': tags}", through_pure_node)
    rt = _runtime()
    outputs = [rt.tick(workflow=wf, run_id=rt.start(workflow=wf, vars={"tag": tag}), max_steps=20).output for tag in ("a", "b")]
    assert outputs == [{"got": ["fixed", tag], "success": True} for tag in ("a", "b")]


def test_a_pin_default_read_by_a_pure_node_starts_the_same_in_every_run():
    # The list is the default of a pure node's own pin (no wire into it).
    pure = _node("D", "coalesce", inputs=[_pin("a", "any"), _pin("b", "any")], outputs=[_pin("result", "any")], pinDefaults={"a": ["fixed"]})
    wf = _changing_flow(pure, "result", APPEND)
    rt = _runtime()
    outputs = [rt.tick(workflow=wf, run_id=rt.start(workflow=wf, vars={"tag": tag}), max_steps=20).output for tag in ("a", "b")]
    assert outputs == [{"got": ["fixed", tag], "success": True} for tag in ("a", "b")]


# ---- a run's data belongs to one run on one compiled flow, for as long as the run is in memory ---


def _literal_then_code(literal_text):
    # start -> A -> C -> end; C reads a Literal String and A's output.
    nodes = [
        _node("start", "on_flow_start", outputs=[O, _pin("tag")]),
        {"id": "L", "type": "literal_string", "data": {"nodeType": "literal_string", "literalValue": literal_text}},
        _node("A", "code", inputs=[X, _pin("tag")], outputs=[O, _pin("output", "object")], codeBody="return {'v': tag}"),
        _node("C", "code", inputs=[X, _pin("lit"), _pin("v")], outputs=[O, _pin("output", "object")], codeBody="return {'lit': lit, 'seen': v}"),
        _node("end", "on_flow_end", inputs=[X, _pin("lit"), _pin("seen")]),
    ]
    edges = [
        _edge("start", "exec-out", "A", "exec-in"),
        _edge("A", "exec-out", "C", "exec-in"),
        _edge("C", "exec-out", "end", "exec-in"),
        _edge("start", "tag", "A", "tag"),
        _edge("L", "value", "C", "lit"),
        _edge("A", "v", "C", "v"),
        _edge("C", "lit", "end", "lit"),
        _edge("C", "seen", "end", "seen"),
    ]
    return _compile("recompiled", nodes, edges)


def test_a_run_in_flight_when_its_workflow_is_compiled_again_goes_on_with_the_new_one():
    before, after = _literal_then_code("authored first"), _literal_then_code("authored again")
    rt = _runtime()  # the in-memory store hands the same RunState at every tick: its data is kept
    run_id = rt.start(workflow=before, vars={"tag": "one"})
    state = rt.tick(workflow=before, run_id=run_id, max_steps=2)
    assert state.status.value == "running" and state.current_node == "C"

    state = rt.tick(workflow=after, run_id=run_id, max_steps=50)

    assert state.status.value == "completed", state.error
    # The new workflow's literal, and what the run had worked out before (rebuilt from its saved state).
    assert state.output == {"lit": "authored again", "seen": "one", "success": True}


def test_a_runs_data_follows_the_runs_variables():
    flow = visual_to_flow(load_visualflow_json({"id": "vars", "name": "vars", "entryNode": "start", "nodes": [_node("start", "on_flow_start", outputs=[O])], "edges": []}))
    run = RunState.new(workflow_id="vars", entry_node="start", vars={"tag": "one"})
    data = flow.run_data(run)
    assert data.run_vars is run.vars
    run.vars = {"tag": "two"}
    assert flow.run_data(run) is data and data.run_vars is run.vars


class _Kept(dict):
    """A dict a weak reference can point at."""


def test_nothing_of_a_run_stays_alive_once_the_run_is_gone():
    wf = _literal_then_code("kept")  # the compiled workflow stays alive, as in a host
    store = InMemoryRunStore()
    rt = Runtime(run_store=store, ledger_store=InMemoryLedgerStore())
    kept = _Kept(payload="something large")
    still_there = weakref.ref(kept)
    run_id = rt.start(workflow=wf, vars={"tag": "one", "kept": kept})
    del kept
    state = rt.tick(workflow=wf, run_id=run_id, max_steps=50)
    assert state.status.value == "completed" and still_there() is not None

    del state
    store.delete(run_id)
    gc.collect()

    assert still_there() is None, "the finished, deleted run's variables are still referred to"


# ---- every place where a node handler hands the run's data on ------------------------------------


def test_two_runs_through_variables_loops_a_model_call_and_an_event_keep_their_own_values():
    loop_out = [{"id": "loop", "type": "execution"}, {"id": "done", "type": "execution"}]
    name_and = lambda *pins: [X, _pin("name"), *pins]  # noqa: E731
    nodes = [
        _node("start", "on_flow_start", outputs=[O, _pin("tag"), _pin("items", "array"), _pin("limit", "number"), _pin("n", "number")]),
        _node("SV", "set_var", inputs=name_and(_pin("value", "any")), outputs=[O], pinDefaults={"name": "x"}),
        _node("SP", "set_var_property", inputs=name_and(_pin("key"), _pin("value", "any")), outputs=[O], pinDefaults={"name": "box", "key": "who"}),
        _node("SVS", "set_vars", inputs=[X, _pin("both", "any")], outputs=[O]),
        _node("ATL", "add_to_list", inputs=name_and(_pin("item", "any")), outputs=[O], pinDefaults={"name": "seen"}),
        _node("LOOP", "loop", inputs=[X, _pin("items", "array")], outputs=[*loop_out, _pin("item", "any"), _pin("index", "number")]),
        _node("LB", "add_to_list", inputs=name_and(_pin("item", "any")), outputs=[O], pinDefaults={"name": "looped"}),
        _node("FOR", "for", inputs=[X, _pin("start", "number"), _pin("end", "number"), _pin("step", "number")], outputs=[*loop_out, _pin("i", "number")], pinDefaults={"start": 0, "step": 1}),
        _node("FB", "add_to_list", inputs=name_and(_pin("item", "any")), outputs=[O], pinDefaults={"name": "counted"}),
        _node("WHILE", "while", inputs=[X, _pin("condition", "boolean")], outputs=loop_out),
        _node("GC", "get_var", inputs=[_pin("name")], outputs=[_pin("value", "any")], pinDefaults={"name": "count"}),
        _node("CND", "code", inputs=[_pin("count", "number"), _pin("limit", "number")], outputs=[_pin("output", "boolean")], codeBody="return count < limit"),
        _node("INC", "add", inputs=[_pin("a", "number"), _pin("b", "number")], outputs=[_pin("result", "number")], pinDefaults={"b": 1}),
        _node("WB", "set_var", inputs=name_and(_pin("value", "any")), outputs=[O], pinDefaults={"name": "count"}),
        _node("LLM", "llm_call", inputs=[X, _pin("prompt")], outputs=[O, _pin("response")], effectConfig={"provider": "p", "model": "m"}),
        _node("EMIT", "emit_event", inputs=[X, _pin("name")], outputs=[O], effectConfig={"scope": "session"}),
        _node("end", "on_flow_end", inputs=[X, _pin("response"), *[_pin(name, "any") for name in ("x", "box", "both", "seen", "looped", "counted", "count")]]),
    ]
    edges = [
        _edge("start", "exec-out", "SV", "exec-in"),
        _edge("SV", "exec-out", "SP", "exec-in"),
        _edge("SP", "exec-out", "SVS", "exec-in"),
        _edge("SVS", "exec-out", "ATL", "exec-in"),
        _edge("ATL", "exec-out", "LOOP", "exec-in"),
        _edge("LOOP", "loop", "LB", "exec-in"),
        _edge("LOOP", "done", "FOR", "exec-in"),
        _edge("FOR", "loop", "FB", "exec-in"),
        _edge("FOR", "done", "WHILE", "exec-in"),
        _edge("WHILE", "loop", "WB", "exec-in"),
        _edge("WHILE", "done", "LLM", "exec-in"),
        _edge("LLM", "exec-out", "EMIT", "exec-in"),
        _edge("EMIT", "exec-out", "end", "exec-in"),
        _edge("start", "tag", "SV", "value"),
        _edge("start", "tag", "SP", "value"),
        _edge("start", "tag", "SVS", "both"),
        _edge("start", "tag", "ATL", "item"),
        _edge("start", "items", "LOOP", "items"),
        _edge("LOOP", "item", "LB", "item"),
        _edge("start", "n", "FOR", "end"),
        _edge("FOR", "i", "FB", "item"),
        _edge("GC", "value", "CND", "count"),
        _edge("start", "limit", "CND", "limit"),
        _edge("CND", "output", "WHILE", "condition"),
        _edge("GC", "value", "INC", "a"),
        _edge("INC", "result", "WB", "value"),
        _edge("start", "tag", "LLM", "prompt"),
        _edge("start", "tag", "EMIT", "name"),
        _edge("LLM", "response", "end", "response"),
    ]
    for name in ("x", "box", "both", "seen", "looped", "counted", "count"):
        nodes.append(_node(f"G_{name}", "get_var", inputs=[_pin("name")], outputs=[_pin("value", "any")], pinDefaults={"name": name}))
        edges.append(_edge(f"G_{name}", "value", "end", name))
    wf = _compile("every-site", nodes, edges)

    emitted = []

    def model(run, effect, default_next_node=None):
        asked = str(effect.payload.get("prompt")).splitlines()[-1]  # the runtime puts the date on a line before it
        return EffectOutcome.completed({"content": f"echo {asked}", "model": "m", "finish_reason": "stop", "tool_calls": []})

    def emit(run, effect, default_next_node=None):
        emitted.append((run.vars["tag"], effect.payload.get("name")))
        return EffectOutcome.completed({"emitted": True})

    rt = Runtime(run_store=InMemoryRunStore(), ledger_store=InMemoryLedgerStore(), effect_handlers={EffectType.LLM_CALL: model, EffectType.EMIT_EVENT: emit})
    wanted = {
        "a": {"tag": "a", "items": ["a1", "a2"], "limit": 2, "n": 2},
        "b": {"tag": "b", "items": ["b1", "b2", "b3"], "limit": 3, "n": 3},
    }
    runs = {tag: rt.start(workflow=wf, vars={**start, "count": 0, "box": {}}) for tag, start in wanted.items()}

    states = {}
    for _ in range(400):  # one step of each run in turn
        for tag, run_id in runs.items():
            states[tag] = rt.tick(workflow=wf, run_id=run_id, max_steps=1)
        if all(state.status.value != "running" for state in states.values()):
            break

    for tag, start in wanted.items():
        state = states[tag]
        assert state.status.value == "completed", (tag, state.status, state.error)
        assert state.output == {
            "response": f"echo {tag}",
            "x": tag,
            "box": {"who": tag},
            "both": tag,
            "seen": [tag],
            "looped": start["items"],
            "counted": list(range(start["n"])),
            "count": start["limit"],
            "success": True,
        }, tag
        assert state.vars["_temp"]["node_outputs"]["start"]["tag"] == tag
    assert sorted(emitted) == [("a", "a"), ("b", "b")]


def test_two_runs_waiting_on_an_event_and_on_a_time_wait_for_their_own():
    nodes = [
        _node("GN", "get_var", inputs=[_pin("name")], outputs=[_pin("value", "any")], pinDefaults={"name": "tag"}),
        _node("EV", "on_event", inputs=[_pin("name")], outputs=[O]),
        _node("end", "on_flow_end", inputs=[X]),
    ]
    edges = [_edge("GN", "value", "EV", "name"), _edge("EV", "exec-out", "end", "exec-in")]
    vf = load_visualflow_json({"id": "own-event", "name": "own-event", "entryNode": "EV", "nodes": nodes, "edges": edges})
    flow = visual_to_flow(vf)
    wf = compile_flow(flow)
    ledger = InMemoryLedgerStore()
    rt = Runtime(run_store=InMemoryRunStore(), ledger_store=ledger)
    waiting = {tag: rt.tick(workflow=wf, run_id=rt.start(workflow=wf, vars={"tag": tag}), max_steps=1) for tag in ("first", "second")}
    for tag, state in waiting.items():
        assert state.status.value == "waiting", state.error
        assert ledger.list(state.run_id)[-1]["effect"]["payload"]["name"] == tag
    # Entering On Event forgets the pure outputs of ITS run: the first run still has what it resolved.
    assert flow.run_data(waiting["first"]).node_outputs["GN"] == {"value": "first"}

    nodes = [
        _node("GW", "get_var", inputs=[_pin("name")], outputs=[_pin("value", "any")], pinDefaults={"name": "when"}),
        _node("SCH", "on_schedule", inputs=[_pin("schedule")], outputs=[O]),
        _node("end", "on_flow_end", inputs=[X]),
    ]
    edges = [_edge("GW", "value", "SCH", "schedule"), _edge("SCH", "exec-out", "end", "exec-in")]
    wf = _compile("own-time", nodes, edges)
    rt = _runtime()
    times = {"first": "2999-01-01T00:00:00+00:00", "second": "2999-06-01T00:00:00+00:00"}
    for tag, when in times.items():
        state = rt.tick(workflow=wf, run_id=rt.start(workflow=wf, vars={"when": when}), max_steps=1)
        assert state.status.value == "waiting", state.error
        assert state.waiting.until == when


def test_two_agent_nodes_start_with_the_task_of_their_own_run():
    nodes = [
        _node("start", "on_flow_start", outputs=[O, _pin("tag")]),
        _node("AG", "agent", inputs=[X, _pin("prompt")], outputs=[O, _pin("response")], agentConfig={"provider": "p", "model": "m"}),
    ]
    edges = [_edge("start", "exec-out", "AG", "exec-in"), _edge("start", "tag", "AG", "prompt")]
    flow = visual_to_flow(load_visualflow_json({"id": "agent-task", "name": "agent-task", "entryNode": "start", "nodes": nodes, "edges": edges}))
    agent_node = compile_flow(flow).nodes["AG"]

    def at_the_agent_node(tag):
        # `start` has executed: its output is in the run's saved state.
        return RunState.new(workflow_id="agent-task", entry_node="AG", vars={"context": {}, "_temp": {"node_outputs": {"start": {"tag": tag}}}})

    for tag, other in (("alpha", "omega"), ("omega", "alpha")):
        plan = agent_node(at_the_agent_node(tag), None)
        started = repr(plan.effect.payload)
        assert plan.effect.type == EffectType.START_SUBWORKFLOW
        assert tag in started and other not in started


# ---- a pure node that raised is evaluated again ------------------------------------------------


def test_a_pure_node_that_raised_once_is_evaluated_again_on_the_next_pass():
    # For 0..2: X reads P (which refuses 1) and its value is added to `kept`.
    nodes = [
        _node("start", "on_flow_start", outputs=[O]),
        _node(
            "FOR",
            "for",
            inputs=[X, _pin("start", "number"), _pin("end", "number"), _pin("step", "number")],
            outputs=[{"id": "loop", "type": "execution"}, {"id": "done", "type": "execution"}, _pin("i", "number")],
            pinDefaults={"start": 0, "end": 3, "step": 1},
        ),
        _node("P", "code", inputs=[_pin("i", "number")], outputs=[_pin("output", "any")], codeBody="if i == 1:\n    raise ValueError('refused')\nreturn i"),
        _node("X", "code", inputs=[X, _pin("checked", "any")], outputs=[O, _pin("output", "object")], codeBody="return {'v': checked}"),
        _node("KEEP", "add_to_list", inputs=[X, _pin("name"), _pin("item", "any")], outputs=[O], pinDefaults={"name": "kept"}),
    ]
    edges = [
        _edge("start", "exec-out", "FOR", "exec-in"),
        _edge("FOR", "loop", "X", "exec-in"),
        _edge("X", "exec-out", "KEEP", "exec-in"),
        _edge("FOR", "i", "P", "i"),
        _edge("P", "output", "X", "checked"),
        _edge("X", "v", "KEEP", "item"),
    ]
    wf = _compile("raised-once", nodes, edges)
    rt = _runtime()
    state = rt.tick(workflow=wf, run_id=rt.start(workflow=wf, vars={}), max_steps=100)
    assert state.status.value == "completed", state.error
    assert state.vars["kept"] == [0, 2]


def test_a_loop_limit_counts_in_its_own_run():
    # Loop Limit is an executed node that reads the run's variables (its count is kept there).
    nodes = [
        _node("start", "on_flow_start", outputs=[O]),
        _node(
            "LIMIT",
            "loop_limit",
            inputs=[X, _pin("max", "number")],
            outputs=[{"id": "again", "type": "execution"}, {"id": "limit_reached", "type": "execution"}, _pin("count", "number")],
            pinDefaults={"max": 1},
        ),
        _node("AGAIN", "set_var", inputs=[X, _pin("name"), _pin("value", "any")], outputs=[O], pinDefaults={"name": "took", "value": "again"}),
        _node("REACHED", "set_var", inputs=[X, _pin("name"), _pin("value", "any")], outputs=[O], pinDefaults={"name": "took", "value": "limit reached"}),
    ]
    edges = [_edge("start", "exec-out", "LIMIT", "exec-in"), _edge("LIMIT", "again", "AGAIN", "exec-in"), _edge("LIMIT", "limit_reached", "REACHED", "exec-in")]
    wf = _compile("loop-limit", nodes, edges)
    rt = _runtime()
    for _ in range(2):  # the second run starts its own count: the first run's pass is not counted against it
        state = rt.tick(workflow=wf, run_id=rt.start(workflow=wf, vars={}), max_steps=20)
        assert state.status.value == "completed", state.error
        assert state.vars["took"] == "again"
