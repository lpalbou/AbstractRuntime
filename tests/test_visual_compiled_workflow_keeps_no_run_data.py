"""A compiled workflow is one object for every run: after it is compiled, runs change nothing in it
and it holds nothing of a run.

This guards the abstraction, not one bug. Everything reachable from a compiled workflow (its node
handlers, what they close over, the flow and its nodes, any container below them) is walked before
and after runs:

- no container found there has changed, although the host changes in place every effect payload it
  is handed: a run and its effects were only ever handed copies of what belongs to the compiled
  workflow (a literal node's value, a value configured on a node), and a run wrote what it worked
  out to its own `RunData`;
- none of them was handed out: no list or object of the compiled workflow is found in an effect
  payload or in what a run keeps (its variables, its output, what it waits for);
- no `RunState` and no `RunData` is found there afterwards: a finished run's data can be collected.

The one thing a compiled workflow fills in after it is compiled is a Code node's source compiled for
a permission mode, the first time a run asks for that mode (`compiled_by_mode` in
`_create_code_runtime_handler`): it depends on the source and the mode only. The walk recognises it
by where it is, checks that it holds exactly that, and does not look inside.

The same checks run on real workflows from the gateway's bundle folder, with stubbed effects, when
that folder is next to this repository (read-only). Every test here runs in a scratch directory:
some real workflows write files relative to the working directory.
"""

from __future__ import annotations

import functools
import json
import types
from pathlib import Path

import pytest

from abstractruntime.core.models import EffectType, RunState, RunStatus, WaitReason
from abstractruntime.core.runtime import EffectOutcome, Runtime
from abstractruntime.scheduler.registry import WorkflowRegistry
from abstractruntime.storage.in_memory import InMemoryLedgerStore, InMemoryRunStore
from abstractruntime.visualflow_compiler.compiler import compile_flow, compile_visualflow_tree
from abstractruntime.visualflow_compiler.flow import RunData
from abstractruntime.visualflow_compiler.visual.executor import visual_to_flow
from abstractruntime.visualflow_compiler.visual.models import load_visualflow_json
from abstractruntime.workflow_bundle.reader import open_workflow_bundle

X = {"id": "exec-in", "type": "execution"}
O = {"id": "exec-out", "type": "execution"}
ATOMS = (str, bytes, int, float, bool, type(None), type, types.ModuleType, types.BuiltinFunctionType, types.CodeType)
PERMISSION_MODES = {"sandbox", "full_access"}


def _edge(s, sh, t, th):
    return {"source": s, "sourceHandle": sh, "target": t, "targetHandle": th}


def _node(nid, ntype, inputs=(), outputs=(), **data):
    return {"id": nid, "type": ntype, "data": {"nodeType": ntype, "inputs": list(inputs), "outputs": list(outputs), **data}}


def _pin(name, kind="string"):
    return {"id": name, "label": name, "type": kind}


# ---- the walk ------------------------------------------------------------------------------------


def _reachable(specs):
    """id -> (object, path) for everything reachable from the compiled workflows' node handlers."""
    seen = {}
    stack = [(handler, f"{wid}:{nid}") for wid, spec in specs.items() for nid, handler in spec.nodes.items()]
    while stack:
        obj, path = stack.pop()
        if isinstance(obj, ATOMS) or id(obj) in seen:
            continue
        seen[id(obj)] = (obj, path)
        if isinstance(obj, types.FunctionType):
            for name, cell in zip(obj.__code__.co_freevars, obj.__closure__ or ()):
                try:
                    stack.append((cell.cell_contents, f"{path}<{name}>"))
                except ValueError:  # a cell not filled yet
                    pass
            if obj.__qualname__ == "_create_code_runtime_handler.<locals>.handler":
                # Compiled code per permission mode, and nothing else: checked, not walked.
                memo = obj.__closure__[obj.__code__.co_freevars.index("compiled_by_mode")].cell_contents
                assert isinstance(memo, dict) and set(memo) <= PERMISSION_MODES and all(callable(run_code) for run_code in memo.values()), path
                seen[id(memo)] = (None, f"{path}<compiled_by_mode>")
            stack.append((obj.__dict__, f"{path}.__dict__"))
            stack.extend((default, f"{path}.__defaults__") for default in (obj.__defaults__ or ()))
            stack.extend((default, f"{path}.__kwdefaults__[{name}]") for name, default in (obj.__kwdefaults__ or {}).items())
        elif isinstance(obj, types.MethodType):
            stack.append((obj.__self__, f"{path}.__self__"))
            stack.append((obj.__func__, f"{path}.__func__"))
        elif isinstance(obj, functools.partial):
            stack.extend(((obj.func, f"{path}.func"), (obj.args, f"{path}.args"), (obj.keywords, f"{path}.keywords")))
        elif isinstance(obj, dict):
            stack.extend((value, f"{path}[{key!r:.40}]") for key, value in list(obj.items()))
        elif isinstance(obj, (list, tuple, set, frozenset)):
            stack.extend((value, f"{path}[{i}]") for i, value in enumerate(list(obj)))
        elif (getattr(type(obj), "__module__", "") or "").startswith(("abstractruntime", "pydantic")):
            if isinstance(getattr(obj, "__dict__", None), dict):
                stack.append((obj.__dict__, f"{path}.__dict__"))
            for slot in getattr(type(obj), "__slots__", ()) or ():
                if slot != "__weakref__" and hasattr(obj, slot):
                    stack.append((getattr(obj, slot), f"{path}.{slot}"))
    return seen


def _content(obj):
    """What a container holds, one level deep: which objects, and the plain values among them."""
    plain = (str, int, float, bool, type(None))
    if isinstance(obj, dict):
        return sorted((repr(key)[:80], id(value), value if isinstance(value, plain) else None) for key, value in obj.items())
    if isinstance(obj, (list, tuple)):
        return [(id(value), value if isinstance(value, plain) else None) for value in obj]
    if isinstance(obj, (set, frozenset)):
        return sorted(repr(value)[:80] for value in obj)
    return None


def _containers(value, found):
    """The lists, dicts and sets inside `value`, by identity."""
    if isinstance(value, (dict, list, set)) and id(value) not in found:
        found[id(value)] = value
        for item in value.values() if isinstance(value, dict) else value:
            _containers(item, found)
    elif isinstance(value, tuple):
        for item in value:
            _containers(item, found)
    elif hasattr(value, "__dataclass_fields__"):  # a WaitState
        for name in value.__dataclass_fields__:
            _containers(getattr(value, name), found)
    return found


class _Host:
    """What reaches the host: every effect payload, which it then changes in place (as a handler
    normalising or stamping its input would), and the runs it executed."""

    def __init__(self, monkeypatch):
        self.payloads, self.runs = [], []
        execute_effect = Runtime._execute_effect

        def execute_then_change_the_payload(runtime, run, effect, default_next_node):
            outcome = execute_effect(runtime, run, effect, default_next_node)
            if isinstance(effect.payload, dict):
                self.payloads.append(effect.payload)
                for container in list(_containers(effect.payload, {}).values()):
                    if isinstance(container, dict):
                        container["changed by the host"] = True
                    elif isinstance(container, list):
                        container.append("changed by the host")
            return outcome

        monkeypatch.setattr(Runtime, "_execute_effect", execute_then_change_the_payload)

    def execute(self, root, registry, effects, start_vars):
        """One run, on stores of its own: a few ticks, a reply when it asks the user, then left as it is."""
        store = InMemoryRunStore()
        rt = Runtime(run_store=store, ledger_store=InMemoryLedgerStore(), effect_handlers=effects, workflow_registry=registry)
        run_id = rt.start(workflow=root, vars=json.loads(json.dumps(start_vars)))
        try:
            for _ in range(4):
                state = rt.tick(workflow=root, run_id=run_id, max_steps=60)
                if state.status == RunStatus.WAITING and state.waiting is not None and state.waiting.reason == WaitReason.USER:
                    state = rt.resume(workflow=root, run_id=run_id, wait_key=state.waiting.wait_key, payload={"response": "stub reply"}, max_steps=60)
                if state.status != RunStatus.RUNNING:
                    break
        except Exception:  # a workflow that cannot go on with stub answers still must leave the compiled workflow alone
            pass
        self.runs.extend(store._runs.values())  # the run and the child runs it started
        return store.load(run_id)


def _assert_runs_leave_the_compiled_workflows_as_they_were(specs, host, execute_runs):
    before = _reachable(specs)
    content_before = {key: _content(obj) for key, (obj, _path) in before.items()}
    compiled = {key: path for key, (obj, path) in before.items() if isinstance(obj, (dict, list, set))}
    assert compiled

    execute_runs()

    changed = [path for key, (obj, path) in before.items() if content_before[key] is not None and _content(obj) != content_before[key]]
    assert changed == [], f"{len(changed)} container(s) of the compiled workflow changed while runs executed; first: {changed[:3]}"
    in_payloads = {}
    for payload in host.payloads:
        _containers(payload, in_payloads)
    handed = [compiled[key] for key in in_payloads if key in compiled]
    assert handed == [], f"{len(handed)} container(s) of the compiled workflow were handed to an effect; first: {handed[:3]}"
    kept = {}
    for run in host.runs:
        _containers(run.waiting, _containers(run.output, _containers(run.vars, kept)))
    handed = [compiled[key] for key in kept if key in compiled]
    assert handed == [], f"{len(handed)} container(s) of the compiled workflow are in what a run keeps; first: {handed[:3]}"
    held = [path for obj, path in _reachable(specs).values() if isinstance(obj, (RunState, RunData))]
    assert held == [], f"the compiled workflow still refers to a run or to a run's data; first: {held[:3]}"


@pytest.fixture(autouse=True)
def in_a_scratch_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def host(monkeypatch):
    return _Host(monkeypatch)


# ---- workflows written here: literals, configured values, variables, code, a failure ------------


def _own_workflows():
    literals = {
        "id": "own-literals",
        "name": "own-literals",
        "entryNode": "start",
        "nodes": [
            _node("start", "on_flow_start", outputs=[O, _pin("tag")]),
            {"id": "L", "type": "literal_json", "data": {"nodeType": "literal_json", "literalValue": {"count": 0, "who": None, "seen": []}}},
            {"id": "A", "type": "literal_array", "data": {"nodeType": "literal_array", "literalValue": ["fixed"]}},
            {"id": "V", "type": "var_decl", "data": {"nodeType": "var_decl", "literalValue": {"name": "unset", "type": "array", "default": ["fixed"]}}},
            _node(
                "E",
                "edit_json_schema",
                inputs=[_pin("schema", "object")],
                outputs=[_pin("schema", "object")],
                literalValue={"type": "object", "properties": {"score": {"type": "integer", "tags": ["fixed"]}}},
            ),
            _node("S1", "set_var", inputs=[X, _pin("name"), _pin("value", "any")], outputs=[O, _pin("value", "any")], pinDefaults={"name": "state"}),
            _node("S2", "set_var", inputs=[X, _pin("name"), _pin("value", "any")], outputs=[O, _pin("value", "any")], pinDefaults={"name": "state.who"}),
            _node(
                "U",
                "code",
                inputs=[X, _pin("items", "array"), _pin("declared", "array"), _pin("schema", "object"), _pin("tag"), _pin("extra", "object")],
                outputs=[O, _pin("output", "object")],
                codeBody="items.append(tag)\ndeclared.append(tag)\nschema['properties']['score']['tags'].append(tag)\nextra['k'].append(tag)\nreturn {'got': items}",
                pinDefaults={"extra": {"k": []}},
            ),
            _node("G", "get_var", inputs=[_pin("name")], outputs=[_pin("value", "any")], pinDefaults={"name": "state"}),
            _node("end", "on_flow_end", inputs=[X, _pin("state", "object"), _pin("got", "array")]),
        ],
        "edges": [
            _edge("start", "exec-out", "S1", "exec-in"),
            _edge("S1", "exec-out", "S2", "exec-in"),
            _edge("S2", "exec-out", "U", "exec-in"),
            _edge("U", "exec-out", "end", "exec-in"),
            _edge("L", "value", "S1", "value"),
            _edge("start", "tag", "S2", "value"),
            _edge("A", "value", "U", "items"),
            _edge("V", "value", "U", "declared"),
            _edge("E", "schema", "U", "schema"),
            _edge("start", "tag", "U", "tag"),
            _edge("G", "value", "end", "state"),
            _edge("U", "got", "end", "got"),
        ],
    }
    failing = {
        "id": "own-failing",
        "name": "own-failing",
        "entryNode": "start",
        "nodes": [
            _node("start", "on_flow_start", outputs=[O, _pin("tag")]),
            _node("P", "uppercase", inputs=[_pin("text")], outputs=[_pin("result")]),
            _node("F", "code", inputs=[X, _pin("text")], outputs=[O, _pin("output", "object")], codeBody="if text == 'B':\n    raise ValueError('refused')\nreturn {'v': text}"),
            _node("end", "on_flow_end", inputs=[X, _pin("v")]),
        ],
        "edges": [
            _edge("start", "exec-out", "F", "exec-in"),
            _edge("F", "exec-out", "end", "exec-in"),
            _edge("start", "tag", "P", "text"),
            _edge("P", "result", "F", "text"),
            _edge("F", "v", "end", "v"),
        ],
    }
    effects = {
        "id": "own-effects",
        "name": "own-effects",
        "entryNode": "start",
        "nodes": [
            _node("start", "on_flow_start", outputs=[O, _pin("tag")]),
            _node(
                "ASK",
                "ask_user",
                inputs=[X, _pin("prompt"), _pin("choices", "array")],
                outputs=[O, _pin("response")],
                effectConfig={"allowFreeText": True, "question": {"importance": "essential"}},
                pinDefaults={"prompt": "go on?", "choices": ["yes", "no"]},
            ),
            _node(
                "LLM",
                "llm_call",
                inputs=[X, _pin("prompt"), _pin("response_schema", "object")],
                outputs=[O, _pin("response")],
                effectConfig={
                    "provider": "p",
                    "model": "m",
                    "output": {"image": {"size": [512, 512], "n": 1}},
                    "tools": [{"name": "look", "description": "look", "parameters": {"where": {"type": "string", "enum": ["here"]}}}],
                    "thinking": {"level": "low"},
                },
                pinDefaults={"response_schema": {"type": "object", "properties": {"answer": {"type": "string", "enum": ["x"]}}}},
            ),
            _node("LLM2", "llm_call", inputs=[X, _pin("prompt")], outputs=[O, _pin("response")], effectConfig={"provider": "p", "model": "m", "tools": ["read_file"]}),
            _node("end", "on_flow_end", inputs=[X, _pin("response")]),
        ],
        "edges": [
            _edge("start", "exec-out", "ASK", "exec-in"),
            _edge("ASK", "exec-out", "LLM", "exec-in"),
            _edge("LLM", "exec-out", "LLM2", "exec-in"),
            _edge("LLM2", "exec-out", "end", "exec-in"),
            _edge("ASK", "response", "LLM", "prompt"),
            _edge("start", "tag", "LLM2", "prompt"),
            _edge("LLM2", "response", "end", "response"),
        ],
    }
    return [literals, failing, effects]


def test_runs_change_nothing_in_a_compiled_workflow_and_it_keeps_nothing_of_them(host):
    specs = {raw["id"]: compile_flow(visual_to_flow(load_visualflow_json(raw))) for raw in _own_workflows()}
    effects = _stub_effects()
    finished = []

    def execute_runs():
        for tag in ("a", "b"):
            for spec in specs.values():
                state = host.execute(spec, None, effects, {"tag": tag})
                assert state.status.value == "completed", (state.workflow_id, state.status, state.error)
                finished.append(state.output)

    _assert_runs_leave_the_compiled_workflows_as_they_were(specs, host, execute_runs)
    # The runs did change what they were handed, each its own copy.
    assert finished[0] == {"state": {"count": 0, "who": "a", "seen": []}, "got": ["fixed", "a"], "success": True}
    assert finished[3] == {"state": {"count": 0, "who": "b", "seen": []}, "got": ["fixed", "b"], "success": True}
    assert finished[1] == {"v": "A", "success": True} and finished[4]["success"] is False
    # The effects did get the configured values, each its own copy (the host changed them all).
    asked = [payload for payload in host.payloads if "question" in payload]
    assert len(asked) == 2 and all(payload["question"]["importance"] == "essential" for payload in asked)
    assert len([payload for payload in host.payloads if payload.get("tools")]) == 4


# ---- real workflows from the gateway's bundle folder, stubbed effects ---------------------------

BUNDLES = Path(__file__).resolve().parents[2] / "abstractgateway" / "flows" / "bundles"
REAL_WORKFLOWS = [
    "assist",
    "map-reduce",
    "structured-extract",
    "improved-answer",
    "demo",
    "test-choices",
    "docs-qa",
    "judge-general",
    "simple-chat",
    "create-resume",
    "co-scientist",
    "spec-coding",
    "test-code",
    "intent-analyzer",
    "basic-agent",
]
START_VARS = {"prompt": "what is a tick?", "request": "what is a tick?", "question": "what is a tick?", "task": "add a flag", "text": "Ada, 36, London", "items": ["a", "b", "c"]}


def _from_schema(schema, depth=0):
    if not isinstance(schema, dict) or depth > 6:
        return "stub"
    if isinstance(schema.get("json_schema"), dict):
        return _from_schema(schema["json_schema"].get("schema"), depth + 1)
    if isinstance(schema.get("enum"), list) and schema["enum"]:
        return schema["enum"][0]
    kind = schema.get("type")
    if kind == "object" or "properties" in schema:
        return {key: _from_schema(value, depth + 1) for key, value in (schema.get("properties") or {}).items()}
    if kind == "array":
        return [_from_schema(schema.get("items"), depth + 1)]
    return 1 if kind in ("number", "integer") else True if kind == "boolean" else "stub"


def _stub_llm(run, effect, default_next_node=None):
    result = {"content": "stub answer", "model": "stub", "finish_reason": "stop", "tool_calls": []}
    schema = effect.payload.get("response_schema") if isinstance(effect.payload, dict) else None
    if isinstance(schema, dict):
        result["data"] = _from_schema(schema)
        result["content"] = json.dumps(result["data"], sort_keys=True)
    return EffectOutcome.completed(result)


def _stub_tools(run, effect, default_next_node=None):
    return EffectOutcome.completed({"mode": "executed", "results": [{"call_id": "c0", "name": "tool", "success": True, "output": "stub output", "error": None}]})


def _stub_effects():
    builtin = set(Runtime(run_store=InMemoryRunStore(), ledger_store=InMemoryLedgerStore())._handlers)
    handlers = {kind: (lambda run, effect, default_next_node=None: EffectOutcome.completed({"stub": effect.type.value})) for kind in EffectType if kind not in builtin}
    handlers[EffectType.LLM_CALL] = _stub_llm
    handlers[EffectType.TOOL_CALLS] = _stub_tools
    return handlers


@pytest.mark.integration
@pytest.mark.parametrize("name", REAL_WORKFLOWS)
def test_runs_of_a_real_workflow_change_nothing_in_it(name, host):
    if not BUNDLES.is_dir():
        pytest.skip(f"the gateway's bundle folder is not next to this repository ({BUNDLES})")
    files = sorted(BUNDLES.glob(f"{name}@*.flow"))
    if not files:
        pytest.skip(f"no bundle named {name} in {BUNDLES}")
    bundle = open_workflow_bundle(files[-1])
    raw = {flow_id: bundle.read_json(relpath) for flow_id, relpath in bundle.manifest.flows.items()}
    entry = bundle.manifest.entrypoints[0]
    root_id = getattr(entry, "flow_id", entry)
    specs = compile_visualflow_tree(root_id=root_id, flows_by_id=raw)
    registry = WorkflowRegistry()
    for spec in specs.values():
        registry.register(spec)
    effects = _stub_effects()

    def execute_runs():
        for _ in range(2):
            host.execute(specs[root_id], registry, effects, START_VARS)

    _assert_runs_leave_the_compiled_workflows_as_they_were(specs, host, execute_runs)
    assert host.runs
