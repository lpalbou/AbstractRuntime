"""The automation controller's node logic (contract D).

The controller flow is

    start -> read_definition -> wait -> admit -> prepare_context -> dispatch
          -> record_outcome -> next -> read_definition ...
    read_definition / wait -> end   (exhausted, or archived with nothing running)

Each function below is one node. It runs inside `Runtime.tick`, which holds the
run's mutation lock for the whole tick (`run_mutation_lock`), so commands and
controller steps never interleave. Every state change goes through the decision
protocol in `automations.ledger`. Nodes only ever issue existing effects:

- `wait` parks on ONE `WAIT_EVENT` (`automation:<id>:wake`) whose optional
  deadline is the next tick or the retry time. Commands wake it; the payload
  of a wake is ignored — the controller re-reads persisted state, so a stale
  wake can never turn into an extra admission;
- `dispatch` starts the occurrence with `START_SUBWORKFLOW {async, wait,
  run_id}`: the child runs outside the controller's tick (the host drives it)
  and the controller waits for its completion like any subworkflow parent.
  The child id is deterministic and created through create-if-absent, so a
  replayed dispatch loads the same child.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from ..core.models import Effect, EffectType, RunState, RunStatus
from ..core.run_origin import ORIGIN_KEY, origin_for
from ..core.runtime import (
    START_FAILURE_INPUTS_UNRESOLVABLE,
    START_FAILURE_KEY,
    START_FAILURE_WORKFLOW_NOT_ALLOWED,
    START_FAILURE_WORKFLOW_NOT_FOUND,
)
from ..triggers.cloudevents import ensure_cloudevent_attributes, to_cloudevent
from ..triggers.manual import manual_event_id
from ..triggers.protocol import format_timestamp, parse_timestamp
from ..triggers.registry import get_trigger_adapter
from .attention import EXCERPT_MAX, NOTIFY_TITLE_MAX, context_used_tokens, normalize_occurrence_output, notify_payload, resolve_strict
from .ledger import (
    append_observation,
    commit_decision,
    definition_of,
    reconcile,
    record_key,
    state_of,
)
from .models import (
    add_delay,
    backoff_delay,
    definition_email_allowed_recipients,
    definition_untrusted_input_tools,
    definition_notify,
    occurrence_run_id,
    trigger_state_of,
    wake_wait_key,
)

# Where the subworkflow wait delivers `{sub_run_id, output}` (transient; the
# outcome is always read from the reloaded child, never from this payload).
DISPATCH_RESULT_KEY = "_temp.automation_dispatch"

TERMINAL = (RunStatus.COMPLETED, RunStatus.FAILED, RunStatus.CANCELLED)


class ControllerSeamError(RuntimeError):
    """A runtime seam the controller requires is missing (fails the tick loudly)."""


def _now_iso() -> str:
    return format_timestamp(datetime.now(timezone.utc))


@dataclass
class Turn:
    """One controller node invocation: the run and the stores the tick exposes."""

    run: RunState
    run_store: Any
    ledger_store: Any
    artifact_store: Any
    now: str
    # Email (framework backlog 0992 WP2): the runtime's durable event inbox and
    # the account its occurrences are bound to (both host-set on the Runtime).
    event_inbox: Any = None
    email_binding: Any = None
    # Host-set (`Runtime.set_occurrence_input_resolver`): re-resolves what the
    # host decides per occurrence (the gateway's workspaces for a definition
    # that follows its owner's default) at admission; frozen into `prepared`.
    occurrence_input_resolver: Any = None

    @classmethod
    def from_run(cls, run: RunState, *, now: Optional[str] = None) -> "Turn":
        run_store = getattr(run, "_runtime_run_store", None)
        ledger_store = getattr(run, "_runtime_ledger_store", None)
        if run_store is None or ledger_store is None:
            raise ControllerSeamError(
                "automation controller nodes need run._runtime_run_store and run._runtime_ledger_store "
                "(set by Runtime.tick); this runtime does not provide them"
            )
        return cls(
            run=run,
            run_store=run_store,
            ledger_store=ledger_store,
            artifact_store=getattr(run, "_runtime_artifact_store", None),
            now=now or _now_iso(),
            event_inbox=getattr(run, "_runtime_event_inbox", None),
            email_binding=getattr(run, "_runtime_email_binding", None),
            occurrence_input_resolver=getattr(run, "_runtime_occurrence_input_resolver", None),
        )

    @property
    def definition(self) -> Dict[str, Any]:
        return definition_of(self.run)

    @property
    def state(self) -> Dict[str, Any]:
        return state_of(self.run)

    @property
    def automation_id(self) -> str:
        return self.run.run_id

    def reconcile(self) -> None:
        reconcile(self.run, run_store=self.run_store, ledger_store=self.ledger_store)

    def decide(self, name: str, discriminator: Any, *, fields: Dict[str, Any], state: Dict[str, Any], node_id: str) -> Dict[str, Any]:
        return commit_decision(
            self.run,
            run_store=self.run_store,
            ledger_store=self.ledger_store,
            name=name,
            key=record_key(name, self.automation_id, discriminator),
            fields=fields,
            delta={"state": state},
            at=self.now,
            node_id=node_id,
        )


def _due(now: str, at: Optional[str]) -> bool:
    return at is not None and parse_timestamp(at, field="time") <= parse_timestamp(now, field="now")


def adapter_kind(adapter: Any) -> str:
    caps = (getattr(adapter, "descriptor", None) or {}).get("capabilities") or {}
    return str(caps.get("kind") or "")


def adapter_delivers_untrusted(adapter: Any) -> bool:
    """A source whose events carry text written by other people (`email.received@1`)."""
    caps = (getattr(adapter, "descriptor", None) or {}).get("capabilities") or {}
    return caps.get("content_trust") == "untrusted"


def source_events(turn: Turn, adapter: Any, state: Dict[str, Any]) -> Optional[list]:
    """The inbox records after the automation's cursor, for an event source (None otherwise).

    Records of another account's stream are passed with an empty payload: never admitted,
    but the cursor may move past them. An event source on a runtime without an inbox is a
    host wiring error and fails the tick loudly (creation already refuses it).
    """
    if adapter_kind(adapter) != "event":
        return None
    inbox = turn.event_inbox
    if inbox is None:
        raise ControllerSeamError(
            "this automation's trigger reads the runtime's event inbox, but the runtime has none "
            "(the host must call Runtime.set_event_inbox before ticking email-triggered automations)"
        )
    src = state.get("source_state") if isinstance(state.get("source_state"), dict) else {}
    from ..triggers.connections import binding_connection_id, connection_stream, uses_connection_store

    if uses_connection_store(getattr(adapter, "descriptor", None) or {}):
        # Framework backlog 1040: a connection-bound source reads ONLY its connection's stream.
        cid = binding_connection_id(turn.definition["trigger"])
        if not cid:
            raise ControllerSeamError("this automation's trigger needs config.connection_id (creation refuses a binding without one)")
        return inbox.read(after_seq=int(src.get("cursor_seq") or 0), stream=connection_stream(cid))
    records = inbox.read(after_seq=int(src.get("cursor_seq") or 0))
    # Backlog 1044: an email.received@1 binding on a further mailbox reads THAT mailbox's streams.
    from ..email.binding import email_binding_for_trigger

    binding = email_binding_for_trigger(turn.email_binding, turn.definition["trigger"])
    if binding is None:
        return records
    prefix = f"email:{binding.account_ref}:"
    return [
        r if str(r.get("stream") or "").startswith(prefix) else {**{k: r.get(k) for k in ("seq", "event_id", "stream", "appended_at")}, "payload": {}}
        for r in records
    ]


def _skip_ahead(adapter: Any, binding: Dict[str, Any], state: Dict[str, Any], events: list) -> None:
    """Move the source cursor past records the automation will never admit.

    Derived from the binding's config and the append-only inbox, so it is replay-safe and
    needs no decision record (like `active_revision` in `read_definition`)."""
    skip = getattr(adapter, "skip_ahead", None)
    if not callable(skip):
        return
    src = dict(state.get("source_state") or {})
    target = int(skip(binding, state=trigger_state_of(state), events=events))
    if target > int(src.get("cursor_seq") or 0):
        src["cursor_seq"] = target
        state["source_state"] = src


# --- read_definition ------------------------------------------------------------------


def read_definition(turn: Turn) -> str:
    """Activate the latest revision; `end` when nothing can ever run again."""
    turn.reconcile()
    definition, state = turn.definition, turn.state
    state["active_revision"] = int(definition["revision"])  # derived, replay-safe
    if state.get("pending_occurrence") is None and (definition.get("archived_at") or state.get("exhausted")):
        return "end"
    return "continue"


# --- wait -------------------------------------------------------------------------------


def wait_decision(turn: Turn) -> Dict[str, Any]:
    """`{"go": True}` (something to do now), `{"end": True}`, or `{"until": iso|None}` (park)."""
    turn.reconcile()
    definition, state = turn.definition, turn.state
    pending = state.get("pending_occurrence")
    if pending is not None:
        if pending.get("phase") == "backoff" and not pending.get("stop_requested") and not _due(turn.now, pending.get("retry_at")):
            return {"until": pending["retry_at"]}
        return {"go": True}
    if state.get("manual_pending"):
        return {"go": True}
    if definition.get("archived_at"):
        return {"end": True}
    if state.get("paused"):
        return {"until": None}
    binding = definition["trigger"]
    adapter = get_trigger_adapter(binding["source_id"], binding["source_version"])
    events = source_events(turn, adapter, state)
    if events is not None:
        _skip_ahead(adapter, binding, state, events)
        wait = adapter.prepare(binding, state=trigger_state_of(state), now=turn.now, events=events)
    else:
        wait = adapter.prepare(binding, state=trigger_state_of(state), now=turn.now)
    if wait["kind"] == "exhausted":
        return {"end": True}
    if wait["kind"] == "idle":
        return {"until": None}
    if wait["kind"] == "until":
        return {"go": True} if _due(turn.now, wait["until"]) else {"until": wait["until"]}
    raise ControllerSeamError(f"trigger wait kind {wait['kind']!r} is not supported by the v1 controller")


def wake_effect(turn: Turn, until: Optional[str]) -> Effect:
    payload: Dict[str, Any] = {"wait_key": wake_wait_key(turn.automation_id)}
    if until is not None:
        payload["until"] = until
    return Effect(type=EffectType.WAIT_EVENT, payload=payload, result_key=None)


# --- admit ------------------------------------------------------------------------------


def _render_prompt(input_data: Dict[str, Any], *, envelope: Dict[str, Any], index: int) -> Dict[str, Any]:
    out = copy.deepcopy(input_data)
    prompt = out.get("prompt")
    if isinstance(prompt, str):
        header = (
            f"[Trigger {envelope['source_id']}@{envelope['source_version']} · occurrence {index}"
            f" · fired {envelope['fired_at']}]"
        )
        out["prompt"] = f"{header}\n{prompt}"
    return out


AUTOMATION_GRANT_SOURCE = "automation-policy"


def _grant_excludes(name: str) -> bool:
    """True for a tool the automation grant never pre-approves: one that sends a message people
    receive to recipients the MODEL chooses (the served row's `comms_send` fact: `send_email`,
    `send_whatsapp_message`, `send_telegram_*`). Framework backlog 0992 WP0: an unattended
    occurrence reading untrusted input (an inbound email, a fetched page) must not be able to mail
    data to an address that input names. Decided on the row's typed facts, never on the name; an
    unreadable inventory withholds every `comms` tool (fail closed)."""
    try:
        from ..integrations.abstractcore.effect_handlers import _risk_row_for_tool

        row = _risk_row_for_tool(name)
    except Exception:  # noqa: BLE001 - no facts: withhold the whole comms class
        from ..integrations.abstractcore.tool_effects import COMMS, TOOL_EFFECT_CLASSES

        return TOOL_EFFECT_CLASSES.get(name) == COMMS
    return bool(row is not None and row.get("comms_send"))


# AbstractCore row facts that bar a tool from an untrusted-input grant, on top of the runtime's
# own facts (`tool_effects.untrusted_input_grantable`).
_UNTRUSTED_REFUSED_ROW_FACTS = ("model_controlled_destination", "comms_send", "remote_write_capable", "destructive_capable")


def _row_facts_refuse_untrusted(name: str) -> bool:
    """True when the tool's served row or AbstractCore's own row carries a fact in
    `_UNTRUSTED_REFUSED_ROW_FACTS` (`fetch_url`, `browser_probe`, every message-sending tool,
    `execute_command`). An unreadable inventory refuses (fail closed)."""
    try:
        from ..integrations.abstractcore.effect_handlers import _risk_row_for_tool
        from ..integrations.abstractcore.tool_inventory_facade import core_registry_tool_rows

        row = _risk_row_for_tool(name)
        # The served row can be the entity's walled twin (`fetch_url`), which does not carry
        # core's approval facts: consult core's own row too, and refuse when EITHER says so.
        core_row = next((r for r in core_registry_tool_rows() if str(r.get("name") or "") == name), None)
    except Exception:  # noqa: BLE001 - no facts at all: refuse (fail closed)
        return True
    return any(bool(r and r.get(fact)) for r in (row, core_row) for fact in _UNTRUSTED_REFUSED_ROW_FACTS)


def untrusted_input_allow_all(name: str, *, workspace_access_mode: Any = None) -> bool:
    """True when "allow all tools" pre-approves `name` for an occurrence whose trigger delivers
    text written by other people (`email.received@1`).

    Allow by kind, never by name (operator decision 2026-09-30, framework backlog 0992): only a
    tool with no network egress beyond services the user or administrator configured, no code or
    command execution, no messaging, no writes outside the run's workspace and no delegation.
    Both the runtime's facts (`tool_effects.untrusted_input_grantable`: effect class, network
    reach, write scope) and AbstractCore's row facts must agree.
    """
    from ..integrations.abstractcore.tool_effects import untrusted_input_grantable

    return untrusted_input_grantable(name, workspace_access_mode=workspace_access_mode) and not _row_facts_refuse_untrusted(name)


def _never_granted(name: str) -> bool:
    """A message-sending tool: core's `comms_send` row fact (`_grant_excludes`) or the runtime's
    `send` network reach (`agora_post_message`, `agora_send_dm`, which have no core row)."""
    from ..integrations.abstractcore.tool_effects import sends_messages

    return _grant_excludes(name) or sends_messages(name) or _is_mcp_tool(name)


# Tools of registered MCP servers (`mcp::<server>::<tool>`, AbstractCore's naming): external
# programs whose effects no fact table here describes. A run that reads text written by other
# people is never offered one and never granted one, named or not.
_MCP_TOOL_PREFIX = "mcp::"


def _is_mcp_tool(name: Any) -> bool:
    return str(name or "").strip().startswith(_MCP_TOOL_PREFIX)


# `_runtime.untrusted_input = True`: the run reads text written by other people (an inbound
# email). Set by the controller on the occurrence, inherited by child runs (the parent's value
# wins), and consulted by the tool executor so no static default can auto-approve a tool there.
UNTRUSTED_INPUT_KEY = "untrusted_input"


def grant_tool_approval(
    input_data: Dict[str, Any],
    *,
    untrusted_input: bool = False,
    named_tools: Sequence[str] = (),
    approval: str = "auto",
) -> None:
    """Set the occurrence's per-run tool policy (`_runtime.tool_policy`).

    `approval="auto"` (`policy.tool_approval == "auto"`): pre-approve the target's tools for
    this occurrence. `approval="ask"` is meaningful only with `untrusted_input=True` (see
    below); a trusted "ask" occurrence gets no policy (the caller does not call this).

    Creating the automation is the consent (an unattended run cannot ask a
    person every tick). The grant is the runtime's existing per-run policy
    `_runtime.tool_policy.auto_approve_tools`, which child runs inherit. The
    tools named are the target's explicit `_runtime.allowed_tools` when it has
    one, else every tool the runtime can expose (`TOOL_EFFECT_CLASSES`); a name
    outside the run's tool ceiling grants nothing. A tool_policy the target
    already carries is the target author's word and is left untouched.
    `ask_user` questions are not tool approvals and still wait for a person.

    Never granted (listed in `withheld_tools`): tools that send messages to
    model-chosen recipients (`_grant_excludes`). Their calls go through the
    normal approval point: the per-call refiner (`send_email_recipient@v2`)
    auto-approves a `send_email` whose every recipient is the registered user's
    own address (`_runtime.operator_email`, set by the host) or one the user
    pre-authorised in the definition (`_runtime.email_allowed_recipients`); any
    other recipient parks the occurrence on a `tool_approval` wait, exactly as
    under `"ask"`.

    `untrusted_input=True` (the trigger delivers text written by other people:
    `email.received@1`): the grant is ALLOW BY KIND (operator decision
    2026-09-30, framework backlog 0992; the agent acts only within the user's
    mission and never follows links from an email). "Allow all tools" covers
    only tools `untrusted_input_allow_all` proves harmless (no network egress
    beyond configured services, no code or command execution, no messaging, no
    writes outside the run's workspace, no delegation). Every other tool
    (`fetch_url`, `skim_url`, `web_search`, `execute_command`, `shell_exec`,
    `execute_python`, `delegate_agent`, `channel_fs_write`...) is
    granted only when the user NAMED it individually in the definition
    (`policy.untrusted_input_tools`, passed as `named_tools`), and only within
    the target's tool ceiling. Message-sending tools (`send_email`,
    `reply_email`, `agora_post_message`, `agora_send_dm`, ...) are never
    granted, named or not. MCP tools (`mcp::<server>::<tool>`) leave the run's tool lists
    and are never granted. A withheld call asks a person. Schedule and manual
    automations keep the full grant (decision recorded in 0992).

    Untrusted input under `approval="ask"` (framework backlog 0992 re-gate): the
    policy auto-approves NOTHING but the tools the user named (sending tools
    never), and lists every other candidate in `require_approval_tools`, so
    neither the executor's static defaults (the gateway's executor auto-runs
    `skim_url`, `web_search`, `agora_post_message`, `send_telegram_message`...)
    nor a per-call refiner can run a call unasked. For untrusted input the policy
    is ALWAYS set, replacing any `tool_policy` the target inputs carried (recorded
    as `replaced_target_policy`), and marked `untrusted_input: true`, with the run
    flag `_runtime.untrusted_input` beside it: the executor then refuses to fall
    back to its static policy for this run and its children.
    """
    from ..integrations.abstractcore.tool_effects import TOOL_EFFECT_CLASSES

    if approval not in ("auto", "ask"):
        raise ValueError(f"unknown tool approval {approval!r}")
    runtime_ns = input_data.get("_runtime") if isinstance(input_data.get("_runtime"), dict) else {}
    replaced_target_policy = False
    if "tool_policy" in runtime_ns:
        if not untrusted_input:
            return
        replaced_target_policy = True
    mcp_withheld: list = []
    if untrusted_input:
        # Untrusted input: every MCP tool leaves the run's tool lists (the agent's `tools` input and
        # the `_runtime.allowed_tools` ceiling), so the model is never offered one.
        for holder, key in ((input_data, "tools"), (runtime_ns, "allowed_tools")):
            raw = holder.get(key)
            if isinstance(raw, list) and any(_is_mcp_tool(t) for t in raw):
                mcp_withheld += [str(t).strip() for t in raw if _is_mcp_tool(t)]
                holder[key] = [t for t in raw if not _is_mcp_tool(t)]
    allowed = runtime_ns.get("allowed_tools")
    names = allowed if isinstance(allowed, list) else list(TOOL_EFFECT_CLASSES)
    candidates = sorted({n.strip() for n in names if isinstance(n, str) and n.strip()})
    named = {n.strip() for n in named_tools if isinstance(n, str) and n.strip()}
    mode = input_data.get("workspace_access_mode") or input_data.get("workspaceAccessMode")
    if untrusted_input:
        if approval == "ask":
            withheld = [n for n in candidates if _never_granted(n) or n not in named]
        else:
            withheld = [
                n for n in candidates
                if _never_granted(n) or (n not in named and not untrusted_input_allow_all(n, workspace_access_mode=mode))
            ]
    else:
        withheld = [n for n in candidates if _grant_excludes(n)]
    tools = [n for n in candidates if n not in withheld]
    withheld = withheld + sorted(set(mcp_withheld) - set(withheld))
    policy: Dict[str, Any] = {"auto_approve_tools": tools, "withheld_tools": withheld, "source": AUTOMATION_GRANT_SOURCE}
    if untrusted_input:
        policy.update(
            {
                UNTRUSTED_INPUT_KEY: True,
                "approval": approval,
                "untrusted_input_tools": sorted(named),
                "replaced_target_policy": replaced_target_policy,
            }
        )
        if approval == "ask":
            policy["require_approval_tools"] = list(withheld)
    input_data["_runtime"] = {
        **runtime_ns,
        "tool_policy": policy,
        **({UNTRUSTED_INPUT_KEY: True} if untrusted_input else {}),
    }


def apply_named_tool_policy(input_data: Dict[str, Any], named_policy: Dict[str, Any], *, untrusted_input: bool = False) -> None:
    """Compile an explicit named snapshot without weakening automation safeguards.

    Unmentioned candidates require approval. Named Auto is individual consent for
    untrusted-input tools. Existing messaging safeguards remain in force;
    untrusted-input occurrences never receive MCP grants.
    """
    requested_auto = set(named_policy.get("auto_approve_tools", []))
    requested_require = set(named_policy.get("require_approval_tools", []))
    # The validated definition owns this policy, not a workflow-supplied grant.
    runtime_ns = dict(input_data.get("_runtime") or {})
    runtime_ns.pop("tool_policy", None)
    input_data["_runtime"] = runtime_ns
    grant_tool_approval(input_data, untrusted_input=untrusted_input,
                        named_tools=sorted(requested_auto - requested_require), approval="ask" if untrusted_input else "auto")
    policy = input_data["_runtime"]["tool_policy"]
    candidates = set(policy["auto_approve_tools"]) | set(policy["withheld_tools"])
    auto = set(policy["auto_approve_tools"]) & requested_auto - requested_require
    policy["auto_approve_tools"] = sorted(auto)
    policy["require_approval_tools"] = sorted(candidates - auto)


# The flow input that makes an agent read `context.messages` (basic-agent's
# `use_context` pin defaults to False; `include_context` is its alias, and
# wins when present, so both are set).
_CONTEXT_INPUT_KEYS = ("use_context", "include_context")


def apply_context_mode(input_data: Dict[str, Any], *, mode: str) -> Dict[str, Any]:
    """Make the automation's context mode the ONE history control (operator 2026-09-28).

    History is injected by the automation (growing occurrences, discussion
    seeds), so whether the target reads it is the automation's decision, not
    a target input frozen at creation: an old definition carrying
    `use_context: false` silently replayed NO history into a growing
    automation or a discussion. Growing and discussion → on; independent →
    off (it has no history to read). Returns the receipt recorded in the run
    as `_runtime.automation_context`: `{mode, use_context,
    target_use_context}` (the value the target input carried, or None).
    """
    if mode not in ("growing", "independent", "discussion"):
        raise ValueError(f"unknown automation context mode {mode!r}")
    use_context = mode != "independent"
    target_value = next((input_data[k] for k in _CONTEXT_INPUT_KEYS if k in input_data), None)
    input_data["use_context"] = use_context
    if "include_context" in input_data:
        input_data["include_context"] = use_context
    receipt = {"mode": mode, "use_context": use_context, "target_use_context": target_value}
    runtime_ns = input_data.get("_runtime") if isinstance(input_data.get("_runtime"), dict) else {}
    input_data["_runtime"] = {**runtime_ns, "automation_context": receipt}
    return receipt


def runs_in_foreign_session(definition: Dict[str, Any], automation_id: str) -> bool:
    """True for a growing automation whose occurrences run in another session (a wake's caller)."""
    from .models import automation_session_id

    return definition["context"]["mode"] == "growing" and definition["session_id"] != automation_session_id(automation_id)


def occurrence_session_kind(definition: Dict[str, Any], automation_id: str) -> str:
    """`chat` (a turn of the caller's conversation: a wake), `automation` (growing), `occurrence`."""
    if runs_in_foreign_session(definition, automation_id):
        return "chat"
    return "automation" if definition["context"]["mode"] == "growing" else "occurrence"


def occurrence_origin(turn: Turn, *, index: int, envelope: Dict[str, Any]) -> Dict[str, Any]:
    """`_meta.origin` of an occurrence (`core.run_origin`): `trigger` for a scheduled or event
    admission, `person` for a manual `run_now` (the owner asked). The actor is the automation's
    owner principal (`_meta.automation_owner`; None for automations created before 1038)."""
    meta = turn.run.vars.get("_meta") if isinstance(turn.run.vars.get("_meta"), dict) else {}
    owner = meta.get("automation_owner") if isinstance(meta.get("automation_owner"), str) else None
    source = f"{envelope['source_id']}@{envelope['source_version']}"
    manual = envelope["source_id"] == "manual"
    origin_run_id = turn.definition.get("origin_run_id")
    if origin_run_id and not manual:
        # A wake (backlog 1045): an agent scheduled this run.
        return origin_for(
            "agent",
            actor=owner or None,
            client="schedule_run",
            automation_id=turn.automation_id,
            occurrence_index=int(index),
            event_id=str(envelope["event_id"]),
            source=source,
            origin_run_id=str(origin_run_id),
            session_id=str(turn.definition.get("session_id") or "") or None,
        )
    return origin_for(
        "person" if manual else "trigger",
        actor=owner or None,
        client="automation.run_now" if manual else "automation",
        automation_id=turn.automation_id,
        occurrence_index=int(index),
        event_id=str(envelope["event_id"]),
        source=source,
    )


def build_prepared(
    turn: Turn,
    *,
    index: int,
    envelope: Dict[str, Any],
    first_run_id: str,
    inputs: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Freeze the occurrence's inputs (contract D `prepare_context`).

    Independent: a fresh session (the attempt-1 run id), no history injected.
    Growing: the automation's session, with its prior turns as
    `context.messages` through the strict history path (a missing seed or an
    unreadable history fails the admission instead of running without context),
    windowed to the most recent `HISTORY_REPLAY_MAX_TOKENS` tokens of whole
    turns; the window's report rides `_runtime.session_history`.
    Both: the context mode decides whether the target reads history
    (`apply_context_mode`), whatever the target's frozen `use_context` says.

    Email (framework backlog 0992 WP2): an `email.received@1` admission's
    messages become `input_data.trigger` (marked untrusted) and, for a target
    with a string `prompt`, a fixed untrusted frame appended to it
    (`abstractruntime.email.frame`); both are stored as artifacts and kept
    inline as refs (`_freeze_email_inputs`). Every occurrence gets the definition's
    pre-authorised recipients as `_runtime.email_allowed_recipients` and, when
    the runtime has one, its account binding as `_runtime.email_account` (both
    SET over whatever the target inputs carried).
    """
    from ..email.binding import EMAIL_ACCOUNT_KEY, EMAIL_ALLOWED_RECIPIENTS_KEY

    definition = turn.definition
    trigger_binding = definition["trigger"]
    try:
        untrusted = adapter_delivers_untrusted(get_trigger_adapter(trigger_binding["source_id"], trigger_binding["source_version"]))
    except Exception:  # noqa: BLE001 - an unknown source: treat its input as untrusted
        untrusted = True
    # Backlog 1045: a wake scheduled by a run that read untrusted input stays untrusted.
    untrusted = untrusted or bool(definition.get("untrusted_origin"))
    input_data = _render_prompt(definition["target"].get("input_data") or {}, envelope=envelope, index=index)
    if turn.occurrence_input_resolver is not None:
        # The host's per-occurrence inputs (e.g. the workspaces of a definition
        # that follows its owner's default, resolved NOW, not at creation).
        # Frozen with the rest below, so a replayed dispatch stays identical.
        # A failure fails the admission: never run on stale inputs silently.
        resolved = turn.occurrence_input_resolver(copy.deepcopy(definition), copy.deepcopy(input_data))
        if not isinstance(resolved, dict):
            raise ControllerSeamError(f"the occurrence input resolver returned {type(resolved).__name__}, not the input dict")
        input_data = resolved
    emails = (inputs or {}).get("emails")
    resolve_vars: list = []
    if isinstance(emails, list):
        resolve_vars = _freeze_email_inputs(turn, input_data, emails)
    _frame_connection_events(input_data, trigger_binding, envelope)
    approval = definition["policy"].get("tool_approval", "auto")
    named_policy = definition["policy"].get("tool_policy")
    if isinstance(named_policy, dict):
        apply_named_tool_policy(input_data, named_policy, untrusted_input=untrusted)
    elif approval == "auto" or untrusted:
        # Untrusted input ALWAYS gets a per-run policy, under "ask" too: without one the
        # executor's static defaults decide, and they auto-run network and sending tools.
        grant_tool_approval(
            input_data,
            untrusted_input=untrusted,
            named_tools=definition_untrusted_input_tools(definition),
            approval="ask" if approval != "auto" else "auto",
        )
    apply_context_mode(input_data, mode=definition["context"]["mode"])
    if definition["context"]["mode"] == "growing":
        from ..session_history import HISTORY_REPLAY_MAX_TOKENS, session_chat_messages

        messages = session_chat_messages(
            run_store=turn.run_store,
            ledger_store=turn.ledger_store,
            artifact_store=turn.artifact_store,
            session_id=definition["session_id"],
            # A wake running in its caller's session (backlog 1045) replays that whole
            # conversation; an automation's own session holds only its occurrences.
            automation_id=None if runs_in_foreign_session(definition, turn.automation_id) else turn.automation_id,
            max_tokens=definition["context"].get("growing", {}).get("max_tokens", HISTORY_REPLAY_MAX_TOKENS),
            strict=True,
        )
        context = input_data.get("context") if isinstance(input_data.get("context"), dict) else {}
        input_data["context"] = {**context, "messages": list(messages)}
        # The history window's receipt (ADR-0026: explicit and observable),
        # frozen with the inputs, so the occurrence run and its
        # `automation.admitted` record both say what was replayed and dropped.
        runtime_ns = input_data.get("_runtime") if isinstance(input_data.get("_runtime"), dict) else {}
        input_data["_runtime"] = {**runtime_ns, "session_history": {**messages.report, "strict": True,
                                  "session_kind": "chat" if runs_in_foreign_session(definition, turn.automation_id) else "automation"}}
        session_id = definition["session_id"]
    else:
        session_id = first_run_id
    runtime_ns = dict(input_data.get("_runtime")) if isinstance(input_data.get("_runtime"), dict) else {}
    runtime_ns[EMAIL_ALLOWED_RECIPIENTS_KEY] = definition_email_allowed_recipients(definition)
    # Backlog 1044: the occurrence acts for the mailbox its trigger reads (the primary otherwise).
    from ..email.binding import email_binding_for_trigger

    occurrence_binding = email_binding_for_trigger(turn.email_binding, trigger_binding)
    if occurrence_binding is not None:
        runtime_ns[EMAIL_ACCOUNT_KEY] = occurrence_binding.to_dict()
    input_data["_runtime"] = runtime_ns
    # The automation's title for templates (the send-email action's {automation_title}).
    meta_ns = dict(input_data.get("_meta")) if isinstance(input_data.get("_meta"), dict) else {}
    meta_ns["automation_title"] = definition["title"]
    # Backlog 1038: who or what started the occurrence (frozen with the inputs; the envelope
    # stays in the `automation.admitted` record, the origin only points at it).
    meta_ns[ORIGIN_KEY] = occurrence_origin(turn, index=index, envelope=envelope)
    input_data["_meta"] = meta_ns
    # Backlog 1039: the envelope as structured input (CloudEvents form), beside the prompt header.
    input_data["event"] = to_cloudevent(envelope)
    # The Flow contract: the trigger's data as flat, named inputs (per source; see
    # docs/automations.md "Occurrence inputs and outputs"). Message bodies stay artifacts.
    resolve_vars = _apply_named_inputs(turn, input_data, envelope, inputs=inputs, index=index,
                                       binding=occurrence_binding, trigger=trigger_binding, resolve_vars=resolve_vars)
    prepared = {
        "workflow_id": definition["target"]["workflow_id"],
        "session_id": session_id,
        "workspace_root": definition["workspace_root"],
        "input_data": input_data,
    }
    if resolve_vars:
        prepared[PREPARED_RESOLVE_VARS] = resolve_vars
    return prepared


NAMED_INPUT_ARTIFACT_KEYS = ("messages",)  # hold text written by other people: stored as artifacts


def occurrence_mailbox(binding: Any, trigger: Dict[str, Any], source_id: str) -> Optional[str]:
    """`mailbox` of an email occurrence: the bound mailbox's address, else its id; None otherwise."""
    if binding is not None:
        from ..email.binding import account_id_of_ref

        return str(getattr(binding, "address", "") or "") or account_id_of_ref(getattr(binding, "account_ref", None))
    if source_id == "email.received":
        return str((trigger.get("config") or {}).get("account") or "self")
    return None


def occurrence_named_inputs(envelope: Dict[str, Any], *, inputs: Optional[Dict[str, Any]], index: int,
                            mailbox: Optional[str]) -> Dict[str, Any]:
    """The source's named inputs (`adapter.occurrence_inputs`) for `envelope`, unfrozen (pure).

    The envelope's own source decides (a run-now of any automation is `manual@1`: nothing extra);
    a source without `occurrence_inputs` (a third-party one) gives none."""
    try:
        adapter = get_trigger_adapter(envelope["source_id"], envelope["source_version"])
    except Exception:  # noqa: BLE001 - an unknown source never reaches admission
        return {}
    build = getattr(adapter, "occurrence_inputs", None)
    if not callable(build):
        return {}
    return dict(build(payload=envelope.get("payload") or {}, inputs=inputs or {}, index=int(index), mailbox=mailbox) or {})


def freeze_named_inputs(named: Dict[str, Any], *, artifact_store: Any, run_id: Optional[str]) -> list:
    """Store the named inputs that hold inbound text (`NAMED_INPUT_ARTIFACT_KEYS`) as artifacts, in
    place; returns the keys to resolve in the run that receives them (`resolve_vars`)."""
    from ..storage.artifacts import artifact_ref

    keys: list = []
    for key in NAMED_INPUT_ARTIFACT_KEYS:
        if key in named:
            if artifact_store is None:
                raise ControllerSeamError("named inputs holding inbound text need the runtime's artifact store")
            meta = artifact_store.store_json(named[key], run_id=run_id, tags=dict(EMAIL_ARTIFACT_TAGS))
            named[key] = artifact_ref(meta.artifact_id)
            keys.append(key)
    return keys


def _apply_named_inputs(turn: Turn, input_data: Dict[str, Any], envelope: Dict[str, Any], *, inputs: Optional[Dict[str, Any]],
                        index: int, binding: Any, trigger: Dict[str, Any], resolve_vars: list) -> list:
    """SET the source's named inputs on the occurrence's inputs (see `occurrence_named_inputs`).
    `messages` (mail bodies) is stored as an artifact like `input_data.trigger.emails`: the
    controller's records keep a ref and only the occurrence resolves it."""
    named = occurrence_named_inputs(envelope, inputs=inputs, index=index,
                                    mailbox=occurrence_mailbox(binding, trigger, envelope["source_id"]))
    for key in freeze_named_inputs(named, artifact_store=turn.artifact_store, run_id=turn.automation_id):
        if key not in resolve_vars:
            resolve_vars = [*resolve_vars, key]
    input_data.update(named)
    return resolve_vars


def _frame_connection_events(input_data: Dict[str, Any], binding: Dict[str, Any], envelope: Dict[str, Any]) -> None:
    """A connection-bound source's events (feed items, webhook calls) reach a string `prompt`
    inside the fixed untrusted frame (`triggers.event_frame`); a target that reads structured
    input has them in `input_data.event.data.events` too."""
    from ..triggers.connections import uses_connection_store
    from ..triggers.event_frame import connection_events_frame

    try:
        adapter = get_trigger_adapter(binding["source_id"], binding["source_version"])
    except Exception:  # noqa: BLE001 - an unknown source never reaches admission
        return
    if not uses_connection_store(getattr(adapter, "descriptor", None) or {}):
        return
    events = (envelope.get("payload") or {}).get("events")
    if isinstance(input_data.get("prompt"), str) and isinstance(events, list) and events:
        ref = f"{binding['source_id']}@{binding['source_version']}"
        input_data["prompt"] = f"{input_data['prompt']}\n\n{connection_events_frame(ref, events)}"


# `prepared[PREPARED_RESOLVE_VARS]`: top-level input keys whose values hold artifact refs that
# only the occurrence run resolves (START_SUBWORKFLOW `resolve_vars`), so the controller's
# records never carry the content (inbound email bodies and the framed prompt).
PREPARED_RESOLVE_VARS = "resolve_vars"
EMAIL_ARTIFACT_TAGS = {"kind": "automation_email_input", "source": "email.received@1"}


def _freeze_email_inputs(turn: Turn, input_data: Dict[str, Any], emails: list) -> list:
    """Store an email admission's messages and framed prompt as artifacts; refs stay inline.

    `input_data.trigger` keeps its metadata (`source`, `content_trust`, `notice`, `count`) and
    `emails` becomes an artifact ref; a string `prompt` becomes a ref to the prompt with the
    untrusted frame appended (a fresh boundary token per occurrence). The `automation.admitted`
    record and `pending_occurrence` therefore carry refs, never bodies; the occurrence run
    resolves them when it starts. Returns the keys to resolve there.
    """
    from ..email.frame import email_frame, email_trigger_input, new_boundary
    from ..storage.artifacts import artifact_ref

    store = turn.artifact_store
    if store is None:
        raise ControllerSeamError(
            "an email-triggered occurrence needs the runtime's artifact store (message bodies are stored "
            "as artifacts, never inline in the ledger); create the Runtime with artifact_store=..."
        )
    trigger = email_trigger_input(emails)
    meta = store.store_json(trigger["emails"], run_id=turn.automation_id, tags=dict(EMAIL_ARTIFACT_TAGS))
    trigger["emails"] = artifact_ref(meta.artifact_id)
    input_data["trigger"] = trigger
    keys = ["trigger"]
    if isinstance(input_data.get("prompt"), str):
        framed = f"{input_data['prompt']}\n\n{email_frame(emails, boundary=new_boundary())}"
        meta = store.store_text(framed, run_id=turn.automation_id, tags=dict(EMAIL_ARTIFACT_TAGS))
        input_data["prompt"] = artifact_ref(meta.artifact_id)
        keys.append("prompt")
    return keys


def admit(turn: Turn) -> str:
    """Admit a due occurrence (`prepare`), resume in-flight work (`dispatch`), or re-arm (`rearm`).

    Admission happens only for (a) a due scheduled tick computed from persisted
    state while not paused, or (b) a persisted `manual_pending`.
    """
    turn.reconcile()
    definition, state = turn.definition, turn.state
    pending = state.get("pending_occurrence")
    if pending is not None:
        if pending.get("stop_requested") and pending.get("phase") != "dispatched":
            complete_occurrence(turn, status="cancelled", outcome=None, node_id="admit")
            return "rearm"
        if pending.get("phase") == "backoff" and not _due(turn.now, pending.get("retry_at")):
            return "rearm"
        return "dispatch"  # a pending `prepare_error` is completed by `record_outcome` (dispatch skips it)

    binding = definition["trigger"]
    index = int(state.get("next_index") or 1)
    revision = int(definition["revision"])
    manual = state.get("manual_pending")
    coalesced = None
    trigger_update: Dict[str, Any] = {}
    inputs: Optional[Dict[str, Any]] = None
    if manual:
        command_id = str(manual["command_id"])
        manual_adapter = get_trigger_adapter("manual", 1)
        envelope = manual_adapter.normalize(
            binding, event_id=manual_event_id(command_id), fired_at=turn.now, payload={"command_id": command_id}
        )
        first_run_id = occurrence_run_id(turn.automation_id, revision=revision, index=index, command_id=command_id)
    else:
        if state.get("paused") or definition.get("archived_at"):
            return "rearm"
        adapter = get_trigger_adapter(binding["source_id"], binding["source_version"])
        events = source_events(turn, adapter, state)
        if events is not None:
            admission = adapter.admit(binding, state=trigger_state_of(state), now=turn.now, events=events)
        else:
            admission = adapter.admit(binding, state=trigger_state_of(state), now=turn.now)
        if admission is None:
            return "rearm"
        inputs = admission.get("inputs")
        command_id = None
        envelope = adapter.normalize(
            binding, event_id=admission["event_id"], fired_at=admission["fired_at"], payload=admission["payload"]
        )
        # Backlog 1039: a source that normalizes without the CloudEvents attributes (schedule@1,
        # frozen; third-party sources) still records them.
        envelope = ensure_cloudevent_attributes(
            dict(envelope), trust="untrusted" if adapter_delivers_untrusted(adapter) else "trusted"
        )
        trigger_update = dict(admission["state"])
        coalesced = admission.get("coalesced")
        first_run_id = occurrence_run_id(turn.automation_id, revision=revision, index=index)

    prepare_error: Optional[Dict[str, Any]] = None
    try:
        prepared = build_prepared(turn, index=index, envelope=envelope, first_run_id=first_run_id, inputs=inputs)
    except Exception as exc:  # noqa: BLE001 - any failure to prepare THIS run fails this run (R1)
        # The host's input resolver, a missing artifact store, an unreadable growing history...:
        # the run is admitted (its tick is consumed, so the next scheduled time tries again) and
        # completed failed by `record_outcome`; nothing of it is dispatched.
        prepared = {
            "workflow_id": definition["target"]["workflow_id"],
            "session_id": first_run_id,
            "workspace_root": definition["workspace_root"],
            "input_data": {},
        }
        prepare_error = {"error": PREPARE_FAILED_REASON, "error_detail": f"{type(exc).__name__}: {exc}"}
    new_pending = {
        "run_id": first_run_id,
        "index": index,
        "attempt": 1,
        "event_id": envelope["event_id"],
        "revision": revision,
        "envelope": envelope,
        "phase": "admitted",
        "command_id": command_id,
        "prepared": prepared,
        "retry": copy.deepcopy(definition["policy"]["retry"]),
        "session_kind": occurrence_session_kind(definition, turn.automation_id),
        "stop_requested": False,
        **({PREPARE_ERROR_KEY: prepare_error} if prepare_error else {}),
    }
    if coalesced:
        append_observation(
            turn.run,
            ledger_store=turn.ledger_store,
            name="automation.coalesced",
            key=record_key("automation.coalesced", turn.automation_id, envelope["event_id"]),
            fields={**coalesced, "event_id": envelope["event_id"]},
            at=turn.now,
            node_id="admit",
        )
    turn.decide(
        "automation.admitted",
        index,
        fields={
            "run_id": first_run_id,
            "index": index,
            "attempt": 1,
            "event_id": envelope["event_id"],
            "trigger_envelope": envelope,
            "prepared": prepared,
        },
        state={
            **trigger_update,
            "pending_occurrence": new_pending,
            "next_index": index + 1,
            "manual_pending": None,
        },
        node_id="admit",
    )
    return "prepare"


# --- prepare_context ----------------------------------------------------------------------


def prepare_context(turn: Turn) -> None:
    """Check the frozen inputs of the pending occurrence resolve (strictly)."""
    turn.reconcile()
    pending = turn.state.get("pending_occurrence")
    if pending is None:
        raise ControllerSeamError("prepare_context reached without a pending occurrence")
    if pending.get(PREPARE_ERROR_KEY):
        return
    try:
        resolve_strict(pending["prepared"], artifact_store=turn.artifact_store)
    except Exception as exc:  # noqa: BLE001 - its frozen inputs are unreadable: THIS run fails (R1)
        _fail_preparation(turn, pending, INPUTS_UNREADABLE_REASON, exc, node_id="prepare_context")


PREPARE_ERROR_KEY = "prepare_error"  # `pending_occurrence[...]`: `{error, error_detail}` of a run that could not be prepared
PREPARE_FAILED_REASON = "This run could not be prepared."
INPUTS_UNREADABLE_REASON = "This run's inputs could not be read."
DISPATCH_FAILED_REASON = "This run could not be started."
CHILD_MISSING_REASON = "This run was started, but its record cannot be found."
CHILD_ID_MISMATCH_REASON = "This run was started under another id."


def _fail_preparation(turn: Turn, pending: Dict[str, Any], reason: str, exc: BaseException, *, node_id: str) -> None:
    """Record (one decision, replay-safe) that THIS run cannot be prepared: `record_outcome`
    completes it failed; `dispatch` starts nothing for it."""
    turn.decide(
        "automation.prepare_failed",
        int(pending["index"]),
        fields={"run_id": pending["run_id"], "index": int(pending["index"]), "error": reason,
                "error_detail": f"{type(exc).__name__}: {exc}"},
        state={"pending_occurrence": {**pending, PREPARE_ERROR_KEY: {"error": reason, "error_detail": f"{type(exc).__name__}: {exc}"}}},
        node_id=node_id,
    )


# --- dispatch --------------------------------------------------------------------------------


def _occurrence_vars(pending: Dict[str, Any], prepared: Dict[str, Any], *, automation_id: str) -> Dict[str, Any]:
    """The child's vars, built ONLY from what was frozen at admission.

    A replayed dispatch must send byte-identical creation vars (create-if-absent
    compares a digest of them), so nothing here may come from the current
    definition, the clock or a re-rendering.
    """
    child_vars = copy.deepcopy(prepared["input_data"])
    meta = child_vars.get("_meta") if isinstance(child_vars.get("_meta"), dict) else {}
    meta["occurrence"] = {
        "automation_id": automation_id,
        "occurrence_index": int(pending["index"]),
        "attempt": int(pending["attempt"]),
        "event_id": pending["event_id"],
        "revision": int(pending["revision"]),
        "role": "occurrence",
        "session_kind": pending["session_kind"],
        "fired_at": pending["envelope"]["fired_at"],
        "trigger_envelope": pending["envelope"],
    }
    child_vars["_meta"] = meta
    child_vars["workspace_root"] = prepared["workspace_root"]
    return child_vars


def dispatch(turn: Turn) -> Optional[Effect]:
    """Record the dispatch of the current attempt and start (or re-attach to) its child; None (no
    effect) for a run that could not be prepared (`record_outcome` completes it failed)."""
    turn.reconcile()
    state = turn.state
    pending = state.get("pending_occurrence")
    if pending is None:
        raise ControllerSeamError("dispatch reached without a pending occurrence")
    if pending.get(PREPARE_ERROR_KEY):
        return None
    if pending["phase"] != "dispatched":
        child_id = occurrence_run_id(
            turn.automation_id,
            revision=pending["revision"],
            index=pending["index"],
            attempt=pending["attempt"],
            command_id=pending.get("command_id"),
        )
        turn.decide(
            "automation.dispatched",
            child_id,
            fields={"run_id": child_id, "index": pending["index"], "attempt": pending["attempt"]},
            state={"pending_occurrence": {**pending, "phase": "dispatched", "run_id": child_id, "retry_at": None}},
            node_id="dispatch",
        )
        pending = turn.state["pending_occurrence"]
    raw = pending["prepared"]
    raw_input = raw.get("input_data") if isinstance(raw.get("input_data"), dict) else {}
    held_keys = [k for k in (raw.get(PREPARED_RESOLVE_VARS) or []) if isinstance(k, str) and k in raw_input]
    # Keys the occurrence run resolves itself stay refs here: the dispatch effect (ledger, node
    # traces) never carries inbound email content.
    visible = {**raw, "input_data": {k: v for k, v in raw_input.items() if k not in held_keys}}
    try:
        prepared = resolve_strict(visible, artifact_store=turn.artifact_store)
    except Exception as exc:  # noqa: BLE001 - its frozen inputs are unreadable: THIS run fails (R1)
        _fail_preparation(turn, pending, INPUTS_UNREADABLE_REASON, exc, node_id="dispatch")
        return None
    child_vars = _occurrence_vars(pending, prepared, automation_id=turn.automation_id)
    for key in held_keys:
        child_vars[key] = copy.deepcopy(raw_input[key])
    payload: Dict[str, Any] = {
        "workflow_id": prepared["workflow_id"],
        "vars": child_vars,
        "session_id": prepared["session_id"],
        "run_id": pending["run_id"],
        "async": True,
        "wait": True,
        # The runtime's one failure absorption: a failed dispatch lands in DISPATCH_RESULT_KEY
        # (`absorbed_failure` + its typed `details`) and the controller goes on to
        # `record_outcome`, which fails THIS occurrence when the child could not start.
        "_absorb_failure": True,
    }
    if held_keys:
        payload["resolve_vars"] = sorted(held_keys)
    return Effect(type=EffectType.START_SUBWORKFLOW, payload=payload, result_key=DISPATCH_RESULT_KEY)


# --- record_outcome ------------------------------------------------------------------------------


def complete_occurrence(turn: Turn, *, status: str, outcome: Optional[Dict[str, Any]], node_id: str,
                        quiet: bool = False, extra_state: Optional[Dict[str, Any]] = None,
                        child: Any = None) -> Dict[str, Any]:
    """The single `automation.completed` decision (and attention allocation) of an occurrence.

    A failed one records its reason as `error`. `quiet`: no attention item (nobody is notified
    or mailed), for an occurrence closed long after the fact (`commands._revive`). `extra_state`:
    more state set by the same decision (a pause with its cause)."""
    definition, state = turn.definition, turn.state
    pending = state["pending_occurrence"]
    attention = None
    notify = None
    seq = int(state.get("attention_seq") or 0)
    delivery = definition_notify(definition)
    email_result = "email" in delivery["channels"] and status == "completed"
    if status == "completed" and outcome is not None:
        notify = notify_payload(True if email_result else outcome.get("notify"), title=definition["title"], answer=outcome.get("answer") or "")
        if notify is None and delivery.get("always"):
            # `notify.always` (a note wake, backlog 1045): the occurrence reaches the person whatever
            # it answered; title = the definition's notify title, body = the answer, else the note.
            answer = str(outcome.get("answer") or "").strip()
            notify = notify_payload(
                {"title": delivery.get("title") or definition["title"], "body": answer or delivery.get("body") or ""},
                title=definition["title"],
                answer=answer,
            )
        if notify is not None:
            seq += 1
            attention = {"kind": "notify", "seq": seq, **notify}
    elif status == "failed" and not quiet:
        seq += 1
        body = str((outcome or {}).get("error") or "The occurrence failed.")  # whole (root ADR 0054)
        attention = {"kind": "failure", "seq": seq, "title": f"{definition['title']} failed", "body": body}
    if attention is not None:
        # Where the item is delivered (schema v2 `notify.channels`): "email" asks the host's
        # notification dispatcher to mail the owner (framework backlog 0992 B5/C5).
        attention["channels"] = list(delivery["channels"])
        if email_result:
            attention["email_result"] = str((outcome or {}).get("answer") or "")
            attention["recipients"] = list(delivery.get("recipients", ["self"]))
    last_outcome = {
        "run_id": pending["run_id"],
        "index": int(pending["index"]),
        "status": status,
        "attempts": int(pending["attempt"]),
        "finished_at": turn.now,
        # The card's facts (`outcome_is_recorded`): bounded values only, never a body.
        "fired_at": (pending.get("envelope") or {}).get("fired_at"),
        "notify": card_notify(notify),
        "not_started": bool((outcome or {}).get("not_started")),
    }
    decided = turn.decide(
        "automation.completed",
        int(pending["index"]),
        fields={
            "run_id": pending["run_id"],
            "index": int(pending["index"]),
            "status": status,
            "attempts": int(pending["attempt"]),
            "finished_at": turn.now,
            "notify": notify,
            "attention": attention,
            **({"error": str((outcome or {}).get("error") or "The occurrence failed.")} if status == "failed" else {}),
            # The raw technical text behind a plain `error`, when the caller has one.
            **({"error_detail": str(outcome["error_detail"])} if status == "failed" and (outcome or {}).get("error_detail") else {}),
            # A run that never started (no run exists for it: its run routes answer 404).
            **({"not_started": True} if (outcome or {}).get("not_started") else {}),
        },
        # A one-shot automation (a wake, backlog 1045) ends after its occurrence, whatever its source.
        state={"pending_occurrence": None, "last_outcome": last_outcome, "attention_seq": seq,
               **({"exhausted": True} if definition.get("one_shot") else {}), **(extra_state or {})},
        node_id=node_id,
    )
    if child is not None:
        record_occurrence_excerpt(turn, child, outcome)
    return decided


# --- what a list card reads of `last_outcome` -------------------------------------------------
# `complete_occurrence` writes `last_outcome` = {run_id, index, status, attempts, finished_at,
# fired_at, notify, not_started} through the completing decision's delta. Every value is bounded:
# `notify` is `card_notify(...)`, never a notification body (the notification itself, whole, is
# the completed record's own `notify` / `attention` fields; where the answer is stored is the
# table in docs/automations.md, "What a list card reads").


def card_notify(notify: Optional[Mapping[str, Any]]) -> Optional[Dict[str, str]]:
    """What a list card carries of an occurrence's notification: `{title}` (at most
    `NOTIFY_TITLE_MAX` characters), None when the occurrence was quiet. Never the body: with `notify: true` the body
    is the whole answer, which a card shows as its excerpt (`occurrence_excerpt`) and the
    occurrence page and attention items serve in full."""
    if not isinstance(notify, Mapping):
        return None
    return {"title": str(notify.get("title") or "")[:NOTIFY_TITLE_MAX]}


def outcome_is_recorded(last_outcome: Any) -> bool:
    """Whether `last_outcome` carries a list card's facts, as `complete_occurrence` of this
    runtime writes it: `fired_at` is the marker. A `last_outcome` written by AbstractRuntime
    0.25.0 or earlier lacks it; a reader then reads the ledger, never a stale card."""
    return isinstance(last_outcome, Mapping) and "fired_at" in last_outcome and isinstance(last_outcome.get("index"), int)


def record_occurrence_excerpt(turn: Turn, child: Any, outcome: Optional[Dict[str, Any]]) -> None:
    """`occurrence_excerpt` = `{run_id, excerpt, context_used_tokens}` of the run that just completed
    (declared with the state's fields: `models.AutomationState`). Saved in the controller's state
    AFTER the decision, outside any delta, so in no decision record (this release adds no copy
    of the answer to the ledger; docs/automations.md lists where the answer is stored). A crash before this save leaves the previous run's excerpt (another run id) or
    none: a reader then reads the run. Readers serve it only for that run id and only while the
    run exists; it stays in the state file until the next completion replaces it (nothing in
    the runtime deletes occurrence runs, so no other moment removes it)."""
    turn.state[OCCURRENCE_EXCERPT_KEY] = {
        "run_id": str(child.run_id),
        "excerpt": str((outcome or {}).get("answer") or "")[:EXCERPT_MAX],
        "context_used_tokens": context_used_tokens(child),
    }
    turn.run_store.save(turn.run)


#: Controller state key of `record_occurrence_excerpt` (one writer: the completing controller).
OCCURRENCE_EXCERPT_KEY = "occurrence_excerpt"


def workflow_not_installed_reason(workflow_id: Any) -> str:
    return (
        f"This run could not start: its workflow ({workflow_id}) is no longer installed. "
        "Edit the automation to choose a workflow that is installed."
    )


def start_failure_reason(details: Dict[str, Any], *, message: str) -> str:
    """The failed attempt's reason, decided by the typed `details.start_failure` (never the text)."""
    code = details.get(START_FAILURE_KEY)
    workflow_id = details.get("workflow_id") or "?"
    if code == START_FAILURE_WORKFLOW_NOT_FOUND:
        return workflow_not_installed_reason(workflow_id)
    if code == START_FAILURE_WORKFLOW_NOT_ALLOWED:
        return "This run could not start: its workflow is not allowed any more. Edit the automation to choose another workflow."
    if code == START_FAILURE_INPUTS_UNRESOLVABLE:
        return INPUTS_UNREADABLE_REASON
    return DISPATCH_FAILED_REASON


def record_outcome(turn: Turn) -> str:
    """Read the child's terminal state; retry (`next` after scheduling) or complete (`next`).

    Returns `dispatch` when the child is not terminal yet (the controller was
    resumed early): dispatch re-attaches to the same child and waits again.
    """
    turn.reconcile()
    state = turn.state
    pending = state.get("pending_occurrence")
    if isinstance(pending, dict) and pending.get(PREPARE_ERROR_KEY):
        # Could not be prepared (`admit`, `prepare_context`, `dispatch`): THIS run fails, no retry
        # (the same inputs would fail the same way); the automation goes on (R1).
        complete_occurrence(turn, status="failed", outcome={"success": False, **pending[PREPARE_ERROR_KEY]}, node_id="record_outcome")
        return "next"
    if pending is None or pending.get("phase") != "dispatched":
        return "next"  # already recorded (a replayed step)
    completed_child: Any = None  # the occurrence's run, when it was read terminal
    delivered = turn.run.vars.get("_temp", {}).get("automation_dispatch") if isinstance(turn.run.vars.get("_temp"), dict) else None
    absorbed = delivered.get("absorbed_failure") if isinstance(delivered, dict) else None
    details = delivered.get("details") if isinstance(delivered, dict) and isinstance(delivered.get("details"), dict) else {}
    if isinstance(delivered, dict) and delivered.get("sub_run_id") not in (None, pending["run_id"]):
        # The runtime started the child under another id: THIS run fails (its retry setting applies).
        outcome: Dict[str, Any] = {"success": False, "error": CHILD_ID_MISMATCH_REASON, "error_detail": (
            f"START_SUBWORKFLOW started {delivered.get('sub_run_id')} instead of the deterministic "
            f"occurrence id {pending['run_id']}: this runtime ignores START_SUBWORKFLOW.payload.run_id")}
        cancelled = bool(pending.get("stop_requested"))
    elif absorbed is not None and details.get(START_FAILURE_KEY):
        # Its workflow is not installed / not allowed, or its inputs could not be resolved: the run
        # fails once, no retry inside it (the same frozen target would fail the same way), with its
        # attention item. No pause: the automation stays active and the next scheduled time tries
        # again (R1: only a person deactivates an automation).
        # The plain sentence for the person; the raw text (the host's message) aside.
        outcome = {"success": False, "error": start_failure_reason(details, message=str(absorbed)), "error_detail": str(absorbed)}
        status = "cancelled" if pending.get("stop_requested") else "failed"
        complete_occurrence(turn, status=status, outcome=outcome, node_id="record_outcome")
        return "next"
    elif absorbed is not None:
        # The dispatch failed for another reason (a store, the registry, the host): THIS run fails
        # (its retry setting applies); the automation goes on.
        outcome = {"success": False, "error": DISPATCH_FAILED_REASON, "error_detail": str(absorbed)}
        cancelled = bool(pending.get("stop_requested"))
    else:
        child = turn.run_store.load(pending["run_id"])
        if child is None:
            outcome = {"success": False, "error": CHILD_MISSING_REASON,
                       "error_detail": f"occurrence run {pending['run_id']} does not exist after dispatch"}
            cancelled = bool(pending.get("stop_requested"))
        else:
            if child.status not in TERMINAL:
                return "dispatch"
            outcome = normalize_occurrence_output(child, artifact_store=turn.artifact_store)
            completed_child = child
            if outcome["success"]:
                complete_occurrence(turn, status="completed", outcome=outcome, node_id="record_outcome", child=child)
                return "next"
            cancelled = child.status == RunStatus.CANCELLED or bool(pending.get("stop_requested"))
    if cancelled:
        complete_occurrence(turn, status="cancelled", outcome=outcome, node_id="record_outcome", child=completed_child)
        return "next"
    retry = pending.get("retry") or {"max_attempts": 1}
    attempt = int(pending["attempt"])
    # Paused: a SCHEDULED occurrence gets no further attempt (N3); a manual one (run_now,
    # allowed while paused, `command_id` set) keeps its retries.
    retry_blocked = bool(state.get("paused")) and pending.get("command_id") is None
    if attempt < int(retry["max_attempts"]) and not retry_blocked:
        retry_at = add_delay(turn.now, backoff_delay({"retry": retry}, attempt))
        turn.decide(
            "automation.retry_scheduled",
            pending["run_id"],
            fields={
                "run_id": pending["run_id"],
                "index": int(pending["index"]),
                "attempt": attempt,
                "error": outcome.get("error"),
                **({"error_detail": outcome["error_detail"]} if outcome.get("error_detail") else {}),
                "retry_at": retry_at,
            },
            state={"pending_occurrence": {**pending, "attempt": attempt + 1, "phase": "backoff", "retry_at": retry_at}},
            node_id="record_outcome",
        )
        return "next"
    complete_occurrence(turn, status="failed", outcome=outcome, node_id="record_outcome", child=completed_child)
    return "next"


def next_step(turn: Turn) -> None:
    """Drop the transient dispatch result before the next cycle."""
    temp = turn.run.vars.get("_temp")
    if isinstance(temp, dict):
        temp.pop("automation_dispatch", None)


# --- projection for readers ------------------------------------------------------------

_PHASE_STATUS = {"admitted": "admitted", "dispatched": "running", "backoff": "backoff"}


def occurrence_in_flight(phase: str, attempt: int) -> Optional[Tuple[str, int]]:
    """`(status, attempts)` a reader shows of an occurrence in flight, or None for an unknown phase.
    `phase` is `pending_occurrence.phase` (set by the `automation.admitted`, `.dispatched` and
    `.retry_scheduled` records) and `attempt` its `attempt`: the attempt dispatched, or during a
    backoff the NEXT one (one past the attempt that failed). `attempts` is 1 when admitted, the
    dispatched attempt while running, still the failed attempt during the backoff. The state's
    card (`service._card_from_state`) reads it; the ledger's fold (`_fold_occurrence_record`) uses
    it for the admitted and dispatched records and keeps the failed attempt on a retry's record, so
    the two cross-check (the conftest card invariant, `test_attempts_during_a_backoff`)."""
    status = _PHASE_STATUS.get(str(phase))
    if status is None:
        return None
    return status, (1 if status == "admitted" else attempt - 1 if status == "backoff" else attempt)


def current_occurrence(run: RunState) -> Optional[Dict[str, Any]]:
    """`{index, run_id, attempt, status: admitted|running|backoff}` of the occurrence in flight, or None."""
    pending = (((run.vars or {}).get("_runtime") or {}).get("automation") or {}).get("pending_occurrence")
    if not isinstance(pending, dict):
        return None
    return {
        "index": int(pending["index"]),
        "run_id": pending.get("run_id"),
        "attempt": int(pending.get("attempt") or 1),
        "status": _PHASE_STATUS.get(str(pending.get("phase")), str(pending.get("phase"))),
    }


def next_fire_at(run: RunState, *, now: Optional[str] = None) -> Optional[str]:
    """When the next occurrence will be admitted, as the controller will decide it.

    - Parked on its wake wait: the wait's deadline (the next tick, or the retry
      time during backoff).
    - Otherwise (an occurrence running, or the controller between steps): the
      trigger adapter's own answer on the persisted cursor — the next grid
      tick if it is still ahead, else the tick a coalesced admission will
      fire as soon as the running occurrence ends (`admit` at `now`). No
      schedule arithmetic lives outside the adapter.
    - None for a manual trigger, an exhausted schedule, or an automation that
      is not active (paused, archived, completed, failed).
    """
    from .models import automation_status

    if automation_status(run) != "active":
        return None
    waiting = run.waiting
    if run.status == RunStatus.WAITING and waiting is not None and waiting.wait_key == wake_wait_key(run.run_id):
        return waiting.until or None
    definition, state = definition_of(run), state_of(run)
    pending = state.get("pending_occurrence")
    if isinstance(pending, dict) and pending.get("phase") == "backoff":
        return pending.get("retry_at")
    binding = definition["trigger"]
    adapter = get_trigger_adapter(binding["source_id"], binding["source_version"])
    if adapter_kind(adapter) == "event":
        return None  # runs when mail arrives (after its batch interval), not at a clock time
    at = now or _now_iso()
    trigger_state = trigger_state_of(state)
    wait = adapter.prepare(binding, state=trigger_state, now=at)
    if wait["kind"] != "until":
        return None
    if not _due(at, wait["until"]):
        return wait["until"]
    admission = adapter.admit(binding, state=trigger_state, now=at)
    return admission["fired_at"] if admission is not None else wait["until"]


__all__ = [
    "ControllerSeamError",
    "adapter_delivers_untrusted",
    "adapter_kind",
    "source_events",
    "apply_context_mode",
    "current_occurrence",
    "next_fire_at",
    "DISPATCH_RESULT_KEY",
    "Turn",
    "admit",
    "build_prepared",
    "card_notify",
    "complete_occurrence",
    "dispatch",
    "occurrence_in_flight",
    "outcome_is_recorded",
    "record_occurrence_excerpt",
    "OCCURRENCE_EXCERPT_KEY",
    "next_step",
    "prepare_context",
    "read_definition",
    "record_outcome",
    "wait_decision",
    "wake_effect",
]
