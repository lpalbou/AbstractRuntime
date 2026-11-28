"""Automation commands (contract A/D, C8, C16): the ONE applier.

`apply_automation_command` applies `automation.revise | pause | resume | run_now
| stop_current | archive | unarchive` under the automation's `run_mutation_lock`, through
the decision protocol (`automations.ledger`): reconcile, exact key lookup of
`automation:command_result:<automation_id>:<command_id>`, decide from persisted
state (including `expected_revision`), append the decision, apply it, save.

The `automation.command_result` record IS the decision (its `delta` is the
applied change; a rejection has an empty delta). Replaying a command id returns
the recorded result and re-runs only the idempotent follow-ups (observation
record, controller wake, child cancellation), so a crash after the decision
never loses them. Domain rejections are returned, never raised.

Semantics:
- pause: gates SCHEDULED admission (never the runtime pause gate); an attempt
  already running finishes, but no retry follows while paused: an occurrence
  waiting in retry backoff is cancelled (quiet), and a scheduled attempt that
  fails while paused completes `failed` without a retry. run_now stays allowed
  (a manual occurrence started while paused keeps its retries).
- resume: re-arms the trigger at the first tick after now; never fires. On a
  `failed` automation (its controller ended abnormally) it also closes the
  occurrence the controller died on and revives the controller (`_revive`).
- revise is accepted on a `failed` automation too (applied when it is resumed).
- run_now: records `manual_pending` (admitted at the controller's next
  boundary); rejected `automation_busy` while an occurrence or a manual run is
  pending, `invalid_state` when archived or exhausted. No queue.
- revise: commits the next revision now; the controller activates it at its
  next boundary; a changed trigger gets a new binding id and is re-armed so no
  past tick fires; an admitted occurrence keeps its frozen inputs.
- stop_current: cancels the current occurrence tree (or its backoff); it
  completes `cancelled` (quiet).
- archive: no further admission; the current occurrence finishes; history kept.
- unarchive: clears `archived_at` and brings the automation back PAUSED (resume
  re-arms it). A controller that ended because it was archived is revived at
  `read_definition` and parks on its wake wait; an exhausted or failed one keeps
  its terminal status (only the archive mark is lifted). History is untouched.
Repeats of an already-true state (pause while paused, ...) are applied no-ops.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, Optional

from ..core.models import RunStatus, WaitReason
from ..triggers.protocol import format_timestamp
from ..triggers.registry import get_trigger_adapter
from .consumers import invalidate_active_consumers
from .ledger import (
    append_observation,
    commit_decision,
    definition_of,
    find_by_idempotency_key,
    reconcile,
    record_key,
    record_payload,
    state_of,
)
from .models import AutomationError, revise_definition, trigger_changed, trigger_state_of, wake_wait_key

AUTOMATION_COMMAND_TYPES = (
    "automation.revise",
    "automation.pause",
    "automation.resume",
    "automation.run_now",
    "automation.stop_current",
    "automation.archive",
    "automation.unarchive",
)


def _now() -> str:
    from datetime import datetime, timezone

    return format_timestamp(datetime.now(timezone.utc))


def _reject(reason_code: str, message: str, **extra: Any) -> Dict[str, Any]:
    return {"status": "rejected", "error": {"reason_code": reason_code, "message": message, **extra}}


def _decide(
    run: Any,
    command_type: str,
    payload: Dict[str, Any],
    *,
    now: str,
    expected_revision: Optional[int],
    has_event_inbox: bool = True,
    connection_check: Any = None,
) -> Dict[str, Any]:
    """`{"delta": ...}` (the state change to apply) or a rejection."""
    definition, state = definition_of(run), state_of(run)
    archived = bool(definition.get("archived_at"))
    if expected_revision is not None and int(expected_revision) != int(definition["revision"]):
        return _reject(
            "revision_conflict",
            f"Automation is at revision {definition['revision']}, not {expected_revision}.",
            field="expected_revision",
        )
    terminal = run.status in (RunStatus.COMPLETED, RunStatus.FAILED, RunStatus.CANCELLED)
    # The controller itself ended abnormally (status `failed`): it can be revised, and resumed
    # (revived from now, `_revive`). A completed one (exhausted) cannot.
    stopped = run.status in (RunStatus.FAILED, RunStatus.CANCELLED)

    if command_type == "automation.pause":
        if archived or terminal:
            return _reject("invalid_state", "An archived or finished automation cannot be paused.")
        pause_state: Dict[str, Any] = {"paused": True}
        pending = state.get("pending_occurrence")
        if not state.get("paused") and isinstance(pending, dict) and pending.get("phase") == "backoff":
            # A retry only waiting for its backoff never starts after a pause (N3): the
            # occurrence is cancelled at the controller's next boundary, like stop_current.
            pause_state["pending_occurrence"] = {**pending, "stop_requested": True}
        return {"delta": {"state": pause_state}}

    if command_type == "automation.resume":
        if archived or (terminal and not stopped):
            return _reject("invalid_state", "An archived or finished automation cannot be resumed.")
        if not state.get("paused") and not stopped:
            return {"delta": {}}
        rearmed = _rearmed(definition, state, now=now)
        if stopped and _nothing_left(definition, state, rearmed):
            return _reject("invalid_state", "This automation has nothing left to run (its schedule is over); it cannot be turned back on.")
        return {"delta": {"state": {**rearmed, "paused": False}}}

    if command_type == "automation.run_now":
        if archived or terminal or state.get("exhausted"):
            return _reject("invalid_state", "An archived, finished or exhausted automation cannot run.")
        if state.get("pending_occurrence") is not None or state.get("manual_pending") is not None:
            return _reject("automation_busy", "An occurrence is already running or waiting to run.")
        return {"delta": {"state": {"manual_pending": {"command_id": payload["_command_id"]}}}}

    if command_type == "automation.stop_current":
        pending = state.get("pending_occurrence")
        if pending is None:
            return _reject("invalid_state", "No occurrence is running.")
        return {"delta": {"state": {"pending_occurrence": {**pending, "stop_requested": True}}}}

    if command_type == "automation.archive":
        if archived:
            return {"delta": {}}
        return {"delta": {"definition": {**copy.deepcopy(definition), "archived_at": now}}}

    if command_type == "automation.unarchive":
        if not archived:
            return {"delta": {}}
        delta_u: Dict[str, Any] = {"definition": {**copy.deepcopy(definition), "archived_at": None}}
        if not state.get("exhausted") and run.status not in (RunStatus.FAILED, RunStatus.CANCELLED):
            delta_u["state"] = {"paused": True}
        return {"delta": delta_u}

    if command_type == "automation.revise":
        if archived or (terminal and not stopped):
            return _reject("invalid_state", "An archived or finished automation cannot be revised.")
        try:
            new_def = revise_definition(definition, payload.get("changes"), automation_id=run.run_id, now=now)
        except AutomationError as exc:
            return _reject(exc.reason_code, str(exc), **({"field": exc.field} if exc.field else {}))
        delta: Dict[str, Any] = {"definition": new_def}
        if trigger_changed(definition, new_def):
            binding = new_def["trigger"]
            adapter = get_trigger_adapter(binding["source_id"], binding["source_version"])
            kind = ((getattr(adapter, "descriptor", None) or {}).get("capabilities") or {}).get("kind")
            if kind == "event" and not has_event_inbox:
                return _reject(
                    "unsupported_feature",
                    f"trigger {binding['source_id']}@{binding['source_version']} needs the runtime's event inbox, "
                    "and this runtime has none (the host must call Runtime.set_event_inbox)",
                    field="changes.trigger.source_id",
                )
            if connection_check is not None:
                # Framework backlog 1040: a connection-bound source must name the owner's connection.
                try:
                    connection_check(binding, adapter, definition["trigger"])
                except AutomationError as exc:
                    return _reject(exc.reason_code, str(exc), field=f"changes.{exc.field}" if exc.field else "changes.trigger")
            fresh = adapter.initial_state(binding["config"])
            delta["state"] = dict(adapter.rearm(binding, state=fresh, now=now))
        return {"delta": delta}

    return _reject("invalid_request", f"unknown automation command type {command_type!r}", field="type")


def _rearmed(definition: Dict[str, Any], state: Dict[str, Any], *, now: str) -> Dict[str, Any]:
    binding = definition["trigger"]
    adapter = get_trigger_adapter(binding["source_id"], binding["source_version"])
    return dict(adapter.rearm(binding, state=trigger_state_of(state), now=now))


def _nothing_left(definition: Dict[str, Any], state: Dict[str, Any], rearmed: Dict[str, Any]) -> bool:
    """A stopped automation with nothing left to run: its schedule is over (now, or once re-armed
    from now), or it is a one-shot whose only occurrence was already admitted (the stranded one:
    closing it ends the automation, and running it again would make up a past run)."""
    if state.get("exhausted") or rearmed.get("exhausted"):
        return True
    return bool(definition.get("one_shot")) and state.get("pending_occurrence") is not None


def resumable(run: Any, *, now: Optional[str] = None) -> bool:
    """True when `automation.resume` would be applied to this automation now (summaries list
    `resume` exactly when it is): paused, or stopped (`failed`) with something left to run."""
    definition, state = definition_of(run), state_of(run)
    if definition.get("archived_at") or run.status == RunStatus.COMPLETED:
        return False
    if run.status in (RunStatus.FAILED, RunStatus.CANCELLED):
        return not _nothing_left(definition, state, _rearmed(definition, state, now=now or _now()))
    return bool(state.get("paused"))


# `stopped_facts(...)["cause"]` values (typed facts, never read from error text).
STOPPED_CAUSE_FLOW_NOT_INSTALLED = "flow_not_installed"


def stopped_facts(run: Any, *, workflow_registry: Any, run_store: Any = None) -> Optional[Dict[str, Any]]:
    """What a person needs to know about an automation whose controller stopped, as typed facts
    (None when it did not stop); hosts word them (the gateway's `failed_reason`):

    - `at`: when the controller stopped (its run's `updated_at`, which only the controller's own
      steps move; commands applied while it is stopped do not);
    - `run_index` / `run_started`: the occurrence it was working on, if one is pending, and
      whether that occurrence's run exists (False: it was being started);
    - `cause`: `STOPPED_CAUSE_FLOW_NOT_INSTALLED` when the occurrence it died on was dispatched,
      never started, and names a workflow the registry does not hold NOW; else None (an older
      record's error text is never classified);
    - `detail`: the controller's stored error, verbatim (for a technical-details view).
    """
    if run.status not in (RunStatus.FAILED, RunStatus.CANCELLED):
        return None
    pending = state_of(run).get("pending_occurrence")
    run_index = run_started = None
    if isinstance(pending, dict):
        run_index = int(pending["index"])
        run_started = pending.get("phase") == "backoff" or (
            pending.get("phase") == "dispatched" and run_store is not None
            and run_store.load(str(pending.get("run_id"))) is not None)
    missing = _missing_workflow_of_stranded(run, run_store=run_store, workflow_registry=workflow_registry)
    return {
        "at": run.updated_at,
        "run_index": run_index,
        "run_started": run_started,
        "cause": STOPPED_CAUSE_FLOW_NOT_INSTALLED if missing else None,
        "detail": str(run.error) if run.error else None,
    }


def stranded_run_error(facts: Optional[Dict[str, Any]], *, finished: bool = False) -> str:
    """The plain reason of the occurrence a stopped controller died on (no error text: the
    controller's own error is `facts["detail"]`, served beside it)."""
    if (facts or {}).get("cause") == STOPPED_CAUSE_FLOW_NOT_INSTALLED:
        return "This run did not start because its flow is not installed."
    if finished:
        return FAULT_UNFINISHED_REASON
    return FAULT_NOT_STARTED_REASON


# Plain reasons of a run a fault of the computer kept from starting / finishing (no "stopped": a
# failure never stops an automation); the technical text is the run's `error_detail`.
FAULT_NOT_STARTED_REASON = "This run could not start because of a problem on this computer."
FAULT_UNFINISHED_REASON = "This run could not finish because of a problem on this computer."


def _missing_workflow_of_stranded(run: Any, *, run_store: Any, workflow_registry: Any) -> Optional[str]:
    """The workflow id of the stranded occurrence when it was dispatched, has no child run
    (checked when `run_store` is given) and the registry does not hold it; else None."""
    pending = state_of(run).get("pending_occurrence")
    if not isinstance(pending, dict) or pending.get("phase") != "dispatched" or workflow_registry is None:
        return None
    workflow_id = (pending.get("prepared") or {}).get("workflow_id")
    if not workflow_id or workflow_registry.get(workflow_id) is not None:
        return None
    if run_store is not None and run_store.load(str(pending["run_id"])) is not None:
        return None
    return str(workflow_id)


def command_digest(type: str, payload: Optional[Dict[str, Any]], expected_revision: Optional[int]) -> str:
    """`sha256:<hex>` of the whole command, recorded with its result so a reused
    `command_id` is recognized only for the SAME command."""
    import hashlib

    from .models import canonical_json

    body = {"type": type, "payload": payload or {}, "expected_revision": expected_revision}
    return "sha256:" + hashlib.sha256(canonical_json(body).encode("utf-8")).hexdigest()


def _cancel_tree(runtime: Any, run_id: str) -> None:
    run_store = runtime.run_store
    stack = [run_id]
    while stack:
        rid = stack.pop()
        run = run_store.load(rid)
        if run is None:
            continue
        stack.extend(child.run_id for child in run_store.list_children(parent_run_id=rid))
        if run.status in (RunStatus.RUNNING, RunStatus.WAITING):
            runtime.cancel_run(rid, reason="Stopped by automation.stop_current", cancelled_by="command")


def _follow_ups(runtime: Any, automation_id: str, command_type: str, *, decision: Dict[str, Any]) -> None:
    """Idempotent effects of an applied command (re-run on replay)."""
    from ..core.runtime import StaleResumeError
    from .bundle import controller_workflow_spec

    run = runtime.run_store.load(automation_id)
    state = state_of(run)
    pending = state.get("pending_occurrence")
    if command_type == "automation.stop_current" and pending and pending.get("stop_requested") and pending.get("phase") == "dispatched":
        child = runtime.run_store.load(pending["run_id"])
        if child is not None:
            _cancel_tree(runtime, child.run_id)
            child = runtime.run_store.load(pending["run_id"])
        waiting = run.waiting
        if (
            child is not None
            and run.status == RunStatus.WAITING
            and waiting is not None
            and waiting.reason == WaitReason.SUBWORKFLOW
            and waiting.wait_key == f"subworkflow:{child.run_id}"
        ):
            try:
                runtime.resume(
                    workflow=controller_workflow_spec(),
                    run_id=automation_id,
                    wait_key=waiting.wait_key,
                    payload={"sub_run_id": child.run_id, "output": {"success": False, "cancelled": True}},
                    max_steps=0,
                )
            except StaleResumeError:
                pass  # the host resumed it first
        return
    if command_type == "automation.unarchive":
        _revive(runtime, run, state, command_type=command_type, decision=decision)
        return
    if command_type == "automation.resume" and _revive(runtime, run, state, command_type=command_type, decision=decision):
        return
    # Every other command changes what the idle controller should do: wake it.
    if run.status == RunStatus.WAITING and run.waiting is not None and run.waiting.wait_key == wake_wait_key(automation_id):
        try:
            runtime.resume(
                workflow=controller_workflow_spec(),
                run_id=automation_id,
                wait_key=run.waiting.wait_key,
                payload={"wake": command_type},
                max_steps=0,
            )
        except StaleResumeError:
            pass  # woken by someone else; the controller re-reads state anyway


def _revive(runtime: Any, run: Any, state: Dict[str, Any], *, command_type: str, decision: Dict[str, Any]) -> bool:
    """An ENDED controller restarts at `read_definition`; True when it was revived.

    Condition-based (re-run on replay, and by any later command), never on an archived one:
    - unarchive: a `completed` controller that ended because it was archived, not exhausted,
      and paused; it parks on its wake wait because the automation is paused.
    - resume: a controller that ended abnormally (`failed`/`cancelled`, the automation reads
      `failed`) and is not paused (the resume's decision lifted the pause and re-armed the
      trigger from now, so no past tick fires), and that resume has never revived it
      (`REVIVED_BY_KEY`, written with the revival): a retried OLD resume never revives an
      automation that failed again later, decisions in between or not; a replay after a crash
      before the revival was saved still revives. The occurrence it died on is closed first,
      quietly (`_close_stranded_occurrence`), so nothing is left "running".
    The host drives the RUNNING run like any other; the controller activates the latest
    revision at `read_definition` (a revise made while it was failed applies).
    """
    if definition_of(run).get("archived_at"):
        return False
    if command_type == "automation.unarchive":
        if run.status != RunStatus.COMPLETED or state.get("exhausted") or not state.get("paused"):
            return False
    elif command_type == "automation.resume":
        if run.status not in (RunStatus.FAILED, RunStatus.CANCELLED) or state.get("paused"):
            return False
        if decision["command_id"] in (state.get(REVIVED_BY_KEY) or []):
            return False
        _close_stranded_occurrence(runtime, run, state, now=str(decision["at"]))
        st = state_of(run)
        st[REVIVED_BY_KEY] = [*(st.get(REVIVED_BY_KEY) or []), decision["command_id"]]
    else:
        return False
    run.status = RunStatus.RUNNING
    run.current_node = "read_definition"
    run.waiting = None
    run.output = None
    run.error = None
    temp = run.vars.get("_temp")
    if isinstance(temp, dict):
        temp.pop("automation_dispatch", None)  # a stale delivery must never meet the next occurrence
    runtime.run_store.save(run)
    return True


# `state[REVIVED_BY_KEY]`: the command ids of the resumes that revived this stopped controller
# (each at most once; saved with the revival itself, like the run status it changes).
REVIVED_BY_KEY = "revived_by_command"


def _close_stranded_occurrence(runtime: Any, run: Any, state: Dict[str, Any], *, now: str) -> None:
    """Complete the occurrence a stopped controller died on (one `automation.completed`).

    A dispatched attempt whose child run exists is left to the revived controller: it
    re-attaches to the child and records its real outcome. Any other pending occurrence
    (dispatched but never started, admitted, waiting in retry backoff) is completed now,
    `cancelled` when a stop was asked, else `failed` with a plain reason (`stranded_run_error`)
    and the controller's own error verbatim as `error_detail`.
    Quiet: it may be weeks old, nobody is notified or mailed.
    """
    from .controller import Turn, complete_occurrence

    pending = state.get("pending_occurrence")
    if not isinstance(pending, dict):
        return
    if pending.get("phase") == "dispatched" and runtime.run_store.load(str(pending["run_id"])) is not None:
        return
    facts = stopped_facts(run, workflow_registry=getattr(runtime, "workflow_registry", None), run_store=runtime.run_store)
    reason = stranded_run_error(facts, finished=pending.get("phase") == "backoff")
    turn = Turn(run=run, run_store=runtime.run_store, ledger_store=runtime.ledger_store,
                artifact_store=getattr(runtime, "artifact_store", None), now=now)
    status = "cancelled" if pending.get("stop_requested") else "failed"
    complete_occurrence(turn, status=status, outcome={"success": False, "error": reason, "error_detail": (facts or {}).get("detail"),
                                                      "not_started": pending.get("phase") != "backoff"},
                        node_id="command", quiet=True)


# --- the host brings a dead controller back (R3) -------------------------------------------------


def revive_dead_controller(runtime: Any, run: Any, *, now: Optional[str] = None, quiet: bool = False) -> bool:
    """Bring back an automation whose controller run ENDED `failed` (a crash, a host fault, an
    effect that was not absorbed); True when it was brought back. A failure never ends an
    automation: only a person's command does (pause, archive; a `cancel_run` ends it CANCELLED,
    which is never brought back, nor is an archived one).

    What it was doing when it died is settled first, so a person sees it:
    - a run it had started that already finished: closed from its real outcome;
    - a run it had started that is still going: kept, and the controller waits for it again (its
      `subworkflow:<run id>` wait, as `dispatch` parks), so its end is recorded when it comes;
    - a run it had admitted but not started: closed quietly as failed, `not_started`, with a plain
      reason and the controller's error as `error_detail` (`_close_stranded_occurrence`);
    - no run yet, but one was due when it died (a scheduled time had come, or a Run now was
      asked: it died attempting it): run `next_index` is recorded failed and `not_started`, with
      its attention item like any failed run. A death while it was only waiting records no run.
    Then the trigger is re-armed from the DEATH (a recorded `automation.recovered` decision keyed by
    the death time: a replay re-arms once), as a live automation is after downtime: a time missed
    while it was dead runs once as soon as it is back (missed times coalesce), never a replay of every
    one; a death at T re-arms to the first time after T, so a controller that dies at every attempt
    makes one attempt per scheduled time. Event triggers admit what arrived since the death. Paused
    stays paused (no deadline); a finished schedule ends (completed). An unknown wait kind raises.
    One function for both host moments: the runner's start (`recover_stopped_automations`, with
    `quiet=True`: a death found at start-up may be weeks old, so the failed run it records raises no
    attention item, as a stranded run's close never does) and the runner's after-tick check (a death
    seconds ago: its failed run notifies like any failed run). A person's Restart keeps `_revive`.
    An event-triggered controller that died while reading its events (no run pending) waits for its
    next event (no deadline: one death per event or wake, never a loop); what arrived since the death
    is admitted when it is next woken.
    """
    from ..core.models import WaitState
    from ..core.runtime import run_mutation_lock
    from .attention import normalize_occurrence_output
    from .controller import DISPATCH_RESULT_KEY, ControllerSeamError, Turn, adapter_kind, complete_occurrence

    automation_id = str(getattr(run, "run_id", run))
    at = now or _now()
    with run_mutation_lock(automation_id):
        current = runtime.run_store.load(automation_id)
        if current is None or current.status != RunStatus.FAILED:
            return False
        try:
            definition_of(current)
            state_of(current)
        except LookupError:
            return False  # not an automation controller
        reconcile(current, run_store=runtime.run_store, ledger_store=runtime.ledger_store)
        if definition_of(current).get("archived_at"):
            return False  # archived stays archived
        died_at = str(current.updated_at or at)
        error = current.error
        turn = Turn(run=current, run_store=runtime.run_store, ledger_store=runtime.ledger_store,
                    artifact_store=getattr(runtime, "artifact_store", None), now=at)
        pending = state_of(current).get("pending_occurrence")
        live_child = None
        if isinstance(pending, dict) and pending.get("phase") == "dispatched":
            child = runtime.run_store.load(str(pending["run_id"]))
            if child is not None and child.status in (RunStatus.COMPLETED, RunStatus.FAILED, RunStatus.CANCELLED):
                outcome = normalize_occurrence_output(child, artifact_store=turn.artifact_store)
                status = "completed" if outcome["success"] else (
                    "cancelled" if child.status == RunStatus.CANCELLED or pending.get("stop_requested") else "failed")
                complete_occurrence(turn, status=status, outcome=outcome, node_id="recovery")
            elif child is not None:
                live_child = child
            else:
                _close_stranded_occurrence(runtime, current, state_of(current), now=at)
        elif isinstance(pending, dict):
            _close_stranded_occurrence(runtime, current, state_of(current), now=at)
        elif _attempt_was_due(definition_of(current), state_of(current), died_at):
            # It died while attempting a run it had not admitted yet: that attempt is a failed run.
            _record_unstarted_run(turn, died_at=died_at, error=error, quiet=quiet)
        definition = definition_of(current)
        binding = definition["trigger"]
        if pending is None and adapter_kind(get_trigger_adapter(binding["source_id"], binding["source_version"])) == "event":
            # It died while reading its events (an email, a feed, a webhook): its cursor stays as it is, so
            # what it was reading is still a candidate at its next wake (re-arming would skip it). One
            # attempt per wake: it waits for its next event (no deadline, below).
            rearmed: Dict[str, Any] = {}
        else:
            rearmed = _rearmed(definition, state_of(current), now=died_at)
        commit_decision(
            current,
            run_store=runtime.run_store,
            ledger_store=runtime.ledger_store,
            name="automation.recovered",
            key=record_key("automation.recovered", automation_id, died_at),
            fields={"died_at": died_at, "error": error},
            delta={"state": rearmed},
            at=at,
            node_id="recovery",
        )
        state = state_of(current)
        temp = current.vars.get("_temp")
        if isinstance(temp, dict):
            temp.pop("automation_dispatch", None)
        current.error = None
        current.output = None
        binding = definition["trigger"]
        adapter = get_trigger_adapter(binding["source_id"], binding["source_version"])
        ended = state.get("exhausted") and state.get("pending_occurrence") is None
        until: Optional[str] = None
        if live_child is not None:
            pass
        elif state.get("paused") or ended:
            pass
        elif adapter_kind(adapter) == "event":
            # A run was on when it died: look at what arrived since then now. It died while reading its
            # events (none pending): wait for the next event (now would make a death at every poll).
            until = at if pending is not None else None
        else:
            wait = adapter.prepare(binding, state=trigger_state_of(state), now=at)
            if wait.get("kind") == "until":
                until = wait["until"]  # in the past for a time missed while dead: one catch-up now
            elif wait.get("kind") == "exhausted":
                ended = state.get("pending_occurrence") is None
            elif wait.get("kind") != "idle":
                raise ControllerSeamError(f"trigger wait kind {wait.get('kind')!r} is not supported by the v1 controller")
        if live_child is not None:
            current.status = RunStatus.WAITING
            current.current_node = "dispatch"
            current.waiting = WaitState(
                reason=WaitReason.SUBWORKFLOW, wait_key=f"subworkflow:{live_child.run_id}", resume_to_node="record_outcome",
                result_key=DISPATCH_RESULT_KEY,
                details={"sub_run_id": live_child.run_id, "sub_workflow_id": live_child.workflow_id, "async": True, "include_traces": False},
            )
        elif ended:
            current.status = RunStatus.COMPLETED  # a finished schedule stays finished
            current.waiting = None
            current.current_node = "end"
        else:
            current.status = RunStatus.WAITING
            current.current_node = "wait"
            current.waiting = WaitState(reason=WaitReason.EVENT, wait_key=wake_wait_key(automation_id), until=until,
                                        resume_to_node="admit")
        runtime.run_store.save(current)
    invalidate_active_consumers(runtime)
    return True


def _attempt_was_due(definition: Dict[str, Any], state: Dict[str, Any], died_at: str) -> bool:
    """Whether the controller was attempting a run when it died: a Run now was asked, or (a
    schedule) its trigger's next time had come by the death time. Typed facts only."""
    from .controller import adapter_kind

    if state.get("manual_pending"):
        return True
    if state.get("paused") or state.get("exhausted"):
        return False
    binding = definition["trigger"]
    adapter = get_trigger_adapter(binding["source_id"], binding["source_version"])
    if adapter_kind(adapter) == "event":
        return False
    wait = adapter.prepare(binding, state=trigger_state_of(state), now=died_at)
    from ..triggers.protocol import parse_timestamp

    return wait.get("kind") == "until" and parse_timestamp(wait["until"], field="until") <= parse_timestamp(died_at, field="died_at")


def _record_unstarted_run(turn: Any, *, died_at: str, error: Optional[str], quiet: bool = False) -> None:
    """The controller died before admitting a run: record run `next_index` as failed and
    `not_started`, with a plain reason, the raw error as `error_detail`, and its attention item like
    any failed run (`quiet`: none). Keyed by the death: its admission is recorded under
    `automation.admitted` keyed `recovered:<died_at>`, so a replay of the same death (a crash after the
    completion, before `automation.recovered`) records no second run; a crash between the admission
    and the completion leaves it pending, closed by the next recovery as a stranded run."""
    from .controller import PREPARE_ERROR_KEY, complete_occurrence, occurrence_session_kind
    from .models import occurrence_run_id

    definition, state = turn.definition, turn.state
    index = int(state.get("next_index") or 1)
    revision = int(definition["revision"])
    binding = definition["trigger"]
    run_id = occurrence_run_id(turn.automation_id, revision=revision, index=index)
    envelope = {"source_id": binding["source_id"], "source_version": binding["source_version"],
                "event_id": f"automation:{turn.automation_id}:recovered:{died_at}", "fired_at": died_at, "payload": {}}
    prepared = {"workflow_id": definition["target"]["workflow_id"], "session_id": run_id,
                "workspace_root": definition["workspace_root"], "input_data": {}}
    fault = {"error": FAULT_NOT_STARTED_REASON, "error_detail": str(error or "")}
    key = record_key("automation.admitted", turn.automation_id, f"recovered:{died_at}")
    if find_by_idempotency_key(turn.ledger_store, turn.automation_id, key) is not None:
        return  # this death's run is already recorded
    commit_decision(
        turn.run,
        run_store=turn.run_store,
        ledger_store=turn.ledger_store,
        name="automation.admitted",
        key=key,
        at=turn.now,
        node_id="recovery",
        fields={"run_id": run_id, "index": index, "attempt": 1, "event_id": envelope["event_id"],
                "trigger_envelope": envelope, "prepared": prepared},
        delta={"state": {"pending_occurrence": {
            "run_id": run_id, "index": index, "attempt": 1, "event_id": envelope["event_id"], "revision": revision,
            "envelope": envelope, "phase": "admitted", "command_id": None, "prepared": prepared,
            "retry": copy.deepcopy(definition["policy"]["retry"]), "session_kind": occurrence_session_kind(definition, turn.automation_id),
            "stop_requested": False, PREPARE_ERROR_KEY: fault}, "next_index": index + 1, "manual_pending": None}},
    )
    complete_occurrence(turn, status="failed", outcome={"success": False, **fault, "not_started": True}, node_id="recovery",
                        quiet=quiet)


def recover_stopped_automations(runtime: Any, *, now: Optional[str] = None) -> list:
    """`revive_dead_controller` for every automation controller of this runtime's store that
    ENDED `failed` (the runner calls it when it starts serving a plane). Returns the ids brought
    back. One that cannot be brought back is logged by its id (one line) and the others go on."""
    import logging

    from .models import CONTROLLER_WORKFLOW_ID

    revived: list = []
    rows = runtime.run_store.list_run_index(status=RunStatus.FAILED, workflow_id=CONTROLLER_WORKFLOW_ID, limit=100000)
    for row in rows:
        automation_id = str(row["run_id"])
        try:
            if revive_dead_controller(runtime, automation_id, now=now, quiet=True):  # found at start-up: maybe weeks old
                revived.append(automation_id)
        except Exception as exc:  # noqa: BLE001 - one automation must not keep the others down
            logging.getLogger(__name__).error("automation %s could not be brought back: %s: %s",
                                              automation_id, type(exc).__name__, exc)
    return revived


def _connection_check(runtime: Any, principal: Optional[str]):
    def check(binding: Dict[str, Any], adapter: Any, old_binding: Dict[str, Any]) -> None:
        from ..triggers.connections import binding_connection_id, uses_connection_store
        from .service import check_trigger_connection

        if not uses_connection_store(getattr(adapter, "descriptor", None) or {}):
            return
        owner = principal
        if owner is None:
            store = getattr(runtime, "trigger_connection_store", None)
            old_cid = binding_connection_id(old_binding)
            old_conn = store.get(old_cid) if (store is not None and old_cid) else None
            owner = old_conn.principal if old_conn is not None else None
        if owner is None:
            raise AutomationError(
                "a revision onto a trigger connection needs the owner (the host passes principal=)",
                reason_code="connection_required",
                field="trigger.config.connection_id",
            )
        check_trigger_connection(runtime, binding, principal=owner, adapter=adapter)

    return check


def apply_automation_command(
    runtime: Any,
    *,
    automation_id: str,
    command_id: str,
    type: str,
    payload: Optional[Dict[str, Any]] = None,
    actor: Optional[str] = None,
    expected_revision: Optional[int] = None,
    now: Optional[str] = None,
    principal: Optional[str] = None,
) -> Dict[str, Any]:
    """Apply one automation command; returns `{status, error?, duplicate}`.

    The controller is woken with `max_steps=0` (its wait is committed, not
    ticked): the host drives it like any other resumed run.

    `principal` (`"<tenant>:<user>"`, framework backlog 1040): the owner a revised trigger's
    `config.connection_id` must belong to. When omitted, the owner of the connection the
    current binding names is used; a revision onto a connection with neither is refused
    (`connection_required`).
    """
    from ..core.runtime import run_mutation_lock

    command_id = str(command_id or "").strip()
    if not command_id:
        return {**_reject("invalid_request", "command_id is required", field="command_id"), "duplicate": False}
    if type not in AUTOMATION_COMMAND_TYPES:
        return {**_reject("invalid_request", f"unknown automation command type {type!r}", field="type"), "duplicate": False}
    at = now or _now()
    key = record_key("automation.command_result", automation_id, command_id)

    with run_mutation_lock(automation_id):
        run = runtime.run_store.load(automation_id)
        try:
            definition_of(run) if run is not None else None
        except LookupError:
            run = None
        if run is None:
            return {**_reject("automation_not_found", f"Automation {automation_id} does not exist."), "duplicate": False}
        reconcile(run, run_store=runtime.run_store, ledger_store=runtime.ledger_store)

        digest = command_digest(type, payload, expected_revision)
        existing = find_by_idempotency_key(runtime.ledger_store, automation_id, key)
        if existing is not None:
            recorded = record_payload(existing)
            decided = recorded
            if recorded.get("command_digest") != digest:
                # The same id for a DIFFERENT command: never "applied", never recorded.
                return {
                    **_reject(
                        "identity_conflict",
                        f"command_id {command_id!r} was already used for a different command ({recorded.get('type')}).",
                        field="command_id",
                    ),
                    "duplicate": False,
                }
            result = {"status": recorded["status"], "duplicate": True}
            if recorded.get("error"):
                result["error"] = recorded["error"]
        else:
            decision = _decide(
                run,
                type,
                {**(payload or {}), "_command_id": command_id},
                now=at,
                expected_revision=expected_revision,
                has_event_inbox=getattr(runtime, "event_inbox", None) is not None,
                connection_check=_connection_check(runtime, principal),
            )
            fields: Dict[str, Any] = {"command_id": command_id, "type": type, "actor": actor, "command_digest": digest}
            if decision.get("status") == "rejected":
                fields.update(status="rejected", error=decision["error"])
                delta: Dict[str, Any] = {}
            else:
                fields["status"] = "applied"
                delta = decision["delta"]
            decided = commit_decision(
                run,
                run_store=runtime.run_store,
                ledger_store=runtime.ledger_store,
                name="automation.command_result",
                key=key,
                fields=fields,
                delta=delta,
                at=at,
                node_id="command",
                command_id=command_id,
            )
            result = {"status": fields["status"], "duplicate": False}
            if decision.get("status") == "rejected":
                result["error"] = decision["error"]
        if result["status"] != "applied":
            return result

        # Follow-ups: observation record (once per key), then wake/cancel.
        obs = _observation_for(run, type, command_id=command_id, now=at)
        if obs is not None:
            name, discriminator, obs_fields = obs
            append_observation(
                run,
                ledger_store=runtime.ledger_store,
                name=name,
                key=record_key(name, automation_id, discriminator),
                fields=obs_fields,
                at=at,
                node_id="command",
                command_id=command_id,
            )
        # The recorded decision (its `at` and `state_version`), the same on a replay.
        _follow_ups(runtime, automation_id, type, decision=decided)
        # The active-consumers index (`automations.consumers`): after the follow-ups, so an
        # unarchive's revived controller (or a replayed command's) is what the rebuild reads.
        invalidate_active_consumers(runtime)
        return result


def _observation_for(run: Any, command_type: str, *, command_id: str, now: str) -> Optional[tuple]:
    """The observation record of an APPLIED command, rebuilt from the recorded decision."""
    definition, state = definition_of(run), state_of(run)
    if command_type == "automation.pause":
        return ("automation.paused", command_id, {})
    if command_type == "automation.resume":
        binding = definition["trigger"]
        adapter = get_trigger_adapter(binding["source_id"], binding["source_version"])
        if state.get("paused"):
            return None
        wait = adapter.prepare(binding, state=trigger_state_of(state), now=now)
        return ("automation.resumed", command_id, {"next_fire_at": wait.get("until")})
    if command_type == "automation.archive":
        pending = state.get("pending_occurrence")
        return ("automation.archived", command_id, {"active_occurrence_run_id": pending["run_id"]} if pending else {})
    if command_type == "automation.unarchive":
        return ("automation.unarchived", command_id, {"status": "paused" if state.get("paused") else None})
    if command_type == "automation.revise":
        return (
            "automation.revised",
            int(definition["revision"]),
            {"previous_revision": int(definition["revision"]) - 1, "definition": definition},
        )
    return None


def record_automation_command_result(
    runtime: Any,
    *,
    automation_id: str,
    command_id: str,
    type: str,
    error: Dict[str, Any],
    actor: Optional[str] = None,
    now: Optional[str] = None,
    payload: Optional[Dict[str, Any]] = None,
    expected_revision: Optional[int] = None,
) -> Dict[str, Any]:
    """Record a host-side failure of a command as a rejected `command_result` (same protocol).

    Pass the command's `payload`/`expected_revision` so a later replay of the
    same command is recognized as a duplicate (a different one is refused).
    """
    from ..core.runtime import run_mutation_lock

    at = now or _now()
    key = record_key("automation.command_result", automation_id, command_id)
    with run_mutation_lock(automation_id):
        run = runtime.run_store.load(automation_id)
        if run is None:
            raise LookupError(f"automation {automation_id} does not exist")
        reconcile(run, run_store=runtime.run_store, ledger_store=runtime.ledger_store)
        payload = commit_decision(
            run,
            run_store=runtime.run_store,
            ledger_store=runtime.ledger_store,
            name="automation.command_result",
            key=key,
            fields={"command_id": command_id, "type": type, "actor": actor, "status": "rejected", "error": dict(error),
                    "command_digest": command_digest(type, payload, expected_revision)},
            delta={},
            at=at,
            node_id="command",
            command_id=command_id,
        )
    return {"status": payload["status"], "error": payload.get("error")}


__all__ = [
    "AUTOMATION_COMMAND_TYPES",
    "apply_automation_command",
    "recover_stopped_automations",
    "revive_dead_controller",
    "stopped_facts",
    "stranded_run_error",
    "record_automation_command_result",
    "resumable",
]
