"""Automation service API for hosts (the gateway) and standalone use.

- `create_automation(runtime, request)` creates the controller root run with
  the explicit id `uuid5(AUTOMATION_NAMESPACE, "<tenant>:<user>:<request_id>")`
  through create-if-absent: the same request replays to the same automation,
  a different request with the same `request_id` is an `identity_conflict`.
  The request's target must be concrete (the host resolves `@default`).
- `get_automation`, `list_occurrences`, `latest_occurrence`: projections of the controller run and
  its ledger.
- `start_discussion(...)`: a NEW root run in its own session, seeded once from
  the automation's conversation through a chosen occurrence, on the
  occurrence's workspace mounted read-only.
- `adopt_legacy_schedule_projection(run)`: read-only summary of a legacy
  `scheduled:*` wrapper root (`legacy: true`); legacy roots are never migrated.
- `drive_automation(runtime, automation_id)`: a minimal host loop for use
  without the gateway (ticks the controller and its current occurrence, and
  resumes the controller when the occurrence ends).
"""

from __future__ import annotations

import copy
import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, Iterator, List, Mapping, Optional, Tuple

from ..core.models import RunState, RunStatus, WaitReason
from ..session_history import HISTORY_REPLAY_MAX_TOKENS, ReplayedHistory, fold_history_window
from ..triggers.connections import connection_principal
from ..triggers.protocol import format_timestamp
from ..triggers.registry import get_trigger_adapter
from ..utils.workspace_paths import READ_ONLY_KEY
from ..storage.artifacts import is_artifact_ref
from .attention import normalize_occurrence_output, resolve_strict
from .bundle import controller_workflow_spec
from .consumers import invalidate_active_consumers
from .controller import AUTOMATION_GRANT_SOURCE, apply_context_mode
from .ledger import (
    append_observation,
    automation_records,
    automation_records_newest_first,
    definition_of,
    find_by_idempotency_key,
    record_key,
    record_payload,
    state_of,
)
from .models import (
    AutomationError,
    automation_id_for,
    automation_session_id,
    automation_status,
    build_definition,
    discussion_ids,
    initial_state,
    request_digest,
    validate_workspace_root,
)

OCCURRENCE_CURSOR_PREFIX = "occ1:"


def _now() -> str:
    return format_timestamp(datetime.now(timezone.utc))


def _load_automation(run_store: Any, automation_id: str) -> RunState:
    run = run_store.load(str(automation_id))
    if run is None:
        raise AutomationError(f"Automation {automation_id} does not exist.", reason_code="automation_not_found")
    try:
        definition_of(run)
        state_of(run)
    except LookupError as exc:
        raise AutomationError(str(exc), reason_code="automation_not_found") from exc
    return run


# --- creation -----------------------------------------------------------------


def check_trigger_connection(runtime: Any, binding: Mapping[str, Any], *, principal: str, adapter: Any = None) -> Any:
    """Framework backlog 1040: a binding's `config.connection_id` must name an active connection of
    `principal` for the same source (`validate_binding_connection` against the runtime's
    `trigger_connection_store`). Raises AutomationError; returns the connection or None."""
    from ..triggers.connections import TriggerConnectionError, validate_binding_connection

    try:
        return validate_binding_connection(
            principal, binding, getattr(runtime, "trigger_connection_store", None), adapter=adapter
        )
    except TriggerConnectionError as exc:
        raise AutomationError(str(exc), reason_code=exc.reason_code, field=exc.field) from exc


def create_automation(
    runtime: Any,
    request: Mapping[str, Any],
    *,
    now: Optional[str] = None,
    actor_id: Optional[str] = None,
    principal: Optional[str] = None,
) -> Tuple[str, int]:
    """Validate `request` and create (or re-find) the automation; returns `(automation_id, revision)`.

    Request: `{request_id, title, target: {workflow_id, bundle_ref, flow_id,
    input_data?}, trigger: {source_id, source_version, config}, context?,
    policy?, workspace_root, tenant?, user?}`. Raises AutomationError
    (`invalid_definition`, `unsupported_feature`, `unknown_trigger_source`,
    `identity_conflict`). `actor_id` is stamped on the controller root in the
    same create-if-absent step (hosts pass the owning principal). The host
    ticks the controller afterwards like any run.

    `principal` (default `"<tenant>:<user>"` of the request) owns the trigger connection a
    connection-bound source names (`connection_not_found` / `connection_source_mismatch` /
    `connection_disabled` / `connection_required` otherwise).
    """
    from ..core.run_identity import RunIdentityConflict

    at = now or _now()
    if not isinstance(request, Mapping):
        raise AutomationError("request must be an object", reason_code="invalid_definition")
    tenant = str(request.get("tenant") or "local")
    user = str(request.get("user") or "local")
    automation_id = automation_id_for(tenant=tenant, user=user, request_id=str(request.get("request_id") or ""))
    definition = build_definition(request, automation_id=automation_id, now=at)
    binding = definition["trigger"]
    adapter = get_trigger_adapter(binding["source_id"], binding["source_version"])
    caps = (getattr(adapter, "descriptor", None) or {}).get("capabilities") or {}
    if caps.get("kind") == "event" and getattr(runtime, "event_inbox", None) is None:
        raise AutomationError(
            f"trigger {binding['source_id']}@{binding['source_version']} needs the runtime's event inbox, "
            "and this runtime has none (the host must call Runtime.set_event_inbox)",
            reason_code="unsupported_feature",
            field="trigger.source_id",
        )
    if caps.get("kind") == "event" and getattr(runtime, "artifact_store", None) is None:
        raise AutomationError(
            f"trigger {binding['source_id']}@{binding['source_version']} needs the runtime's artifact store "
            "(inbound content is stored as artifacts, never inline in the ledger), and this runtime has none "
            "(create the Runtime with artifact_store=...)",
            reason_code="unsupported_feature",
            field="trigger.source_id",
        )
    owner = principal or connection_principal(tenant, user)
    check_trigger_connection(runtime, binding, principal=owner, adapter=adapter)
    state = initial_state(definition, trigger_state=adapter.initial_state(binding["config"]))
    controller = controller_workflow_spec()
    try:
        runtime.start(
            workflow=controller,
            vars={
                # `automation_owner` (backlog 1038): the actor of every occurrence's `_meta.origin`.
                "_meta": {"automation": definition, "creation_digest": request_digest(request), "automation_owner": owner},
                "_runtime": {"automation": state},
                "workspace_root": definition["workspace_root"],
            },
            # The controller lives in its own session even when a wake's occurrences run in the
            # caller's (`definition.session_id` override, backlog 1045).
            session_id=automation_session_id(automation_id),
            run_id=automation_id,
            actor_id=actor_id,
        )
    except RunIdentityConflict as exc:
        raise AutomationError(
            f"request_id {request.get('request_id')!r} was already used for a different automation request",
            reason_code="identity_conflict",
            field="request_id",
        ) from exc
    invalidate_active_consumers(runtime)  # a new controller (`automations.consumers`)
    run = runtime.run_store.load(automation_id)
    persisted = definition_of(run)
    append_observation(
        run,
        ledger_store=runtime.ledger_store,
        name="automation.created",
        key=record_key("automation.created", automation_id, 1),
        fields={"definition": persisted},
        at=persisted["created_at"],
        node_id="create",
    )
    return automation_id, int(persisted["revision"])


# --- reads --------------------------------------------------------------------------


def get_automation(run_store: Any, automation_id: str) -> Dict[str, Any]:
    """`{automation_id, definition, active_revision, state, status, next_fire_at, current_occurrence}`.

    `next_fire_at` / `current_occurrence`: see `controller.next_fire_at` and
    `controller.current_occurrence` (the same values as the list summary).
    """
    from .controller import current_occurrence, next_fire_at

    run = _load_automation(run_store, automation_id)
    definition, state = definition_of(run), state_of(run)
    return {
        "automation_id": run.run_id,
        "definition": copy.deepcopy(definition),
        "active_revision": int(state.get("active_revision") or definition["revision"]),
        "state": {k: copy.deepcopy(v) for k, v in state.items() if k != "intent"},
        "status": automation_status(run),
        "next_fire_at": next_fire_at(run),
        "current_occurrence": current_occurrence(run),
    }


def _cursor_index(cursor: Optional[str]) -> Optional[int]:
    if cursor is None:
        return None
    if not isinstance(cursor, str) or not cursor.startswith(OCCURRENCE_CURSOR_PREFIX):
        raise AutomationError(f"invalid occurrence cursor {cursor!r}", reason_code="invalid_request", field="cursor")
    try:
        return int(cursor[len(OCCURRENCE_CURSOR_PREFIX):])
    except ValueError as exc:
        raise AutomationError(f"invalid occurrence cursor {cursor!r}", reason_code="invalid_request", field="cursor") from exc


_OCCURRENCE_RECORDS = (
    "automation.admitted",
    "automation.dispatched",
    "automation.retry_scheduled",
    "automation.completed",
)


# The records that commit a definition (each carries the whole `definition` of its revision).
_DEFINITION_RECORDS = ("automation.created", "automation.revised")


def occurrence_task(definition: Mapping[str, Any]) -> str:
    """The task a run of `definition` carries, as the person wrote it: the target's `prompt`
    input, before the controller frames it (`controller._render_prompt` puts the trigger line
    above it); "" when the target takes no prompt (an event-only run)."""
    prompt = ((definition.get("target") or {}).get("input_data") or {}).get("prompt")
    return prompt if isinstance(prompt, str) else ""


def _fold_occurrence_record(rows: Dict[int, Dict[str, Any]], rec: Mapping[str, Any]) -> None:
    """Apply one occurrence ledger record (append order) to `{index: row}`. The admitted
    record's prompt stays RAW here (`_prompt`): `_finish_occurrence_row` resolves it, only for
    the rows a caller returns."""
    p = rec["payload"]
    index = int(p["index"])
    if rec["name"] == "automation.admitted":
        envelope = p.get("trigger_envelope") or {}
        rows[index] = {
            "index": index,
            "run_id": p["run_id"],
            "run_ids": [],
            "attempts": 1,
            "revision": p.get("revision"),
            "event_id": p.get("event_id"),
            "fired_at": envelope.get("fired_at"),
            "trigger": {"source_id": envelope.get("source_id"), "source_version": envelope.get("source_version")},
            "_prompt": ((p.get("prepared") or {}).get("input_data") or {}).get("prompt"),
            "status": "admitted",
            "finished_at": None,
            "notify": None,
            "attention": None,
            "error": None,
            "error_detail": None,
            "_last_at": p.get("at"),
        }
        return
    row = rows.get(index)
    if row is None:
        return
    row["_last_at"] = p.get("at") or row.get("_last_at")
    if rec["name"] == "automation.dispatched":
        row.update(run_id=p["run_id"], attempts=int(p["attempt"]), status="running")
        if p["run_id"] not in row["run_ids"]:
            row["run_ids"].append(p["run_id"])
    elif rec["name"] == "automation.retry_scheduled":
        row["status"] = "backoff"
    else:
        row.update(
            status=p["status"],
            attempts=int(p["attempts"]),
            finished_at=p.get("finished_at"),
            notify=p.get("notify"),
            attention=p.get("attention"),
            error=p.get("error"),
            error_detail=p.get("error_detail"),
        )
        if p.get("not_started"):
            row["not_started"] = True


def _finish_occurrence_row(runtime: Any, row: Dict[str, Any], controller: Optional[RunState] = None) -> Dict[str, Any]:
    """The public row: `user_turn` from the admitted prompt (an email occurrence's framed prompt
    is an artifact, bodies stay out of the ledger: resolved here, one row at a time).

    A STRANDED occurrence (`stranded_occurrence_index`: the one a stopped controller died on,
    whose run was never created) is served as what it is, derived at read time, nothing
    written: `status: failed`, `not_started: true` (no run exists: its run routes answer 404),
    `error` = a plain sentence (`commands.stranded_run_error`), `error_detail` = the controller's
    own error verbatim, `finished_at` = when its last record was decided (the dispatch the
    controller died on)."""
    out = {k: v for k, v in row.items() if k not in ("_prompt", "_last_at")}
    if controller is not None and stranded_occurrence_index(controller, runtime.run_store) == row["index"] \
            and row.get("status") in ("admitted", "running"):
        from .commands import stopped_facts, stranded_run_error

        facts = stopped_facts(controller, workflow_registry=getattr(runtime, "workflow_registry", None),
                              run_store=runtime.run_store)
        out.update(status="failed", not_started=True, finished_at=row.get("_last_at"),
                   error=stranded_run_error(facts), error_detail=(facts or {}).get("detail"))
    prompt = row.get("_prompt")
    if is_artifact_ref(prompt):
        try:
            prompt = resolve_strict(prompt, artifact_store=runtime.artifact_store)
        except Exception:  # noqa: BLE001 - a pruned artifact: the row simply has no user turn
            prompt = None
    out["user_turn"] = prompt if isinstance(prompt, str) else None
    return out


def stranded_occurrence_index(controller: RunState, run_store: Any) -> Optional[int]:
    """The index of the occurrence a STOPPED controller (status failed/cancelled) died on when
    that occurrence's run does not exist (admitted, or dispatched but never started); None
    otherwise. A read: nothing is written."""
    if controller.status not in (RunStatus.FAILED, RunStatus.CANCELLED):
        return None
    pending = state_of(controller).get("pending_occurrence")
    if not isinstance(pending, dict) or pending.get("phase") not in ("admitted", "dispatched"):
        return None
    if pending.get("phase") == "dispatched" and run_store.load(str(pending.get("run_id"))) is not None:
        return None
    return int(pending["index"])


def list_occurrences(
    runtime: Any, automation_id: str, *, cursor: Optional[str] = None, limit: int = 50
) -> Dict[str, Any]:
    """Occurrences, newest first, from the automation's ledger: `Page{items, next_cursor}`.

    Item: `{index, run_id, run_ids, attempts, revision, event_id, fired_at,
    trigger: {source_id, source_version}, user_turn, task, status, finished_at,
    notify, attention, error, error_detail, not_started?}` (`error`: a failed occurrence's reason, None
    otherwise; `error_detail`: the technical text behind it, when one was recorded); `status` is `admitted | running | backoff | completed
    | failed | cancelled`; `not_started: true` marks the stranded run of a stopped automation
    (no run exists: see `_finish_occurrence_row`). `user_turn` is the run's framed input (the trigger line, then the
    task); `task` is the task as the person wrote it for THAT run (`occurrence_task`: the
    definition's prompt at the revision the run was admitted under; "" when the run has none).
    Prompt artifacts are resolved for the returned page only.
    For the newest occurrence alone, `latest_occurrence` reads only the ledger's tail.
    """
    controller = _load_automation(runtime.run_store, automation_id)
    before = _cursor_index(cursor)
    limit = max(1, min(int(limit), 500))
    rows: Dict[int, Dict[str, Any]] = {}
    tasks: Dict[int, str] = {}
    for rec in automation_records(runtime.ledger_store, automation_id, *_OCCURRENCE_RECORDS, *_DEFINITION_RECORDS):
        if rec["name"] in _DEFINITION_RECORDS:
            definition = rec["payload"].get("definition") or {}
            tasks[int(definition.get("revision") or 0)] = occurrence_task(definition)
            continue
        _fold_occurrence_record(rows, rec)
    for row in rows.values():
        row["task"] = tasks.get(int(row.get("revision") or 0), "")
    ordered = sorted((r for i, r in rows.items() if before is None or i < before), key=lambda r: -r["index"])
    page = [_finish_occurrence_row(runtime, r, controller) for r in ordered[:limit]]
    next_cursor = f"{OCCURRENCE_CURSOR_PREFIX}{page[-1]['index']}" if len(ordered) > limit else None
    return {"items": page, "next_cursor": next_cursor}


def latest_occurrence(runtime: Any, automation_id: str, *, user_turn: bool = True) -> Optional[Dict[str, Any]]:
    """The newest occurrence (`list_occurrences(limit=1)["items"][0]`, same row), or None.

    Reads the automation's ledger NEWEST first and stops at the newest `automation.admitted`
    record (indexes are admitted in append order, so it is the highest one; that occurrence's
    later records follow it): a JSONL ledger is read from its tail, a few records, whatever
    the automation's history (2026-10-26: `list_occurrences(limit=1)` read every record of
    the ledger and resolved every past prompt artifact per summary row). `user_turn=False`
    skips resolving the prompt (a summary does not show it; the row's `user_turn` is None).
    """
    controller = _load_automation(runtime.run_store, automation_id)
    tail: List[Dict[str, Any]] = []
    for rec in automation_records_newest_first(runtime.ledger_store, automation_id, *_OCCURRENCE_RECORDS):
        tail.append(rec)
        if rec["name"] == "automation.admitted":
            break
    else:
        return None
    rows: Dict[int, Dict[str, Any]] = {}
    for rec in reversed(tail):
        _fold_occurrence_record(rows, rec)
    row = rows[max(rows)]
    definition = definition_of(controller)
    if int(row.get("revision") or 0) == int(definition["revision"]):
        row["task"] = occurrence_task(definition)
    else:  # the newest run predates an edit: the definition it ran under (a full read, rare)
        row["task"] = next((occurrence_task(r["payload"].get("definition") or {})
                            for r in automation_records(runtime.ledger_store, automation_id, *_DEFINITION_RECORDS)
                            if int((r["payload"].get("definition") or {}).get("revision") or 0) == int(row.get("revision") or 0)), "")
    if not user_turn:
        row = {**row, "_prompt": None}
    return _finish_occurrence_row(runtime, row, controller)


NOT_RECORDED = object()


def _valid_summary(summary: Any) -> bool:
    """A recorded summary a reader may trust (else it reads the ledger)."""
    if summary is None:
        return True
    if not isinstance(summary, dict):
        return False
    if not isinstance(summary.get("index"), int) or not isinstance(summary.get("run_id"), str) or not isinstance(summary.get("status"), str):
        return False
    child = summary.get("child")
    if child is not None:
        tokens = child.get("context_used_tokens") if isinstance(child, dict) else "bad"
        if not isinstance(child, dict) or not isinstance(child.get("answer"), str) or not (tokens is None or (isinstance(tokens, int) and not isinstance(tokens, bool))):
            return False
    return True


def recorded_latest_occurrence(runtime: Any, controller: RunState) -> Any:
    """`(row, child_facts)` of the newest occurrence from the controller's own state
    (`occurrence_summary`, kept by every occurrence decision), with no ledger read; None when the
    automation never had one; `NOT_RECORDED` when its state has no such record (a state written
    before it existed, not yet backfilled) or a malformed one: the caller then reads the ledger
    (`latest_occurrence`). `row` is `latest_occurrence(..., user_turn=False)` without `task`;
    `child_facts` is `{answer, context_used_tokens}` of the occurrence's run when the decision that
    completed it read that run, else None."""
    from .ledger import OCCURRENCE_SUMMARY_KEY

    state = state_of(controller)
    if OCCURRENCE_SUMMARY_KEY not in state or not _valid_summary(state.get(OCCURRENCE_SUMMARY_KEY)):
        return NOT_RECORDED
    summary = state.get(OCCURRENCE_SUMMARY_KEY)
    if summary is None:
        return None
    row = {k: copy.deepcopy(v) for k, v in summary.items() if k != "child"}
    row["_prompt"] = None
    row.setdefault("_last_at", None)
    facts = summary.get("child")
    return _finish_occurrence_row(runtime, row, controller), (dict(facts) if facts is not None else None)


def _completed_records_with_seq(ledger_store: Any, automation_id: str) -> Iterator[Dict[str, Any]]:
    """The ledger's `automation.completed` records with their `seq`, as stored: a JSONL ledger is
    read forwards and only those lines are parsed (the others, the bulky admissions included, are
    skipped unparsed); any other store is listed."""
    from ..storage.json_files import JsonlLedgerStore
    from .ledger import _innermost

    inner = _innermost(ledger_store)
    if not isinstance(inner, JsonlLedgerStore):
        yield from ledger_store.list(automation_id)
        return
    path = inner._path(automation_id)
    if not path.exists():
        return
    with open(path, "rb") as f:
        for raw in f:
            if b"automation.completed" not in raw:
                continue
            try:
                rec = json.loads(raw)
            except ValueError:
                continue  # a damaged line: its item, if any, stays a hole (the reader reads the ledger)
            if isinstance(rec, dict):
                yield rec


def backfill_automation_state(runtime: Any, automation_id: str) -> bool:
    """The ONE fallback for automations created before the controller kept `occurrence_summary`
    and `attention_rows`: compute what its state lacks from its ledger and the occurrence's run,
    exactly as the decisions would have kept it, and record it. Run by the process that runs the
    controllers (the runner, at its start), under the run's mutation lock, on a fresh load (so no
    decision can interleave). True when it recorded something."""
    from ..core.runtime import run_mutation_lock
    from .controller import occurrence_child_facts
    from .ledger import ANSWER_HEAD_MAX, ATTENTION_ROWS_KEY, ATTENTION_ROWS_MAX, OCCURRENCE_SUMMARY_KEY, record_name, record_payload

    with run_mutation_lock(str(automation_id)):
        controller = runtime.run_store.load(str(automation_id))
        if controller is None:
            return False
        state = state_of(controller)
        need_summary = OCCURRENCE_SUMMARY_KEY not in state or not _valid_summary(state.get(OCCURRENCE_SUMMARY_KEY))
        need_rows = not isinstance(state.get(ATTENTION_ROWS_KEY), dict)
        if state.get("intent") or not (need_summary or need_rows):
            return False
        if need_summary:
            tail: List[Dict[str, Any]] = []
            for rec in automation_records_newest_first(runtime.ledger_store, automation_id, *_OCCURRENCE_RECORDS):
                tail.append(rec)
                if rec["name"] == "automation.admitted":
                    break
            else:
                tail = []
            summary: Optional[Dict[str, Any]] = None
            if tail:
                rows: Dict[int, Dict[str, Any]] = {}
                for rec in reversed(tail):
                    _fold_occurrence_record(rows, rec)
                row = rows[max(rows)]
                summary = {k: v for k, v in row.items() if k != "_prompt"}
                if row.get("status") in ("completed", "failed", "cancelled") and row.get("run_id"):
                    child = runtime.run_store.load(str(row["run_id"]))
                    if child is not None and child.status in (RunStatus.COMPLETED, RunStatus.FAILED, RunStatus.CANCELLED):
                        try:
                            outcome = normalize_occurrence_output(child, artifact_store=runtime.artifact_store, lazy=True)
                        except Exception:  # noqa: BLE001 - an unreadable answer: the reader reads the run
                            outcome = None
                        if outcome is not None:
                            facts = occurrence_child_facts(child, outcome)
                            summary["child"] = {"answer": facts["answer"][:ANSWER_HEAD_MAX], "context_used_tokens": facts["context_used_tokens"]}
            state[OCCURRENCE_SUMMARY_KEY] = summary
        if need_rows:
            found: Dict[str, int] = {}
            for rec in _completed_records_with_seq(runtime.ledger_store, str(automation_id)):
                if not isinstance(rec, dict) or record_name(rec) != "automation.completed" or not isinstance(rec.get("seq"), int):
                    continue
                att = record_payload(rec).get("attention")
                if isinstance(att, dict) and int(att.get("seq") or 0):
                    found[str(int(att["seq"]))] = int(rec["seq"])
            state[ATTENTION_ROWS_KEY] = dict(sorted(found.items(), key=lambda kv: int(kv[0]))[-ATTENTION_ROWS_MAX:])
        runtime.run_store.save(controller)
        return True


# --- discussion --------------------------------------------------------------------------


def automation_timeline_messages(
    runtime: Any,
    automation_id: str,
    *,
    through_occurrence: int,
    workspace_root: str,
    mounted_workspace: str,
    max_tokens: int = HISTORY_REPLAY_MAX_TOKENS,
) -> ReplayedHistory:
    """The automation's conversation through occurrence N, whatever its context mode.

    One user/assistant pair per finished occurrence 1..N, oldest first (its
    last attempt): the occurrence's trigger/task turn and its answer. A failed
    or stopped occurrence is kept, its answer stating so (the timeline stays
    whole). The pairs fold under the one history window
    (`session_history.fold_history_window`: the most recent `max_tokens` of
    whole turns, never a cut message); the first kept user message starts with
    a summary line naming the automation, how many occurrences exist and how
    many are shown (the drop notice, ADR-0026 §1), and where the automation's
    files are mounted (read-only) next to the discussion's own writable
    workspace. The window's receipt is `.report`.
    """
    definition = definition_of(_load_automation(runtime.run_store, automation_id))
    admitted: Dict[int, Dict[str, Any]] = {}
    completed: Dict[int, Dict[str, Any]] = {}
    for rec in automation_records(runtime.ledger_store, automation_id, "automation.admitted", "automation.completed"):
        p = rec["payload"]
        (admitted if rec["name"] == "automation.admitted" else completed)[int(p["index"])] = p
    pairs: List[List[Dict[str, Any]]] = []
    for index in sorted(i for i in completed if i <= through_occurrence and i in admitted):
        done = completed[index]
        prepared = resolve_strict(admitted[index]["prepared"], artifact_store=runtime.artifact_store)
        prompt = (prepared.get("input_data") or {}).get("prompt")
        envelope = admitted[index].get("trigger_envelope") or {}
        user = prompt if isinstance(prompt, str) and prompt.strip() else (
            f"[Trigger {envelope.get('source_id')}@{envelope.get('source_version')} · occurrence {index}"
            f" · fired {envelope.get('fired_at')}]"
        )
        if done["status"] == "completed":
            child = runtime.run_store.load(done["run_id"])
            if child is None:
                raise LookupError(f"occurrence {index} run {done['run_id']} is missing")
            answer = normalize_occurrence_output(child, artifact_store=runtime.artifact_store)["answer"]
            answer = answer if answer.strip() else "(The occurrence completed without a text answer.)"
        elif done["status"] == "failed":
            body = done.get("error") or (done.get("attention") or {}).get("body") or "no error recorded"
            answer = f"(This occurrence failed after {done['attempts']} attempt(s): {body})"
        else:
            answer = "(This occurrence was stopped before it finished.)"
        meta = {"kind": "automation_occurrence", "run_id": done["run_id"], "occurrence_index": index}
        pairs.append([
            {"role": "user", "content": user, "metadata": dict(meta)},
            {"role": "assistant", "content": answer, "metadata": dict(meta)},
        ])
    kept, report = fold_history_window(pairs, max_tokens=max_tokens)
    if not kept:
        return ReplayedHistory(report=report)

    def _summary(shown: int) -> str:
        return (
            f"[Automation \"{definition['title']}\": {len(pairs)} occurrence(s) through occurrence {through_occurrence}, "
            f"showing the last {shown}. The automation's files are mounted READ-ONLY at {mounted_workspace}; "
            f"your own workspace {workspace_root} is writable.]\n"
        )

    # The summary line is one line of framing, not counted against the window.
    kept[0][0] = {**kept[0][0], "content": f"{_summary(len(kept))}{kept[0][0]['content']}"}
    return ReplayedHistory([m for pair in kept for m in pair], report=report)


def start_discussion(
    runtime: Any,
    *,
    automation_id: str,
    occurrence_index: int,
    request_id: str,
    prompt: str,
    workspace_root: str,
    actor_id: Optional[str] = None,
) -> Dict[str, str]:
    """Start (or re-find) a discussion forked from occurrence `occurrence_index`.

    A new ROOT run (run id `uuid5(automation_id, "discuss:" + request_id)`) in
    session `discussion-session:<that run id>`, so request ids are scoped to
    the automation; the same request replays to the same discussion and a
    different request under the same id is an `identity_conflict`.

    It runs the occurrence's workflow with its frozen inputs and `prompt` as
    the new user turn, seeded once (`_meta.discussion.seed_messages`) with the
    automation's whole conversation through that occurrence
    (`automation_timeline_messages`). It works in its OWN writable
    `workspace_root` (allocated by the host); the automation's workspace is
    mounted alongside, readable and read-only
    (`_runtime.workspace_read_only_paths`). Nothing is ever written back into
    the automation's session, state or workspace.
    """
    from ..utils.workspace_paths import BUILTIN_ALLOW_KEY, BUILTIN_DENY_KEY, READ_ONLY_PATHS_KEY

    if not isinstance(prompt, str) or not prompt.strip():
        raise AutomationError("prompt must be a non-empty string", reason_code="invalid_request", field="prompt")
    if not isinstance(request_id, str) or not request_id.strip():
        raise AutomationError("request_id must be a non-empty string", reason_code="invalid_request", field="request_id")
    own_workspace = validate_workspace_root(workspace_root)
    _load_automation(runtime.run_store, automation_id)
    index = int(occurrence_index)
    admitted = find_by_idempotency_key(runtime.ledger_store, automation_id, record_key("automation.admitted", automation_id, index))
    if admitted is None:
        raise AutomationError(
            f"Automation {automation_id} has no occurrence {index}.", reason_code="occurrence_not_found", field="occurrence_index"
        )
    admitted_p = record_payload(admitted)
    completed = find_by_idempotency_key(runtime.ledger_store, automation_id, record_key("automation.completed", automation_id, index))
    seed_run_id = record_payload(completed)["run_id"] if completed is not None else admitted_p["run_id"]
    prepared = resolve_strict(admitted_p["prepared"], artifact_store=runtime.artifact_store)
    mounted = prepared["workspace_root"]
    if os.path.normpath(own_workspace) == os.path.normpath(mounted):
        raise AutomationError(
            "a discussion needs its own workspace, not the automation's", reason_code="invalid_request", field="workspace_root"
        )

    workflow = runtime.workflow_registry.get(prepared["workflow_id"]) if runtime.workflow_registry is not None else None
    if workflow is None:
        raise LookupError(f"workflow {prepared['workflow_id']!r} of occurrence {index} is not registered on this runtime")

    seed = automation_timeline_messages(
        runtime, automation_id, through_occurrence=index, workspace_root=own_workspace, mounted_workspace=mounted
    )
    ids = discussion_ids(automation_id, request_id)
    input_data = copy.deepcopy(prepared["input_data"])
    input_data["prompt"] = prompt
    # A discussion is an ordinary interactive chat: the automation's unattended
    # tool grant never rides into it (tools ask as in any chat).
    rt_in = input_data.get("_runtime")
    if isinstance(rt_in, dict) and (rt_in.get("tool_policy") or {}).get("source") == AUTOMATION_GRANT_SOURCE:
        input_data["_runtime"] = {k: v for k, v in rt_in.items() if k != "tool_policy"}
    # The fork reads its seed whatever the occurrence's inputs said (an
    # independent occurrence's frozen inputs carry use_context=False).
    apply_context_mode(input_data, mode="discussion")
    context = input_data.get("context") if isinstance(input_data.get("context"), dict) else {}
    input_data["context"] = {**context, "messages": list(seed)}
    meta = input_data.get("_meta") if isinstance(input_data.get("_meta"), dict) else {}
    meta["discussion"] = {
        "automation_id": automation_id,
        "occurrence_index": index,
        "revision": int(admitted_p["revision"]),
        "seed_run_id": seed_run_id,
        "request_id": request_id,
        "discussion_root_run_id": ids["run_id"],
        "mounted_workspace": mounted,
        "seed_messages": list(seed),
    }
    meta["creation_digest"] = request_digest(
        {"automation_id": automation_id, "occurrence_index": index, "request_id": request_id, "prompt": prompt,
         "workspace_root": own_workspace}
    )
    input_data["_meta"] = meta
    # Own workspace, writable; the automation's workspace mounted alongside
    # (reachable through the allowed-paths mount) and read-only.
    input_data["workspace_root"] = own_workspace
    input_data["workspace_access_mode"] = "workspace_or_allowed"
    allowed = input_data.get("workspace_allowed_paths")
    allowed = [a for a in allowed if isinstance(a, str)] if isinstance(allowed, list) else []
    input_data["workspace_allowed_paths"] = [*allowed, mounted] if mounted not in allowed else allowed
    # Host protection: the occurrence's frozen inputs carry the host's built-in
    # deny prefixes (its data dir, credential folders) and allow ONLY the
    # automation's workspace. The discussion's own folder is host-allocated
    # (often under that data dir) and was checked above to differ from the
    # mount, so both roots are allowed explicitly; the deny prefixes stay as
    # they are and nothing client-controlled is widened.
    if input_data.get(BUILTIN_DENY_KEY):
        input_data[BUILTIN_ALLOW_KEY] = [own_workspace, mounted]
    input_data.pop(READ_ONLY_KEY, None)
    runtime_ns = input_data.get("_runtime") if isinstance(input_data.get("_runtime"), dict) else {}
    runtime_ns = {k: v for k, v in runtime_ns.items() if k != READ_ONLY_KEY}
    input_data["_runtime"] = {
        **runtime_ns,
        READ_ONLY_PATHS_KEY: [mounted],
        # The history window's receipt for the seed (ADR-0026: observable).
        "session_history": {**seed.report, "strict": True, "session_kind": "discussion"},
    }
    from ..core.run_identity import RunIdentityConflict

    try:
        runtime.start(
            workflow=workflow, vars=input_data, session_id=ids["session_id"], run_id=ids["run_id"], actor_id=actor_id
        )
    except RunIdentityConflict as exc:
        raise AutomationError(
            f"request_id {request_id!r} was already used for a different discussion of this automation",
            reason_code="identity_conflict",
            field="request_id",
        ) from exc
    return {"session_id": ids["session_id"], "run_id": ids["run_id"], "session_kind": "discussion"}


# --- legacy -------------------------------------------------------------------------------


def adopt_legacy_schedule_projection(run: RunState) -> Dict[str, Any]:
    """Read-only summary of a legacy `scheduled:*` wrapper root (`legacy: true`).

    Legacy roots keep their existing controls (pause/resume/cancel); nothing is
    migrated or written.
    """
    meta = (run.vars.get("_meta") or {}) if isinstance(run.vars, dict) else {}
    schedule = meta.get("schedule")
    if not isinstance(schedule, dict) or schedule.get("kind") != "scheduled_run":
        raise AutomationError(f"run {run.run_id} is not a legacy scheduled root", reason_code="automation_not_found")
    config = {
        k: v
        for k, v in (
            ("start_at", schedule.get("start_at")),
            ("every", schedule.get("interval")),
            ("count", schedule.get("repeat_count")),
            ("until", schedule.get("repeat_until")),
        )
        if v is not None
    }
    status = {
        RunStatus.COMPLETED: "completed",
        RunStatus.FAILED: "failed",
        RunStatus.CANCELLED: "archived",
    }.get(run.status, "active")
    from ..core.vars import is_paused_vars

    if status == "active" and is_paused_vars(run.vars):
        status = "paused"
    return {
        "automation_id": run.run_id,
        "title": str(schedule.get("target_flow_id") or schedule.get("target_workflow_id") or run.workflow_id),
        "status": status,
        "trigger": {"binding_id": None, "source_id": "schedule", "source_version": 1, "config": config},
        "context_mode": "growing" if schedule.get("share_context") else "independent",
        "target": {
            "workflow_id": schedule.get("target_workflow_id"),
            "bundle_ref": schedule.get("target_bundle_ref"),
            "flow_id": schedule.get("target_flow_id"),
        },
        "legacy": True,
        "revision": None,
        "created_at": schedule.get("created_at") or run.created_at,
        "updated_at": run.updated_at,
        "capabilities": ["pause", "resume", "cancel"],
        "session_kind": "automation",
    }


# --- standalone host loop -----------------------------------------------------------------


def drive_automation(runtime: Any, automation_id: str, *, max_rounds: int = 50) -> RunState:
    """Advance an automation until it parks (for hosts without a run loop, and tests).

    Ticks the controller; when it waits on its occurrence, ticks that child
    (which needs its workflow in `runtime.workflow_registry`) and resumes the
    controller once the child is terminal. Stops when the controller parks on
    its wake wait, ends, or the occurrence waits on something else (a human).
    """
    spec = controller_workflow_spec()
    state = runtime.get_state(automation_id)
    for _ in range(max_rounds):
        if state.status == RunStatus.RUNNING:
            state = runtime.tick(workflow=spec, run_id=automation_id)
            continue
        if state.status != RunStatus.WAITING or state.waiting is None:
            return state
        if state.waiting.reason != WaitReason.SUBWORKFLOW:
            return state  # parked on its wake wait (or a deadline the caller advances)
        child_id = str((state.waiting.details or {}).get("sub_run_id") or "")
        child = runtime.get_state(child_id)
        if child.status == RunStatus.RUNNING:
            workflow = runtime.workflow_registry.get(child.workflow_id)
            if workflow is None:
                raise LookupError(f"occurrence workflow {child.workflow_id!r} is not registered")
            child = runtime.tick(workflow=workflow, run_id=child_id)
        if child.status in (RunStatus.COMPLETED, RunStatus.FAILED, RunStatus.CANCELLED):
            output = child.output if child.status == RunStatus.COMPLETED else {"success": False, "error": child.error}
            state = runtime.resume(
                workflow=spec,
                run_id=automation_id,
                wait_key=state.waiting.wait_key,
                payload={"sub_run_id": child_id, "output": output},
            )
            continue
        if child.status == RunStatus.WAITING:
            return state
    return state


__all__ = [
    "NOT_RECORDED",
    "adopt_legacy_schedule_projection",
    "backfill_automation_state",
    "recorded_latest_occurrence",
    "create_automation",
    "drive_automation",
    "get_automation",
    "latest_occurrence",
    "list_occurrences",
    "automation_timeline_messages",
    "start_discussion",
]
