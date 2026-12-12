"""Automation ledger records and the decision protocol (contract A, amendment 7).

Every controller transition and every command application is a DECISION:

1. reconcile: finish a decision that was appended but whose state change was
   not saved (a crash between the two);
2. look the decision's idempotency key up exactly — present means it was
   already decided: return it, append nothing;
3. decide from the persisted state;
4. record the INTENT (`_runtime.automation.intent = {key, state_version}`) and
   save the run;
5. append the decision record (it carries `state_version = n + 1` and the full
   state `delta`);
6. apply the delta, set `state_version = n + 1`, clear the intent, save.

A crash after (4) leaves an intent whose key is either absent from the ledger
(the decision never happened: the intent is dropped) or present (the delta is
applied). So reconciliation is one exact key lookup, never a ledger scan, and
at most one decision can ever be outstanding. Keys are checked, never assumed
unique: the SQLite ledger does not enforce idempotency-key uniqueness.

Records are ordinary StepRecords: `effect.type = "emit_event"`,
`effect.payload = {name, payload}`, `idempotency_key =
"automation:<name>:<automation_id>:<discriminator>"`.
"""

from __future__ import annotations

import copy
import json
from typing import Any, Dict, Iterator, List, Mapping, Optional, Tuple

from ..core.models import RunState, StepRecord, StepStatus
from .consumers import delta_changes_consumers, invalidate_active_consumers
from .models import SCHEMA_VERSION

EMIT_EVENT = "emit_event"
RECORD_PREFIX = "automation."


def record_key(name: str, automation_id: str, discriminator: Any) -> str:
    """`automation:<name>:<automation_id>:<discriminator>` (name without the `automation.` prefix)."""
    short = name[len(RECORD_PREFIX):] if name.startswith(RECORD_PREFIX) else name
    return f"automation:{short}:{automation_id}:{discriminator}"


# --- exact key lookup -----------------------------------------------------------


def _innermost(store: Any) -> Any:
    seen = 0
    cur = store
    while seen < 8:
        inner = getattr(cur, "_inner", None)
        if inner is None:
            return cur
        cur = inner
        seen += 1
    return cur


def _has_exact_point_lookup(store: Any) -> bool:
    from ..storage.sqlite import SqliteLedgerStore

    return isinstance(_innermost(store), SqliteLedgerStore)


def find_by_idempotency_key(ledger_store: Any, run_id: str, key: str) -> Optional[Dict[str, Any]]:
    """The ledger record of `run_id` whose idempotency key is exactly `key`, or None.

    Exact, unlike `LedgerStore.find_completed_result` (a tail-window probe
    for effect replay): SQLite ledgers answer "is it there?" with their indexed
    point query and are read in full only on a hit (rare: crash recovery or a
    replayed command); other stores are scanned in full. The oldest matching
    record wins, as for effect replay.
    """
    if _has_exact_point_lookup(ledger_store):
        if ledger_store.find_completed_result(run_id, key) is None:
            return None
    for record in ledger_store.list(run_id):
        if isinstance(record, dict) and record.get("idempotency_key") == key and record.get("status") == StepStatus.COMPLETED.value:
            return record
    return None


def record_payload(record: Mapping[str, Any]) -> Dict[str, Any]:
    effect = record.get("effect") or {}
    payload = (effect.get("payload") or {}).get("payload")
    if not isinstance(payload, dict):
        raise ValueError(f"ledger record {record.get('idempotency_key')!r} is not an automation record")
    return payload


def record_name(record: Mapping[str, Any]) -> Optional[str]:
    effect = record.get("effect") if isinstance(record, Mapping) else None
    if not isinstance(effect, Mapping) or effect.get("type") != EMIT_EVENT:
        return None
    name = (effect.get("payload") or {}).get("name")
    return name if isinstance(name, str) and name.startswith(RECORD_PREFIX) else None


def automation_records(ledger_store: Any, automation_id: str, *names: str) -> List[Dict[str, Any]]:
    """`[{name, payload, key}]` of the automation's records (all, or only `names`), in append order."""
    wanted = set(names)
    out: List[Dict[str, Any]] = []
    for record in ledger_store.list(automation_id):
        name = record_name(record)
        if name is None or (wanted and name not in wanted):
            continue
        out.append({"name": name, "payload": record_payload(record), "key": record.get("idempotency_key")})
    return out


def _ledger_records_newest_first(ledger_store: Any, run_id: str, *, contains: Tuple[bytes, ...] = ()) -> Iterator[Dict[str, Any]]:
    """The run's ledger records, NEWEST first, lazily.

    A JSONL ledger (the file store, under any of the plain-delegating wrappers:
    offloading, hash chain, observable) is read BACKWARDS in blocks, so a caller
    that stops early reads only the tail of the file, never the whole history.
    Any other store is listed and reversed (SQLite and in-memory list cheaply).
    `contains`: a JSONL line holding none of these byte strings is skipped unparsed
    (a fast reject only: callers still check the parsed record).
    The records are the ones `list()` returns: the wrappers' `list()` delegates
    unchanged to the backend, so the backend file IS the read surface.
    """
    from ..storage.json_files import JsonlLedgerStore

    inner = _innermost(ledger_store)
    if not isinstance(inner, JsonlLedgerStore):
        yield from reversed(ledger_store.list(run_id))
        return
    path = inner._path(str(run_id))
    if not path.exists():
        return
    decoder = json.JSONDecoder()
    for raw in _reverse_lines(path):
        if contains and not any(c in raw for c in contains):
            continue
        line = raw.decode("utf-8", errors="replace").strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            # Concatenated objects on one line (a crashed writer): the same
            # best-effort recovery as `JsonlLedgerStore.list`, newest first.
            recovered: List[Dict[str, Any]] = []
            i = 0
            while i < len(line):
                while i < len(line) and line[i].isspace():
                    i += 1
                if i >= len(line):
                    break
                try:
                    obj, i = decoder.raw_decode(line, idx=i)
                except json.JSONDecodeError:
                    break
                if isinstance(obj, dict):
                    recovered.append(obj)
            yield from reversed(recovered)
            continue
        if isinstance(record, dict):
            yield record


def automation_records_oldest_first(ledger_store: Any, automation_id: str, *names: str) -> Iterator[Dict[str, Any]]:
    """`automation_records` lazily, in append order: stop iterating and the rest of the ledger is
    never read (a JSONL ledger is read forwards, line by line, skipping unmatched lines unparsed)."""
    from ..storage.json_files import JsonlLedgerStore

    wanted = set(names)
    contains = tuple(n.encode("ascii") for n in wanted) if wanted else (RECORD_PREFIX.encode("ascii"),)
    inner = _innermost(ledger_store)
    if not isinstance(inner, JsonlLedgerStore):
        for rec in automation_records(ledger_store, automation_id, *names):
            yield rec
        return
    path = inner._path(str(automation_id))
    if not path.exists():
        return
    with open(path, "rb") as f:
        for raw in f:
            if not any(c in raw for c in contains):
                continue
            line = raw.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            try:
                records = [json.loads(line)]
            except json.JSONDecodeError:
                # Concatenated objects on one line (a crashed writer): the same best-effort
                # recovery as `JsonlLedgerStore.list` and the backwards reader.
                decoder = json.JSONDecoder()
                records, i = [], 0
                while i < len(line):
                    while i < len(line) and line[i].isspace():
                        i += 1
                    if i >= len(line):
                        break
                    try:
                        obj, i = decoder.raw_decode(line, idx=i)
                    except json.JSONDecodeError:
                        break
                    records.append(obj)
            for record in records:
                if not isinstance(record, dict):
                    continue
                name = record_name(record)
                if name is None or (wanted and name not in wanted):
                    continue
                yield {"name": name, "payload": record_payload(record), "key": record.get("idempotency_key")}


def _reverse_lines(path: Any, *, block: int = 65536) -> Iterator[bytes]:
    """The file's lines (split on b"\\n" only, the writer's discipline), last first.

    A line longer than a block is gathered from its chunks once (no repeated
    concatenation)."""
    with open(path, "rb") as f:
        f.seek(0, 2)
        pos = f.tell()
        pending: List[bytes] = []  # pieces of the line being gathered, newest piece first
        while pos > 0:
            size = min(block, pos)
            pos -= size
            f.seek(pos)
            chunk = f.read(size)
            cut = chunk.rfind(b"\n")
            if cut < 0:
                pending.append(chunk)
                continue
            pending.append(chunk[cut + 1 :])
            yield b"".join(reversed(pending))
            parts = chunk[:cut].split(b"\n")
            for line in reversed(parts[1:]):
                yield line
            pending = [parts[0]]
        if pending:
            yield b"".join(reversed(pending))


def automation_records_newest_first(ledger_store: Any, automation_id: str, *names: str) -> Iterator[Dict[str, Any]]:
    """`automation_records`, NEWEST first and lazy: stop iterating and the rest of the
    ledger is never read (a JSONL ledger is read backwards from its end)."""
    wanted = set(names)
    # Record names are plain ASCII: they appear verbatim in the serialized line.
    contains = tuple(n.encode("ascii") for n in wanted) if wanted else (RECORD_PREFIX.encode("ascii"),)
    for record in _ledger_records_newest_first(ledger_store, automation_id, contains=contains):
        name = record_name(record)
        if name is None or (wanted and name not in wanted):
            continue
        yield {"name": name, "payload": record_payload(record), "key": record.get("idempotency_key")}


# --- run-state accessors ----------------------------------------------------------


def definition_of(run: RunState) -> Dict[str, Any]:
    meta = run.vars.get("_meta") if isinstance(run.vars, dict) else None
    definition = meta.get("automation") if isinstance(meta, dict) else None
    if not isinstance(definition, dict):
        raise LookupError(f"run {run.run_id} is not an automation (no vars._meta.automation)")
    return definition


def state_of(run: RunState) -> Dict[str, Any]:
    rt = run.vars.get("_runtime") if isinstance(run.vars, dict) else None
    state = rt.get("automation") if isinstance(rt, dict) else None
    if not isinstance(state, dict):
        raise LookupError(f"run {run.run_id} is not an automation (no vars._runtime.automation)")
    return state


def _apply_delta(run: RunState, delta: Mapping[str, Any]) -> None:
    state = state_of(run)
    for key, value in (delta.get("state") or {}).items():
        state[key] = copy.deepcopy(value)
    if "definition" in delta:
        run.vars.setdefault("_meta", {})["automation"] = copy.deepcopy(delta["definition"])


def _step_record(run: RunState, *, name: str, key: str, payload: Dict[str, Any], node_id: str, at: str) -> StepRecord:
    return StepRecord(
        run_id=run.run_id,
        step_id=key,
        node_id=node_id,
        status=StepStatus.COMPLETED,
        effect={"type": EMIT_EVENT, "payload": {"name": name, "payload": payload}, "result_key": None},
        result={"name": name, "state_version": payload.get("state_version")},
        started_at=at,
        ended_at=at,
        actor_id=run.actor_id,
        session_id=run.session_id,
        idempotency_key=key,
    )


# --- the protocol -------------------------------------------------------------------


def reconcile(run: RunState, *, run_store: Any, ledger_store: Any) -> bool:
    """Finish or drop an outstanding decision intent; True when the run was saved."""
    state = state_of(run)
    intent = state.get("intent")
    if not intent:
        return False
    record = find_by_idempotency_key(ledger_store, run.run_id, intent["key"])
    changed = False
    if record is not None:
        payload = record_payload(record)
        if int(payload.get("state_version") or 0) > int(state.get("state_version") or 0):
            _apply_delta(run, payload.get("delta") or {})
            state["state_version"] = int(payload["state_version"])
            changed = delta_changes_consumers(payload.get("delta"))
    state["intent"] = None
    run_store.save(run)
    if changed:
        invalidate_active_consumers(run_store)
    return True


#: The controller state key holding the newest occurrence's row (`occurrence_summary`): the fold of
#: its occurrence records (`service._fold_occurrence_record`), kept by every decision that appends
#: one, in that decision's own delta (so a crash between the record and the save replays it).
OCCURRENCE_SUMMARY_KEY = "occurrence_summary"
#: Ledger seq of the `automation.completed` record of each attention item: `{str(attention seq):
#: ledger seq}`. Set after the record's append (not in its delta): a crash in between leaves a
#: hole, and a reader then reads the ledger as before.
ATTENTION_ROWS_KEY = "attention_rows"
ATTENTION_ROWS_MAX = 500
#: The occurrence's answer kept with its summary (a list shows its first characters).
ANSWER_HEAD_MAX = 1000
_SUMMARY_RECORDS = ("automation.admitted", "automation.dispatched", "automation.retry_scheduled", "automation.completed")


def _summary_after(state: Mapping[str, Any], name: str, payload: Mapping[str, Any], child_facts: Optional[Mapping[str, Any]]) -> Any:
    """The `occurrence_summary` after this record, or `...` when it cannot be known (a record of
    an occurrence whose admission predates the summary: the key stays as it is)."""
    from .service import _fold_occurrence_record

    prev = state.get(OCCURRENCE_SUMMARY_KEY)
    rows: Dict[int, Dict[str, Any]] = {}
    if name != "automation.admitted":
        if not isinstance(prev, dict) or int(prev.get("index") or -1) != int(payload.get("index") or -2):
            return ...
        rows[int(prev["index"])] = {k: copy.deepcopy(v) for k, v in prev.items() if k != "child"}
        rows[int(prev["index"])]["_prompt"] = None
    _fold_occurrence_record(rows, {"name": name, "payload": dict(payload)})
    row = rows.get(int(payload["index"]))
    if row is None:
        return ...
    out = {k: v for k, v in row.items() if k != "_prompt"}
    if name == "automation.completed" and child_facts is not None:
        out["child"] = {"answer": str(child_facts.get("answer") or "")[:ANSWER_HEAD_MAX],
                        "context_used_tokens": child_facts.get("context_used_tokens")}
    return out


def commit_decision(
    run: RunState,
    *,
    run_store: Any,
    ledger_store: Any,
    name: str,
    key: str,
    fields: Mapping[str, Any],
    delta: Mapping[str, Any],
    at: str,
    node_id: str = "automation",
    command_id: Optional[str] = None,
    child_facts: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Steps 2 and 4-6 of the protocol (the caller reconciled and decided).

    Returns the decision payload — the existing one when `key` was already decided.
    An occurrence record also updates `occurrence_summary` in the same delta; `child_facts`
    (`{answer, context_used_tokens}` of the occurrence's run, given by the code that read it
    when it completed) are kept with a completed occurrence's summary.
    """
    existing = find_by_idempotency_key(ledger_store, run.run_id, key)
    if existing is not None:
        return record_payload(existing)
    state = state_of(run)
    version = int(state.get("state_version") or 0) + 1
    revision = int((delta.get("definition") or definition_of(run))["revision"])
    base: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "automation_id": run.run_id,
        "revision": revision,
        "at": at,
        "state_version": version,
        **copy.deepcopy(dict(fields)),
    }
    if name in _SUMMARY_RECORDS:
        summary = _summary_after(state, name, base, child_facts)
        if summary is not ...:
            delta = {**dict(delta), "state": {**dict(delta.get("state") or {}), OCCURRENCE_SUMMARY_KEY: summary}}
    payload: Dict[str, Any] = {**base, "delta": copy.deepcopy(dict(delta))}
    if command_id is not None:
        payload["command_id"] = command_id
    state["intent"] = {"key": key, "state_version": version}
    run_store.save(run)
    seq = ledger_store.append(_step_record(run, name=name, key=key, payload=payload, node_id=node_id, at=at))
    _apply_delta(run, delta)
    attention = fields.get("attention") if name == "automation.completed" else None
    if isinstance(attention, dict) and int(attention.get("seq") or 0) and isinstance(seq, int):
        rows = state.get(ATTENTION_ROWS_KEY) if isinstance(state.get(ATTENTION_ROWS_KEY), dict) else {}
        rows = {**rows, str(int(attention["seq"])): int(seq)}
        if len(rows) > ATTENTION_ROWS_MAX:  # the newest items: an older unseen range reads the ledger
            rows = dict(sorted(rows.items(), key=lambda kv: int(kv[0]))[-ATTENTION_ROWS_MAX:])
        state[ATTENTION_ROWS_KEY] = rows
    state["state_version"] = version
    state["intent"] = None
    run_store.save(run)
    if delta_changes_consumers(delta):
        invalidate_active_consumers(run_store)  # a new definition, or paused/exhausted changed
    return payload


def append_observation(
    run: RunState,
    *,
    ledger_store: Any,
    name: str,
    key: str,
    fields: Mapping[str, Any],
    at: str,
    node_id: str = "automation",
    command_id: Optional[str] = None,
) -> Dict[str, Any]:
    """An observation record (no state change), appended once per key."""
    existing = find_by_idempotency_key(ledger_store, run.run_id, key)
    if existing is not None:
        return record_payload(existing)
    payload: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "automation_id": run.run_id,
        "revision": int(definition_of(run)["revision"]),
        "at": at,
        "state_version": int(state_of(run).get("state_version") or 0),
        "delta": {},
        **copy.deepcopy(dict(fields)),
    }
    if command_id is not None:
        payload["command_id"] = command_id
    ledger_store.append(_step_record(run, name=name, key=key, payload=payload, node_id=node_id, at=at))
    return payload


__all__ = [
    "append_observation",
    "automation_records",
    "automation_records_newest_first",
    "commit_decision",
    "definition_of",
    "find_by_idempotency_key",
    "reconcile",
    "record_key",
    "record_name",
    "record_payload",
    "state_of",
]
