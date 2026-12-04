"""abstractruntime.core.runtime

Minimal durable graph runner (v0.1).

Key semantics:
- `tick()` progresses a run until it blocks (WAITING) or completes.
- Blocking is represented by a persisted WaitState in RunState.
- `resume()` injects an external payload to unblock a waiting run.

Durability note:
This MVP persists checkpoints + a ledger, but does NOT attempt to implement
full Temporal-like replay/determinism guarantees.

We keep the design explicitly modular:
- stores: RunStore + LedgerStore
- effect handlers: pluggable registry
"""

from __future__ import annotations

from dataclasses import dataclass, asdict, is_dataclass, replace as dataclasses_replace
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Optional, List
import copy
import functools
import hashlib
import inspect
import json
import logging
import os
import re
import threading
import uuid
from contextlib import contextmanager

from .config import RuntimeConfig
from .models import (
    Effect,
    EffectType,
    LimitWarning,
    RunState,
    RunStatus,
    StepPlan,
    StepRecord,
    StepStatus,
    WaitReason,
    WaitState,
)
from .spec import WorkflowSpec
from .policy import DefaultEffectPolicy, EffectPolicy
from .progress_channel import effect_delta_callback, effect_progress_callback
from .step_context import StepContext, effect_step_context, current_step_context
from .questions import QUESTION_HISTORY_LIMIT, make_question, question_of, resolution_payload
from .live_deltas import LiveDeltaEmitter, LiveDeltaSink
from .effect_cancellation import (
    EffectInterrupted,
    EffectKilled,
    InflightEffect,
    effect_inflight_scope,
    request_effect_cancel,
    run_cancel_requested,
)
from .tool_scope import ToolScopeError, resolve_tool_scope
from ..storage.base import LedgerStore, RunStore, QueryableRunStore, coerce_ledger_seq, require_create_if_absent
from .run_identity import creation_digest
from .run_attribution import SessionAttributionError, session_attribution
from ..storage.ledger_slim import (
    build_started_payload_index,
    capture_started_payload_digests,
    resolve_result_metadata_markers,
    result_metadata_has_markers,
    slim_result_metadata,
    slim_terminal_effect,
)
from ..storage.serialize import dumps_compact, record_digest
from .health import RuntimeHealth
from .event_keys import build_event_wait_key

logger = logging.getLogger(__name__)

# The entity visit workflow's id (identity/visit_workflow.py VISIT_WORKFLOW_ID).
# Duplicated as a literal because core must not import the identity layer
# (identity imports core); a drift test pins the two spellings equal.
_ENTITY_VISIT_WORKFLOW_ID = "entity-visit@1"


def _accepts_kwarg(fn: Any, name: str) -> bool:
    """Does `fn` take keyword `name` (or **kwargs)? Host-supplied summarizers
    predating the run-route arguments keep working unchanged."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return name in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def _node_refusal_details(exc: BaseException) -> Optional[Dict[str, Any]]:
    """The typed failure record of a node that refused its inputs, or None.

    Reads the refusal contract AbstractCore defines (`backend_selectors.refusal_attributes`)
    with no import of it: the first exception on `exc`'s explicit cause chain whose
    `request_refused` is exactly True, with its `named_by` / `named_by_source`. The record has
    the shape of a refused effect's (`integrations.abstractcore.capability_failures`)."""
    seen: set = set()
    link: Optional[BaseException] = exc
    while link is not None and id(link) not in seen:
        seen.add(id(link))
        if getattr(link, "request_refused", False) is True:
            out: Dict[str, Any] = {
                "failure_kind": "request_refused",
                "message": str(exc),
                "exception": f"{type(exc).__module__}.{type(exc).__qualname__}",
            }
            for key in ("named_by", "named_by_source"):
                value = getattr(link, key, None)
                if isinstance(value, str) and value.strip():
                    out[key] = value.strip()
            return out
        link = link.__cause__
    return None


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_utc_iso(value: Any) -> Optional[str]:
    """Normalize an ISO-8601 timestamp to aware-UTC isoformat (``+00:00``).

    Due-ness is decided by lexicographic ISO string comparison (tick()'s
    WAIT_UNTIL auto-unblock and every RunStore.list_due_wait_until
    implementation), which is only correct when all timestamps share the UTC
    offset representation. A ``+02:00`` timestamp compared as a string against
    utc_now_iso() mis-orders silently, so all wait deadlines must be
    normalized at the single write boundary that creates them.

    Naive timestamps are assumed UTC. Returns None when the value cannot be
    parsed as ISO-8601.
    """
    raw = str(value).strip() if value is not None else ""
    if not raw:
        return None
    # Python 3.10's fromisoformat does not accept a trailing 'Z'.
    candidate = raw[:-1] + "+00:00" if raw.endswith(("Z", "z")) else raw
    try:
        dt = datetime.fromisoformat(candidate)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat()


def _jsonable(value: Any, *, _path: Optional[set[int]] = None, _depth: int = 0) -> Any:
    """Best-effort conversion to JSON-safe objects.

    The ledger is persisted as JSON. Any value stored in StepRecord.result must be JSON-safe.
    """
    if _path is None:
        _path = set()
    # Avoid pathological recursion and cyclic structures.
    if _depth > 200:
        return "<max_depth>"
    if value is None:
        return None
    if isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        vid = id(value)
        if vid in _path:
            return "<cycle>"
        _path.add(vid)
        try:
            return {str(k): _jsonable(v, _path=_path, _depth=_depth + 1) for k, v in value.items()}
        finally:
            _path.discard(vid)
    if isinstance(value, list):
        vid = id(value)
        if vid in _path:
            return "<cycle>"
        _path.add(vid)
        try:
            return [_jsonable(v, _path=_path, _depth=_depth + 1) for v in value]
        finally:
            _path.discard(vid)
    try:
        if is_dataclass(value):
            vid = id(value)
            if vid in _path:
                return "<cycle>"
            _path.add(vid)
            try:
                return _jsonable(asdict(value), _path=_path, _depth=_depth + 1)
            finally:
                _path.discard(vid)
    except Exception:
        pass
    try:
        md = getattr(value, "model_dump", None)
        if callable(md):
            vid = id(value)
            if vid in _path:
                return "<cycle>"
            _path.add(vid)
            try:
                return _jsonable(md(), _path=_path, _depth=_depth + 1)
            finally:
                _path.discard(vid)
    except Exception:
        pass
    try:
        td = getattr(value, "to_dict", None)
        if callable(td):
            vid = id(value)
            if vid in _path:
                return "<cycle>"
            _path.add(vid)
            try:
                return _jsonable(td(), _path=_path, _depth=_depth + 1)
            finally:
                _path.discard(vid)
    except Exception:
        pass
    try:
        json.dumps(value)
        return value
    except Exception:
        return str(value)


def _resolve_artifact_backed_value(value: Any, *, artifact_store: Any) -> Any:
    """Best-effort materialization for artifact-backed payloads."""

    if artifact_store is None:
        return value

    def _resolve(cur: Any, *, depth: int) -> Any:
        if depth > 12:
            return cur
        if isinstance(cur, dict):
            artifact_id = cur.get("$artifact") or cur.get("artifact_id")
            if isinstance(artifact_id, str) and artifact_id.strip():
                aid = artifact_id.strip()
                try:
                    payload = artifact_store.load_json(aid)
                    if payload is not None:
                        return _resolve(payload, depth=depth + 1)
                except Exception:
                    pass

                try:
                    artifact = artifact_store.load(aid)
                except Exception:
                    artifact = None
                if artifact is None:
                    return cur

                try:
                    text = artifact.as_text()
                except Exception:
                    return cur
                if not isinstance(text, str):
                    return cur

                try:
                    return _resolve(json.loads(text), depth=depth + 1)
                except Exception:
                    return text

            changed = False
            out: Dict[str, Any] = {}
            for key, item in cur.items():
                new_item = _resolve(item, depth=depth + 1)
                out[key] = new_item
                if new_item is not item:
                    changed = True
            return out if changed else cur

        if isinstance(cur, list):
            changed = False
            out_list: List[Any] = []
            for item in cur:
                new_item = _resolve(item, depth=depth + 1)
                out_list.append(new_item)
                if new_item is not item:
                    changed = True
            return out_list if changed else cur

        return cur

    return _resolve(value, depth=0)


def _effect_with_invocation_trace(
    effect: Effect,
    *,
    step_id: str,
    idempotency_key: str,
    attempt: int,
) -> Effect:
    """Attach durable per-attempt identity to effect trace metadata.

    The idempotency key is computed before this metadata is added, so replay
    dedupe still uses the authored effect payload. The extra metadata is only
    for observability and artifact provenance.
    """

    if effect.type != EffectType.LLM_CALL:
        return effect
    if not isinstance(effect.payload, dict):
        return effect
    payload = copy.deepcopy(effect.payload)
    params = payload.get("params")
    if isinstance(params, dict):
        params = dict(params)
    else:
        params = {}
    trace_metadata = params.get("trace_metadata")
    if isinstance(trace_metadata, dict):
        trace_metadata = dict(trace_metadata)
    else:
        trace_metadata = {}
    trace_metadata["step_id"] = str(step_id)
    trace_metadata["effect_idempotency_key"] = str(idempotency_key)
    trace_metadata["attempt"] = int(attempt)
    params["trace_metadata"] = trace_metadata
    payload["params"] = params
    return Effect(type=effect.type, payload=payload, result_key=effect.result_key)


def _progress_event_payload(
    event: Any = None,
    *args: Any,
    run: RunState,
    node_id: str,
    step_id: str,
    idempotency_key: str,
    attempt: int,
    **kwargs: Any,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "run_id": str(run.run_id),
        "workflow_id": str(run.workflow_id),
        "node_id": str(node_id),
        "step_id": str(step_id),
        "idempotency_key": str(idempotency_key),
        "attempt": int(attempt),
    }
    if event is not None:
        if isinstance(event, dict):
            payload.update(_jsonable(event))
        else:
            event_data: Dict[str, Any] = {}
            for name in (
                "phase",
                "stage",
                "status",
                "message",
                "progress_mode",
                "progress_source",
                "reported",
                "terminal",
                "job_state",
                "current",
                "total",
                "step",
                "total_steps",
                "step_progress",
                "frame",
                "total_frames",
                "frame_progress",
                "progress",
                "percent",
                "eta_s",
                "eta_seconds",
                "remaining_s",
                "remaining_seconds",
                "elapsed_s",
                "elapsed_seconds",
                "task",
                "timestep",
                "raw",
            ):
                try:
                    value = getattr(event, name)
                except Exception:
                    continue
                if value is not None:
                    event_data[name] = value
            if event_data:
                payload.update(_jsonable(event_data))
            else:
                payload["event"] = _jsonable(event)
    if args:
        if len(args) == 1:
            payload.setdefault("total", _jsonable(args[0]))
        else:
            payload.setdefault("current", _jsonable(args[0]))
            payload.setdefault("total", _jsonable(args[1]))
            if len(args) > 2:
                payload["args"] = _jsonable(list(args[2:]))
    if kwargs:
        payload.update(_jsonable(kwargs))
    return payload


def _validate_runtime_stream_switch(vars: Dict[str, Any]) -> None:
    """`_runtime.stream` is a boolean or absent; anything else is refused.

    A client that sends `"true"` (a string) or `1` must hear about it instead
    of silently getting a run that does not stream. `None` means unset (the
    usual JSON spelling of "no value", inherited from the parent for a child).
    """

    runtime_ns = vars.get("_runtime")
    if not isinstance(runtime_ns, dict) or "stream" not in runtime_ns:
        return
    value = runtime_ns.get("stream")
    if value is None or isinstance(value, bool):
        return
    raise ValueError(
        f"_runtime.stream must be a boolean (true or false), got {type(value).__name__} {value!r}"
    )


def _effect_accepts_progress_callback(effect: Effect) -> bool:
    """Every LLM_CALL gets the durable progress channel offered to it.

    Generated media was the first caller (a 90 s video is unreadable without
    step/frame progress), but a 6k-token prefill on a local model is the same
    problem in the small: "Thinking…" cannot say whether the prompt is still
    being processed or tokens are already coming out. AbstractCore decides per
    PROVIDER whether it has an honest signal (`supports_text_progress_events`);
    a provider that has none simply never calls back and this run's ledger
    gains no progress records at all.

    The callback itself NEVER enters `effect.payload` (which is JSON to every
    durable consumer): it travels beside the effect through
    `core.progress_channel`, whose module docstring holds the design.
    """

    return effect.type == EffectType.LLM_CALL


def _step_record_effect_payload(effect: Optional[Effect]) -> Optional[Dict[str, Any]]:
    if effect is None:
        return None
    return {
        "type": effect.type.value,
        "payload": effect.payload,
        "result_key": effect.result_key,
    }


def _slim_terminal_record(rec: StepRecord, *, started_digests: Optional[Dict[str, str]] = None) -> None:
    """Drop duplicate bytes from a terminal re-append (backlog 0067-M).

    The STARTED record (same `step_id`, appended before execution) already
    holds the full effect payload; the terminal COMPLETED/WAITING/FAILED
    append used to persist it a second time, and an LLM result carries
    observability copies of the request a third and fourth time — the
    O(turns^2) ledger-growth term. Oversized payload fields and provably
    reconstructable result copies are replaced with verified `$slim`
    markers; `_find_prior_completed_result` rehydrates them on crash-replay
    so a reused result stays byte-identical to the live path.

    `started_digests` (captured immediately before the STARTED append) is
    the verification anchor: a field only slims when its bytes still match
    what STARTED persisted — an in-place mutation during execution keeps
    the mutated bytes verbatim instead of minting an unresolvable marker
    (2026-07-14 adversary P1-1). No digests = no slimming.

    Mutates only the StepRecord's own `effect`/`result` slots with spine
    copies — the live `Effect.payload` and the result object flowing into
    `run.vars[result_key]` are never touched.
    """
    try:
        eff = rec.effect if isinstance(rec.effect, dict) else None
        payload = eff.get("payload") if isinstance(eff, dict) else None
        if (
            rec.status == StepStatus.COMPLETED
            and isinstance(payload, dict)
            and isinstance(rec.result, dict)
        ):
            slimmed_result = slim_result_metadata(
                rec.result,
                effect_payload=payload,
                step_id=rec.step_id,
                started_digests=started_digests,
            )
            if slimmed_result is not rec.result:
                rec.result = slimmed_result
        slimmed_effect = slim_terminal_effect(eff, step_id=rec.step_id, started_digests=started_digests)
        if slimmed_effect is not eff:
            rec.effect = slimmed_effect
    except Exception:  # pragma: no cover - byte optimization must never fail an append
        logger.warning("#FALLBACK: terminal-record slimming failed; appending full record", exc_info=True)


# Bounded run-vars growth (backlog 0053): caps for the unbounded accretion
# surfaces. Drop-oldest with counters — never silent, never unbounded.
INBOX_MAX_MESSAGES = 200
EVIDENCE_WARNINGS_MAX = 50
# Node-trace entries above this compact-JSON size have their large leaves
# offloaded to the artifact store (or labeled-truncated without one):
# measured at 30 entries the traces WERE ~95% of a 2MB RunState.
NODE_TRACE_ENTRY_INLINE_CAP = 32 * 1024
NODE_TRACE_LEAF_CAP = 4 * 1024

_DEFAULT_GLOBAL_MEMORY_RUN_ID = "global_memory"


# Typed reasons a START_SUBWORKFLOW child could not be STARTED, in the failed outcome's
# `error_details` as `{START_FAILURE_KEY: <code>, "workflow_id": ...}`: its workflow is not in the
# registry, the host's policy refuses it (the gateway's catalog guard), its inputs cannot be
# resolved. With `payload._absorb_failure` the details reach the effect's result beside
# `absorbed_failure`, so a caller (the automation controller) decides from the code, never from
# the error text.
START_FAILURE_KEY = "start_failure"
START_FAILURE_WORKFLOW_NOT_FOUND = "workflow_not_found"
START_FAILURE_WORKFLOW_NOT_ALLOWED = "workflow_not_allowed"
START_FAILURE_INPUTS_UNRESOLVABLE = "inputs_unresolvable"


def start_failure_details(code: str, workflow_id: Any) -> Dict[str, Any]:
    return {START_FAILURE_KEY: str(code), "workflow_id": str(workflow_id or "")}


class StaleResumeError(ValueError):
    """A resume refused because its wait is no longer the run's current wait.

    Raised by `Runtime.resume` when the run is not waiting any more ("Run is
    not waiting") or waits on a different key ("wait_key mismatch: ...") —
    typically another caller resumed it first. Hosts that resume the same
    wait from more than one place can treat it as a lost race. A ValueError
    subclass, so existing `except ValueError` handling keeps working.
    """


class _PerRunLocks:
    """Process-wide per-run locks (one RLock per run id, dropped when unused).

    `Runtime.resume` checks "this run is WAITING on this key" and commits the
    resume later (after payload merging, tool execution for approvals, ledger
    appends). Without a lock two callers can both pass the check and both
    resume the same wait. Process-wide rather than per-Runtime because hosts
    build several Runtime objects over one store (the gateway does).
    """

    def __init__(self) -> None:
        self._guard = threading.Lock()
        self._locks: Dict[str, list] = {}

    @contextmanager
    def hold(self, key: str):
        with self._guard:
            entry = self._locks.get(key)
            if entry is None:
                entry = [threading.RLock(), 0]
                self._locks[key] = entry
            entry[1] += 1
        entry[0].acquire()
        try:
            yield
        finally:
            entry[0].release()
            with self._guard:
                entry[1] -= 1
                if entry[1] <= 0:
                    self._locks.pop(key, None)


_RESUME_LOCKS = _PerRunLocks()


class _RunPublicationCancelled(BaseException):
    """Internal control transfer: a detached cancellation won publication."""
    def __init__(self, state: RunState):
        self.state = state


def _detached_run_state(run: RunState) -> RunState:
    # Dynamic _runtime_* attachments contain stores, connections and locks.
    # Only the persisted dataclass fields belong to a cancellation snapshot.
    from dataclasses import fields
    return RunState(**{field.name: copy.deepcopy(getattr(run, field.name)) for field in fields(RunState)})


def _cancelled_publication_as_state(method):
    @functools.wraps(method)
    def wrapped(*args, **kwargs):
        try:
            return method(*args, **kwargs)
        except _RunPublicationCancelled as cancelled:
            return cancelled.state
    return wrapped


def _cancelled_publication_as_none(method):
    @functools.wraps(method)
    def wrapped(*args, **kwargs):
        try:
            return method(*args, **kwargs)
        except _RunPublicationCancelled:
            return None
    return wrapped


def _cancelled_publication_as_effect(method):
    @functools.wraps(method)
    def wrapped(*args, **kwargs):
        try:
            return method(*args, **kwargs)
        except _RunPublicationCancelled as cancelled:
            return EffectOutcome.failed(f"Target run {cancelled.state.run_id} is cancelled; memory-owner update refused")
    return wrapped





@contextmanager
def run_mutation_lock(run_id: str):
    """Hold the per-run mutation lock for `run_id` (re-entrant, per PROCESS).

    One lock serializes every in-process writer of a run: `Runtime.tick`
    holds it for the WHOLE tick (the tick keeps the RunState in memory across
    steps, so a writer that slipped in between two steps would be overwritten
    by the tick's next save), `Runtime.resume` holds it while it validates and
    commits a resume, and hosts/controllers take it around their own
    load-modify-save of the run (automation command application, controller
    boundaries). A resume from another thread therefore waits for a running
    tick to end — that is the intent. Re-entrant: a step that resumes or ticks
    the same run on the same thread does not deadlock.

    Scope: this is a `threading.RLock` pool shared by every Runtime in the
    process. It does NOT serialize separate processes; v1 supports one
    writer process per store (automations contract C16).
    """
    with _RESUME_LOCKS.hold(str(run_id)):
        yield
_DEFAULT_SESSION_MEMORY_RUN_PREFIX = "session_memory_"
_SAFE_RUN_ID_PATTERN = re.compile(r"^[a-zA-Z0-9_-]+$")

_RUNTIME_TOOL_CALL_ID_PREFIX = "rtcall_"


def _ensure_tool_calls_have_runtime_ids(
    *,
    effect: Effect,
    idempotency_key: str,
) -> Effect:
    """Attach stable runtime-owned IDs to tool calls without mutating semantics.

    - Preserves provider/model `call_id` when present (used for OpenAI transcripts).
    - Adds `runtime_call_id` derived from the effect idempotency key + call index.
    - Ensures each tool call has a non-empty `call_id` (falls back to runtime id).
    - Canonicalizes allowlist ordering (`allowed_tools`) for deterministic payloads.
    """

    if effect.type != EffectType.TOOL_CALLS:
        return effect
    if not isinstance(effect.payload, dict):
        return effect

    payload = dict(effect.payload)
    raw_tool_calls = payload.get("tool_calls")
    if not isinstance(raw_tool_calls, list):
        return effect

    tool_calls: list[Any] = []
    for idx, tc in enumerate(raw_tool_calls):
        if not isinstance(tc, dict):
            tool_calls.append(tc)
            continue

        tc2 = dict(tc)
        runtime_call_id = tc2.get("runtime_call_id")
        runtime_call_id_str = str(runtime_call_id).strip() if runtime_call_id is not None else ""
        if not runtime_call_id_str:
            runtime_call_id_str = f"{_RUNTIME_TOOL_CALL_ID_PREFIX}{idempotency_key}_{idx+1}"
            tc2["runtime_call_id"] = runtime_call_id_str

        call_id = tc2.get("call_id")
        if call_id is None:
            call_id = tc2.get("id")
        call_id_str = str(call_id).strip() if call_id is not None else ""
        if call_id_str:
            tc2["call_id"] = call_id_str
        else:
            # When the model/provider didn't emit a call id (or the caller omitted it),
            # fall back to a runtime-owned stable id so result correlation still works.
            tc2["call_id"] = runtime_call_id_str

        name = tc2.get("name")
        if isinstance(name, str):
            tc2["name"] = name.strip()

        tool_calls.append(tc2)

    payload["tool_calls"] = tool_calls

    allowed_tools = payload.get("allowed_tools")
    if isinstance(allowed_tools, list):
        uniq = {
            str(t).strip()
            for t in allowed_tools
            if isinstance(t, str) and t.strip()
        }
        payload["allowed_tools"] = sorted(uniq)

    return Effect(type=effect.type, payload=payload, result_key=effect.result_key)

def _append_flow_warning(run: RunState, message: str) -> bool:
    if not isinstance(message, str) or not message.strip():
        return False
    try:
        warnings = run.vars.get("_flow_warnings")
        if not isinstance(warnings, list):
            warnings = []
            run.vars["_flow_warnings"] = warnings
        if message in warnings:
            return False
        warnings.append(message)
        return True
    except Exception:
        return False


def _warn_if_tool_calls_missing_call_id(*, run: RunState, node_id: str, effect: Effect) -> None:
    if effect.type != EffectType.TOOL_CALLS:
        return
    if not isinstance(effect.payload, dict):
        return
    raw_tool_calls = effect.payload.get("tool_calls")
    if not isinstance(raw_tool_calls, list) or not raw_tool_calls:
        return

    missing: list[int] = []
    call_ids: list[str] = []
    for idx, tc in enumerate(raw_tool_calls):
        if not isinstance(tc, dict):
            continue
        call_id = tc.get("call_id")
        if call_id is None:
            call_id = tc.get("id")
        call_id_str = str(call_id).strip() if call_id is not None else ""
        if not call_id_str:
            missing.append(idx)
            continue
        call_ids.append(call_id_str)

    duplicates: list[str] = []
    if call_ids:
        seen: set[str] = set()
        for cid in call_ids:
            if cid in seen and cid not in duplicates:
                duplicates.append(cid)
            seen.add(cid)

    node = str(node_id or "").strip() or "unknown"

    if missing:
        msg = f"#WARN: TOOL_CALLS missing call_id at node '{node}' (count={len(missing)})"
        if _append_flow_warning(run, msg):
            logger.warning(msg)

    if duplicates:
        preview = ", ".join(duplicates[:5])
        msg = f"#WARN: TOOL_CALLS duplicate call_id at node '{node}' ({preview})"
        if _append_flow_warning(run, msg):
            logger.warning(msg)


def _maybe_inject_llm_call_grounding_for_ledger(*, effect: Effect) -> Effect:
    """Inject per-call time/location grounding into LLM_CALL payloads for auditability.

    Why:
    - The ledger is the replay/source-of-truth for thin clients.
    - Grounding is injected at the integration boundary (AbstractCore LLM client) so the
      model always knows "when/where" it is.
    - But that injection historically happened *after* the runtime recorded the LLM_CALL
      payload, making it appear missing in ledger UIs.

    Contract:
    - Only mutates the effect payload (never the durable run context/messages).
    - Must not influence idempotency keys; callers should compute idempotency before calling this.
    """

    if effect.type != EffectType.LLM_CALL:
        return effect
    if not isinstance(effect.payload, dict):
        return effect

    payload = dict(effect.payload)
    prompt = payload.get("prompt")
    messages = payload.get("messages")
    prompt_str = str(prompt or "")
    messages_list = messages if isinstance(messages, list) else None

    output_request = payload.get("output")
    if output_request is None:
        output_request = payload.get("outputs")

    try:
        from abstractruntime.integrations.abstractcore.llm_client import (
            _mark_grounding_prompt_injected,
            _normalize_turn_grounding,
            _output_request_has_non_text_result,
            _runtime_grounding_metadata,
        )
    except Exception:
        return effect

    skip_turn_grounding = _output_request_has_non_text_result(output_request)
    grounding = None
    if not skip_turn_grounding:
        grounding = _mark_grounding_prompt_injected(_runtime_grounding_metadata(), True)

    updated_prompt, updated_messages = _normalize_turn_grounding(
        prompt=prompt_str,
        messages=messages_list,
        grounding=grounding,
    )

    changed = False
    if updated_prompt != prompt_str:
        payload["prompt"] = updated_prompt
        changed = True

    if messages_list is not None:
        if updated_messages != messages_list:
            payload["messages"] = updated_messages
            changed = True

    return Effect(type=effect.type, payload=payload, result_key=effect.result_key) if changed else effect


def _ensure_runtime_namespace(vars: Dict[str, Any]) -> Dict[str, Any]:
    runtime_ns = vars.get("_runtime")
    if not isinstance(runtime_ns, dict):
        runtime_ns = {}
        vars["_runtime"] = runtime_ns
    return runtime_ns


def _ensure_control_namespace(vars: Dict[str, Any]) -> Dict[str, Any]:
    runtime_ns = _ensure_runtime_namespace(vars)
    control = runtime_ns.get("control")
    if not isinstance(control, dict):
        control = {}
        runtime_ns["control"] = control
    return control


def _is_paused_run_vars(vars: Any) -> bool:
    from .vars import is_paused_vars  # one source (0068): the SQLite paused column reads the same helper

    return is_paused_vars(vars)


def _is_pause_wait(waiting: Any, *, run_id: str) -> bool:
    if waiting is None:
        return False
    try:
        reason = getattr(waiting, "reason", None)
        reason_value = reason.value if hasattr(reason, "value") else str(reason) if reason else None
    except Exception:
        reason_value = None
    if reason_value != WaitReason.USER.value:
        return False
    try:
        wait_key = getattr(waiting, "wait_key", None)
        if isinstance(wait_key, str) and wait_key == f"pause:{run_id}":
            return True
    except Exception:
        pass
    try:
        details = getattr(waiting, "details", None)
        if isinstance(details, dict) and details.get("kind") == "pause":
            return True
    except Exception:
        pass
    return False


def _record_transition_predecessor(run: RunState, *, node_id: str, next_node: Optional[str]) -> None:
    """Persist the last transition boundary for VisualFlow fan-in nodes."""

    try:
        temp = run.vars.get("_temp")
        if not isinstance(temp, dict):
            temp = {}
            run.vars["_temp"] = temp
        temp["prev_node_id"] = node_id
        temp["prev_next_node"] = next_node
    except Exception:
        pass


def _truncate_large_strings(value: Any, *, cap: int, _depth: int = 0) -> Any:
    """Labeled truncation for oversized trace strings (no artifact store)."""
    if _depth > 8:
        return value
    if isinstance(value, str) and len(value) > cap:
        return value[:cap] + f" #TRUNCATION: trace string exceeded {cap} chars"
    if isinstance(value, dict):
        return {k: _truncate_large_strings(v, cap=cap, _depth=_depth + 1) for k, v in value.items()}
    if isinstance(value, list):
        return [_truncate_large_strings(v, cap=cap, _depth=_depth + 1) for v in value]
    return value


def _bound_trace_entry(entry: Dict[str, Any], *, run: RunState, artifact_store: Any) -> Dict[str, Any]:
    """Shrink an oversized node-trace entry (backlog 0053).

    With an artifact store: large leaves become `$artifact` refs via
    `offload_large_values` (payload/result subtrees preserved as refs, the
    documented durable currency). Without one: strings are truncated WITH
    the #TRUNCATION label. Never raises — an unboundable entry is kept as
    built rather than lost.
    """
    try:
        if artifact_store is not None:
            from ..storage.offloading import offload_large_values

            out = dict(entry)
            for key in ("effect", "result", "wait"):
                if key not in out or out[key] is None:
                    continue
                out[key] = offload_large_values(
                    out[key],
                    artifact_store=artifact_store,
                    run_id=str(run.run_id),
                    max_inline_bytes=NODE_TRACE_LEAF_CAP,
                    base_tags={"source": "node_trace_offload"},
                    root_path=f"node_trace.{key}",
                    allow_root_replace=False,
                )
            # Top-level `error` is a STRING, not a subtree — without
            # root-replace it escaped the cap entirely (adversary P1-2: a
            # 100KB provider error stamped "offloaded" at 102KB; failed
            # steps are exactly the entries that LOOP, so a failure loop
            # accreted ~10MB/node while claiming to be bounded).
            if isinstance(out.get("error"), str):
                out["error"] = offload_large_values(
                    out["error"],
                    artifact_store=artifact_store,
                    run_id=str(run.run_id),
                    max_inline_bytes=NODE_TRACE_LEAF_CAP,
                    base_tags={"source": "node_trace_offload"},
                    root_path="node_trace.error",
                    allow_root_replace=True,
                )
            out["trace_bounded"] = "offloaded"
            return out
        bounded = _truncate_large_strings(entry, cap=NODE_TRACE_LEAF_CAP)
        if isinstance(bounded, dict):
            bounded["trace_bounded"] = "truncated"
            return bounded
        return entry
    except Exception:  # pragma: no cover - bounding must never lose the trace
        return entry


def _record_node_trace(
    *,
    run: RunState,
    node_id: str,
    effect: Effect,
    outcome: "EffectOutcome",
    idempotency_key: Optional[str],
    reused_prior_result: bool,
    duration_ms: Optional[float] = None,
    max_entries_per_node: int = 100,
    artifact_store: Any = None,
) -> None:
    """Record a JSON-safe per-node execution trace in run.vars["_runtime"].

    This trace is runtime-owned and durable (stored in RunStore checkpoints).
    It exists to support higher-level hosts (AbstractFlow, AbstractCode, etc.)
    that need structured "scratchpad"/debug information without inventing
    host-specific persistence formats.
    """

    runtime_ns = _ensure_runtime_namespace(run.vars)
    traces = runtime_ns.get("node_traces")
    if not isinstance(traces, dict):
        traces = {}
        runtime_ns["node_traces"] = traces

    node_trace = traces.get(node_id)
    if not isinstance(node_trace, dict):
        node_trace = {"node_id": node_id, "steps": []}
        traces[node_id] = node_trace

    steps = node_trace.get("steps")
    if not isinstance(steps, list):
        steps = []
        node_trace["steps"] = steps

    wait_dict: Optional[Dict[str, Any]] = None
    if outcome.status == "waiting" and outcome.wait is not None:
        w = outcome.wait
        wait_dict = {
            "reason": w.reason.value if hasattr(w.reason, "value") else str(w.reason),
            "wait_key": w.wait_key,
            "until": w.until,
            "resume_to_node": w.resume_to_node,
            "result_key": w.result_key,
            "prompt": w.prompt,
            "choices": w.choices,
            "allow_free_text": w.allow_free_text,
            "details": w.details,
        }

    # An effect cancelled BEFORE it ran (a cancelled outcome whose result says `ran: False`, e.g. the operator's Stop
    # refusing it at dispatch) is traced without its payload: nothing of it happened, and its prompt must not be
    # offloaded into artifacts after the cancellation (live E2E 2026-11-10). The ledger keeps its own rows.
    never_ran = (
        outcome.status == "cancelled" and isinstance(outcome.result, dict) and outcome.result.get("ran") is False
    )
    entry: Dict[str, Any] = {
        "ts": utc_now_iso(),
        "node_id": node_id,
        "status": outcome.status,
        "idempotency_key": idempotency_key,
        "reused_prior_result": reused_prior_result,
        "effect": {
            "type": effect.type.value,
            "payload": {"not_traced": "the effect never ran"} if never_ran else effect.payload,
            "result_key": effect.result_key,
        },
    }
    if never_ran:
        entry["cancelled"] = {k: outcome.result.get(k) for k in ("reason", "cancelled_by", "where")}
    if isinstance(duration_ms, (int, float)) and duration_ms >= 0:
        # UI/UX consumers use this for per-step timing badges (kept JSON-safe).
        entry["duration_ms"] = float(duration_ms)
    if outcome.status == "completed":
        entry["result"] = outcome.result
    elif outcome.status == "failed":
        entry["error"] = outcome.error
    elif wait_dict is not None:
        entry["wait"] = wait_dict

    # Ensure the trace remains JSON-safe even if a handler violates the contract.
    try:
        entry_json = json.dumps(entry)
    except TypeError:
        entry = {
            "ts": entry.get("ts"),
            "node_id": node_id,
            "status": outcome.status,
            "idempotency_key": idempotency_key,
            "reused_prior_result": reused_prior_result,
            "effect": {"type": effect.type.value, "result_key": effect.result_key},
            "error": "non_json_safe_trace_entry",
        }
    else:
        # Bounded trace bytes (backlog 0053, THE dominant state-growth
        # lever: at 30 entries the traces measured ~95% of a 2MB RunState,
        # serialized on EVERY save). Oversized entries have their large
        # leaves offloaded to the artifact store (refs inline — the same
        # currency the ledger offloader uses); without a store, long
        # strings are labeled-truncated. The entry's shape and small fields
        # survive either way. Reuses the JSON-safety dumps above: the size
        # check costs zero extra serialization.
        if len(entry_json) > NODE_TRACE_ENTRY_INLINE_CAP:
            entry = _bound_trace_entry(entry, run=run, artifact_store=artifact_store)

    steps.append(entry)
    if max_entries_per_node > 0 and len(steps) > max_entries_per_node:
        del steps[: max(0, len(steps) - max_entries_per_node)]
    node_trace["updated_at"] = utc_now_iso()


@dataclass
class DefaultRunContext:
    def now_iso(self) -> str:
        return utc_now_iso()


# NOTE:
# Effect handlers are given the node's `next_node` as `default_next_node` so that
# waiting effects (ask_user / wait_until / tool passthrough) can safely resume
# into the next node without forcing every node to duplicate `resume_to_node`
# into the effect payload.
EffectHandler = Callable[[RunState, Effect, Optional[str]], "EffectOutcome"]


@dataclass(frozen=True)
class EffectOutcome:
    """Result of executing an effect."""

    status: str  # "completed" | "waiting" | "failed" | "cancelled"
    result: Optional[Dict[str, Any]] = None
    wait: Optional[WaitState] = None
    error: Optional[str] = None
    # Whether a FAILED outcome may be retried by the effect policy. Handlers set False for
    # deterministic client errors (invalid request/auth/model-not-found): retrying a permanent
    # 4xx burns attempts and user-facing latency for an identical failure.
    retryable: bool = True
    # Structured fields of a FAILED outcome the ledger keeps beside the error sentence
    # (e.g. core ADR 0010 `model_does_not_fit`: needed/free bytes, suggestions).
    error_details: Optional[Dict[str, Any]] = None

    @classmethod
    def completed(cls, result: Optional[Dict[str, Any]] = None) -> "EffectOutcome":
        return cls(status="completed", result=result)

    @classmethod
    def waiting(cls, wait: WaitState) -> "EffectOutcome":
        return cls(status="waiting", wait=wait)

    @classmethod
    def failed(cls, error: str, *, retryable: bool = True,
               error_details: Optional[Dict[str, Any]] = None) -> "EffectOutcome":
        return cls(status="failed", error=error, retryable=retryable, error_details=error_details)

    @classmethod
    def cancelled(cls, details: Optional[Dict[str, Any]] = None) -> "EffectOutcome":
        """The effect was stopped mid-execution by a cancel (core.effect_cancellation).

        Status "cancelled": never retried, never a failure; `result` holds the
        JSON attribution (cancelled_by, reason, timings) the ledger records.
        """
        return cls(status="cancelled", result={"cancelled": True, **dict(details or {})}, retryable=False)


class Runtime:
    """Durable graph runner."""

    def __init__(
        self,
        *,
        run_store: RunStore,
        ledger_store: LedgerStore,
        effect_handlers: Optional[Dict[EffectType, EffectHandler]] = None,
        context: Optional[Any] = None,
        workflow_registry: Optional[Any] = None,
        artifact_store: Optional[Any] = None,
        effect_policy: Optional[EffectPolicy] = None,
        config: Optional[RuntimeConfig] = None,
        chat_summarizer: Optional[Any] = None,
        steer_store: Optional[Any] = None,
        session_tool_policy_store: Optional[Any] = None,
    ):
        self._run_store = run_store
        self._ledger_store = ledger_store
        self._ctx = context or DefaultRunContext()
        self._workflow_registry = workflow_registry
        # Live token deltas (core.live_deltas): None = no host is listening,
        # and no LLM call streams deltas whatever the run asked for.
        self._live_delta_sink: Optional[LiveDeltaSink] = None
        self._artifact_store = artifact_store
        self._tool_executor_for_resume: Any = None
        # Email (framework backlog 0992 WP2): the host's per-runtime account
        # resolver (memory only, never persisted), the account this runtime's
        # automations are bound to, and the durable event inbox.
        self._email_context_resolver: Optional[Callable[[Any], Any]] = None
        self._email_binding: Optional[Any] = None
        self._occurrence_input_resolver: Optional[Callable[[Dict[str, Any], Dict[str, Any]], Dict[str, Any]]] = None
        self._event_inbox: Optional[Any] = None
        self._trigger_connection_store: Optional[Any] = None
        self._schedule_run_handler: Optional[Callable[[RunState, Dict[str, Any]], Any]] = None
        self._publish_event_handler: Optional[Callable[..., Any]] = None
        self._effect_policy: EffectPolicy = effect_policy or DefaultEffectPolicy()
        self._config: RuntimeConfig = config or RuntimeConfig()
        self._chat_summarizer = chat_summarizer
        # Steer sidecar (hooks plan H4): host threads APPEND steer messages here;
        # only the tick loop DRAINS them into `_runtime.inbox` (single-writer),
        # acking each delivery with a `steer_seen` ledger record.
        self._steer_store = steer_store
        # Session tool policy (contract v1, `storage/session_tool_policy.py`): a person's standing
        # "approve / deny without asking" for one conversation. Hosts write it; the TOOL_CALLS
        # handler reads the run's session row before deciding whether a batch must wait.
        self._session_tool_policy_store = session_tool_policy_store
        # Best-effort callbacks invoked once per run when it reaches a terminal status
        # (COMPLETED/FAILED/CANCELLED). Used by integrations to release run-scoped,
        # process-local resources (e.g. persistent shell sessions). Never affects
        # durability/execution: hook failures are swallowed.
        self._terminal_hooks: list[Callable[[RunState], None]] = []

        # RuntimeHealth (backlog 0054): always-on counters at the existing
        # warning/decision sites — "is the runtime healthy" as data instead
        # of log folklore. Read via `health()`; hosts serve the snapshot.
        self._health = RuntimeHealth()
        # 0053 vars-size watch: run_ids already warned this process (the
        # warning is once-per-run, the counter keeps counting crossings).
        self._vars_warned_runs: set[str] = set()

        self._handlers: Dict[EffectType, EffectHandler] = {}
        self._register_builtin_handlers()
        if effect_handlers:
            self._handlers.update(effect_handlers)

    def health(self) -> Dict[str, Any]:
        """JSON-safe RuntimeHealth snapshot (backlog 0054): monotonic
        counters, coarse tick-duration buckets, vars-size gauges, and a
        last-errors ring. Process-lifetime, thread-safe, cheap."""
        return self._health.snapshot()

    @staticmethod
    def _wait_age_s(updated_raw: str, *, now: datetime) -> float:
        try:
            updated = datetime.fromisoformat(str(updated_raw or "").replace("Z", "+00:00"))
            if updated.tzinfo is None:
                updated = updated.replace(tzinfo=timezone.utc)
            return max(0.0, (now - updated).total_seconds())
        except Exception:
            return -1.0  # unknown age: surfaced first, never hidden

    def list_stalled_waits(self, *, older_than_s: float = 300.0, limit: int = 100) -> list[Dict[str, Any]]:
        """Pure read: WAITING runs whose wait has aged past the threshold
        (backlog 0054, the stalled-waits index). The runtime's #1 silent-
        stall class is a run parked on WAIT_EVENT / tool approval /
        subworkflow that nobody resumes — this is the query an operator
        board renders. Age measures from the run's last transition
        (`updated_at`); rows sort oldest-first, with UNKNOWN-age rows
        (unparseable timestamps, age_s=-1) FIRST — suspicious rows deserve
        eyes, and sorting them last truncated them exactly when the board
        was full.

        Adversary-hardened (2026-07-14 P1-1/P2-4): candidates come from
        `list_run_index(oldest_first=True)` — a NEWEST-first window
        silently hid the OLDEST waits (the definition of stalled) once
        waiting runs exceeded the window, returning [] on the exact fleet
        board this exists for; and the index path reads columns instead of
        full-parsing every waiting document (the 0068 waste class). Only
        the ≤limit aged winners load their full state (wait_key/paused live
        in the document). Stores without the ordered index keep the
        full-scan fallback, documented best-effort. Requires a queryable
        run store; others return [] (an observability convenience, never a
        dependency)."""
        now = datetime.now(timezone.utc)
        lim = max(1, int(limit))
        out: list[Dict[str, Any]] = []

        index_fn = getattr(self._run_store, "list_run_index", None)
        rows: Optional[list] = None
        if callable(index_fn):
            try:
                rows = index_fn(status=RunStatus.WAITING, limit=max(lim * 5, 500), oldest_first=True)
            except TypeError:
                rows = None  # store predates oldest_first: ordered window unavailable
            except Exception:
                rows = None

        if rows is not None:
            for row in rows:
                if len(out) >= lim:
                    break
                if not isinstance(row, dict):
                    continue
                age_s = self._wait_age_s(str(row.get("updated_at") or ""), now=now)
                if 0.0 <= age_s < float(older_than_s):
                    # Ordered oldest-first: the first fresh row ends the walk.
                    break
                run_id = str(row.get("run_id") or "")
                if not run_id:
                    continue
                # Only the aged winners pay a document load (wait_key/paused).
                try:
                    run = self._run_store.load(run_id)
                except Exception:
                    run = None
                waiting = getattr(run, "waiting", None) if run is not None else None
                out.append(
                    {
                        "run_id": run_id,
                        "workflow_id": str(row.get("workflow_id") or ""),
                        "session_id": row.get("session_id"),
                        "wait_reason": row.get("wait_reason"),
                        "wait_key": getattr(waiting, "wait_key", None),
                        "until": row.get("wait_until"),
                        "age_s": round(age_s, 1),
                        "paused": _is_paused_run_vars(getattr(run, "vars", None)) if run is not None else False,
                    }
                )
        else:
            list_runs = getattr(self._run_store, "list_runs", None)
            if not callable(list_runs):
                return []
            try:
                candidates = list_runs(status=RunStatus.WAITING, limit=lim * 5)
            except Exception:
                return []
            for run in candidates or []:
                try:
                    waiting = getattr(run, "waiting", None)
                    if waiting is None:
                        continue
                    age_s = self._wait_age_s(str(getattr(run, "updated_at", "") or ""), now=now)
                    if 0.0 <= age_s < float(older_than_s):
                        continue
                    reason = getattr(waiting, "reason", None)
                    out.append(
                        {
                            "run_id": str(getattr(run, "run_id", "") or ""),
                            "workflow_id": str(getattr(run, "workflow_id", "") or ""),
                            "session_id": getattr(run, "session_id", None),
                            "wait_reason": getattr(reason, "value", str(reason) if reason else None),
                            "wait_key": getattr(waiting, "wait_key", None),
                            "until": getattr(waiting, "until", None),
                            "age_s": round(age_s, 1),
                            "paused": _is_paused_run_vars(getattr(run, "vars", None)),
                        }
                    )
                except Exception:
                    continue

        # Unknown age (-1) sorts FIRST (treated as infinitely old), then oldest.
        out.sort(key=lambda r: (float("inf") if float(r.get("age_s") or 0.0) < 0 else float(r.get("age_s") or 0.0)), reverse=True)
        return out[:lim]

    # ---------------------------------------------------------------------
    # Public API
    # ---------------------------------------------------------------------

    @property
    def run_store(self) -> RunStore:
        """Access the run store."""
        return self._run_store

    @property
    def ledger_store(self) -> LedgerStore:
        """Access the ledger store."""
        return self._ledger_store

    @property
    def workflow_registry(self) -> Optional[Any]:
        """Access the workflow registry (if set)."""
        return self._workflow_registry

    def set_workflow_registry(self, registry: Any) -> None:
        """Set the workflow registry for subworkflow support."""
        self._workflow_registry = registry

    @property
    def artifact_store(self) -> Optional[Any]:
        """Access the artifact store (if set)."""
        return self._artifact_store

    def set_artifact_store(self, store: Any) -> None:
        """Set the artifact store for large payload support."""
        self._artifact_store = store

    def set_live_delta_sink(self, sink: Optional[Callable[[Dict[str, Any]], None]]) -> None:
        """Register (or with None, remove) the host's live token-delta sink.

        When a run's input sets ``_runtime.stream`` to ``True`` (strictly the
        boolean), each of its LLM calls streams and the runtime hands `sink` one
        dict per coalesced fragment and one at the end of the call:

        ``{"kind": "llm.delta", "run_id", "node_id", "call_id", "seq", "text", "channel"}``
        ``{"kind": "llm.delta_end", "run_id", "node_id", "call_id", "seq", "reason"}``

        `call_id` is the LLM_CALL step id, `channel` is "content" or
        "reasoning", `reason` is "completed", "failed" or "cancelled". Nothing
        of this reaches the ledger; the runtime never knows the transport. The
        sink is called from provider threads and must return quickly. See
        `core.live_deltas` for batching and the failure contract.
        """

        if sink is not None and not callable(sink):
            raise TypeError("set_live_delta_sink expects a callable taking one dict, or None")
        self._live_delta_sink = sink

    def set_tool_executor_for_resume(self, tool_executor: Any) -> None:
        """Set a ToolExecutor used for host-owned TOOL_CALLS approvals on resume.

        When TOOL_CALLS enter a durable approval wait (e.g. ApprovalToolExecutor returns
        mode=approval_required), thin clients resume with {"approved": true|false}.
        The runtime uses this executor to execute the pending tool calls after approval.
        """
        self._tool_executor_for_resume = tool_executor

    # --- email (framework backlog 0992 WP2) -------------------------------------------

    def _session_denied_for_resume(self, run: RunState, calls: List[Dict[str, Any]]) -> set:
        """Names of `calls` the run's session policy denies now (an approved wait is re-checked:
        a deny set after the wait was shown wins). Writes the `denied` record; a store failure
        denies nothing (the person's explicit approval of this batch stands)."""
        store = self._session_tool_policy_store
        if store is None:
            return set()
        try:
            from ..storage.session_tool_policy import (
                append_tool_policy_record,
                resolve_session_tool_policy,
                session_policy_names,
            )

            policy, _approve_applies = resolve_session_tool_policy(run, store=store, run_store=self._run_store)
            _approved, deny_map = session_policy_names(policy)
            hit = [tc for tc in calls if str(tc.get("name") or "").strip() in deny_map]
            if not hit or policy is None:
                return set()
            try:
                append_tool_policy_record(
                    self._ledger_store, run, decision="denied", calls=hit, matched=deny_map, policy=policy,
                    idempotency_suffix=f"resume:{run.waiting.wait_key if run.waiting else ''}",
                )
            except Exception as e:  # noqa: BLE001 - the deny stands without its record
                logger.warning("session tool policy denied record failed for run %s: %s", run.run_id, e)
            return {str(tc.get("name") or "").strip() for tc in hit}
        except Exception as e:  # noqa: BLE001
            logger.warning("session tool policy read failed on resume for run %s: %s", run.run_id, e)
            return set()

    def set_session_tool_policy_store(self, store: Optional[Any]) -> None:
        """Install the host's session tool policy store for THIS runtime (None removes it).

        The TOOL_CALLS handler consults `store.get(run.session_id)` BEFORE it decides whether a
        tool batch must wait for approval (`storage/session_tool_policy.py`): a covered call runs
        with no wait, a denied call is refused with no wait, and each such decision is recorded
        in the run's ledger (`abstract.tool_policy_decision`). Runs without a session id,
        automation occurrences and untrusted-input runs never consult it.
        """
        if store is not None and not callable(getattr(store, "get", None)):
            raise TypeError("set_session_tool_policy_store expects a store with get(session_id)")
        self._session_tool_policy_store = store

    @property
    def session_tool_policy_store(self) -> Optional[Any]:
        return self._session_tool_policy_store

    def set_email_context_resolver(self, resolver: Optional[Callable[[Any], Any]]) -> None:
        """Install the host's account resolver for THIS runtime (None removes it).

        `resolver(binding: EmailBinding, *, use: str) -> EmailContext | None` is called when a
        tool (or the runtime's send-email action) of a run bound to an account needs it.
        `use` is "agent_tool" (apply the user's "Agent email tools" choice) or "action" (the
        runtime's own send-email action: the account being connected and enabled is enough);
        a resolver without a `use` parameter is called as `resolver(binding)`. It lives in
        memory only. Installing one also points AbstractCore's email tools at the executing
        run process-wide (`abstractruntime.email.install_core_resolver`).
        """
        if resolver is not None and not callable(resolver):
            raise TypeError("set_email_context_resolver expects a callable or None")
        self._email_context_resolver = resolver
        if resolver is not None:
            from ..email.binding import install_core_resolver

            install_core_resolver()

    @property
    def email_context_resolver(self) -> Optional[Callable[[Any], Any]]:
        return self._email_context_resolver

    def set_email_binding(self, binding: Optional[Any]) -> None:
        """The account this runtime's automation occurrences are bound to (None: no account)."""
        from ..email.binding import EmailBinding

        if binding is not None:
            parsed = EmailBinding.from_value(binding)
            if parsed is None:
                raise TypeError("set_email_binding expects an EmailBinding, a {account_ref, address} dict, or None")
            binding = parsed
        self._email_binding = binding

    @property
    def email_binding(self) -> Optional[Any]:
        return self._email_binding

    def set_occurrence_input_resolver(self, resolver: Optional[Callable[[Dict[str, Any], Dict[str, Any]], Dict[str, Any]]]) -> None:
        """Host hook for automation occurrences: `resolver(definition, input_data) -> input_data`,
        called at each admission (the occurrence's run start) and frozen with its inputs, so a
        replayed dispatch stays byte-identical. The gateway re-resolves a definition that follows
        its owner's default workspaces here. None (default): the definition's inputs as stored."""
        if resolver is not None and not callable(resolver):
            raise TypeError("set_occurrence_input_resolver expects a callable or None")
        self._occurrence_input_resolver = resolver

    @property
    def occurrence_input_resolver(self) -> Optional[Callable[[Dict[str, Any], Dict[str, Any]], Dict[str, Any]]]:
        return self._occurrence_input_resolver

    def set_event_inbox(self, inbox: Optional[Any]) -> None:
        """The runtime's durable external-event inbox (`abstractruntime.email.inbox`)."""
        self._event_inbox = inbox

    @property
    def event_inbox(self) -> Optional[Any]:
        return self._event_inbox

    def set_trigger_connection_store(self, store: Optional[Any]) -> None:
        """The plane's trigger connections (`abstractruntime.triggers.connections.TriggerConnectionStore`).

        Automation creation and revision check a binding's `config.connection_id` against it
        (framework backlog 1040); a source that needs a trigger connection is refused on a
        runtime without one."""
        self._trigger_connection_store = store

    @property
    def trigger_connection_store(self) -> Optional[Any]:
        return self._trigger_connection_store

    def set_schedule_run_handler(self, handler: Optional[Callable[[RunState, Dict[str, Any]], Any]]) -> None:
        """Host hook for `EffectType.SCHEDULE_RUN` (framework backlog 1045, `automations.wakes`):
        `handler(run, plan) -> {"automation_id": ...}` creates the one-shot automation the runtime
        planned (the host knows the target workflow, the owner and the workspace; most hosts call
        `automations.wakes.create_scheduled_run`) and appends `wake.scheduled` to the user's
        stream. Without a handler the effect fails loudly."""
        if handler is not None and not callable(handler):
            raise TypeError("set_schedule_run_handler expects a callable or None")
        self._schedule_run_handler = handler

    @property
    def schedule_run_handler(self) -> Optional[Callable[[RunState, Dict[str, Any]], Any]]:
        return self._schedule_run_handler

    def set_publish_event_handler(self, handler: Optional[Callable[..., Any]]) -> None:
        """Host hook for `EffectType.PUBLISH_EVENT` ("Publish to channel", `core/publish.py`):
        `handler(run, payload, step_id) -> {"event_id", "sequence", "alerted"}` appends the event to the
        user's stream (and the attention item when `payload["alert"]`, for `payload["recipient"]`
        (absent = "me") on `payload["channels"]` (absent = every channel)). `step_id` is the effect's
        idempotency key: the same on a replayed step. A refused payload raises ValueError. Without a
        handler the effect fails loudly."""
        if handler is not None and not callable(handler):
            raise TypeError("set_publish_event_handler expects a callable or None")
        self._publish_event_handler = handler

    @property
    def publish_event_handler(self) -> Optional[Callable[..., Any]]:
        return self._publish_event_handler

    @property
    def effect_policy(self) -> EffectPolicy:
        """Access the effect policy."""
        return self._effect_policy

    def set_effect_policy(self, policy: EffectPolicy) -> None:
        """Set the effect policy for retry and idempotency."""
        self._effect_policy = policy

    @property
    def config(self) -> RuntimeConfig:
        """Access the runtime configuration."""
        return self._config

    def set_default_provider_model(
        self,
        *,
        provider: Optional[str],
        model: Optional[str],
        model_capabilities: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """Re-point the Runtime's DEFAULT provider/model metadata. True if changed.

        `start()` seeds `_runtime.provider|model` (and the tool-support bits)
        from this config, and every VisualFlow Agent node reads that namespace
        when its own provider/model is Auto. A host whose operator changed the
        execution-host default must therefore update BOTH its LLM client and
        this config -- updating only the client left Agent nodes routing to the
        previous model while plain llm_call nodes followed the new one, i.e. two
        different truths inside one host.

        `model_capabilities` travels with the pair on purpose: the tool_support
        bits are DERIVED from the default model, and carrying stale bits across
        a model change is the native-vs-prompted-tools misroute that
        `tool_support_model` exists to make detectable.

        Only the DEFAULT is touched. Runs already started keep the values
        stamped into their own durable vars, and per-call pins are unaffected.
        """
        provider_s = str(provider or "").strip().lower() or None
        model_s = str(model or "").strip() or None
        caps = dict(model_capabilities) if isinstance(model_capabilities, dict) else None

        current = self._config
        if (
            provider_s == getattr(current, "provider", None)
            and model_s == getattr(current, "model", None)
            and (caps is None or caps == (getattr(current, "model_capabilities", None) or {}))
        ):
            return False
        replacements: Dict[str, Any] = {"provider": provider_s, "model": model_s}
        if caps is not None:
            replacements["model_capabilities"] = caps
        self._config = dataclasses_replace(current, **replacements)
        return True

    def start(
        self,
        *,
        workflow: WorkflowSpec,
        vars: Optional[Dict[str, Any]] = None,
        actor_id: Optional[str] = None,
        session_id: Optional[str] = None,
        parent_run_id: Optional[str] = None,
        run_id: Optional[str] = None,
    ) -> str:
        """Create a run and return its id.

        `run_id` (automations contract C1): an explicit, caller-chosen id. The
        run is then created through the store's atomic `create_if_absent`: if
        a run with that id already exists with the same creation identity
        (workflow, session, parent, `vars._meta.occurrence`,
        `vars._meta.creation_digest`) it is returned UNCHANGED — not reseeded,
        not reset — and a different identity raises `RunIdentityConflict`.
        The store must support the primitive (preflight raises
        NotImplementedError otherwise). The creation digest is the caller's
        own `vars._meta.creation_digest` when given (hosts that digest their
        request, excluding generated values), else the sha256 of this call's
        arguments before runtime defaults are seeded.
        """
        run, _created = self._start_run(
            workflow=workflow,
            vars=vars,
            actor_id=actor_id,
            session_id=session_id,
            parent_run_id=parent_run_id,
            run_id=run_id,
        )
        return run.run_id

    def _start_run(
        self,
        *,
        workflow: WorkflowSpec,
        vars: Optional[Dict[str, Any]],
        actor_id: Optional[str],
        session_id: Optional[str],
        parent_run_id: Optional[str],
        run_id: Optional[str],
    ) -> tuple[RunState, bool]:
        """`start` returning `(run, created)`; `created` is False only when an
        explicit `run_id` already existed with the same identity."""
        explicit_id: Optional[str] = None
        if run_id is not None:
            explicit_id = str(run_id).strip()
            if not explicit_id or not _SAFE_RUN_ID_PATTERN.match(explicit_id):
                raise ValueError(f"invalid run_id {run_id!r}: expected [A-Za-z0-9_-]+")
            require_create_if_absent(self._run_store)
            caller_vars = dict(vars or {})
            caller_meta = caller_vars.get("_meta")
            meta = dict(caller_meta) if isinstance(caller_meta, dict) else {}
            if not meta.get("creation_digest"):
                meta["creation_digest"] = creation_digest(
                    workflow_id=workflow.workflow_id,
                    session_id=session_id,
                    parent_run_id=parent_run_id,
                    vars=caller_vars,
                )
            caller_vars["_meta"] = meta
            vars = caller_vars

        if session_id and not parent_run_id:
            vars = self._anchor_discussion_session(vars, session_id=str(session_id), run_id=explicit_id)

        # Seed `_limits` PER KEY, never all-or-nothing (adversarial budget
        # audit 2026-08-02, CONFIRMED defect).
        #
        # This used to read `if "_limits" not in vars: vars["_limits"] =
        # config.to_limits_dict()`. A caller that named ONE budget therefore
        # suppressed the seeding of EVERY other one: `start(vars={"_limits":
        # {"max_iterations": 200}})` produced a run whose `_limits` held that
        # single key, and each reader then fell through to its own inline
        # constant — `limits.get("max_tokens", DEFAULT_MAX_TOKENS)` reported a
        # 32,768-token window for a model the config had already resolved at
        # 262,144. The caller asked for MORE iterations and silently received a
        # SMALLER token budget than the runtime itself had derived: a default
        # nobody requested, quietly shrinking a budget (the exact shape the
        # framework budget law forbids).
        #
        # `setdefault` is the whole discipline: what the caller NAMED is never
        # touched (their word wins, high or low), what they left out comes from
        # the config the runtime already resolved from model capabilities —
        # never from a downstream reader's fallback literal. Seeding can only
        # ADD keys, so it can never reduce a caller's declared budget.
        vars = dict(vars or {})
        _validate_runtime_stream_switch(vars)
        declared_limits = vars.get("_limits")
        # Captured BEFORE the merge: the operator ceiling below distinguishes a
        # workflow that DECLARED an iteration budget from one that stayed
        # silent, and after seeding the key is always present.
        caller_declared_max_iterations = (
            isinstance(declared_limits, dict) and declared_limits.get("max_iterations") is not None
        )
        if isinstance(declared_limits, dict):
            merged_limits = dict(declared_limits)
            for _key, _value in self._config.to_limits_dict().items():
                merged_limits.setdefault(_key, _value)
            vars["_limits"] = merged_limits
        else:
            vars["_limits"] = self._config.to_limits_dict()
        # Who set the budget (review 2026-11-09 finding 2): a caller's value (the person's
        # request, the host's stored default) beats a workflow's own value; the seeded default
        # does not. A carrier (an Agent-node child, a child flow) passes the parent's verdict
        # explicitly; otherwise it is whether the caller named `_limits.max_iterations`.
        from .vars import MAX_ITERATIONS_DECLARED_KEY

        if not isinstance(vars["_limits"].get(MAX_ITERATIONS_DECLARED_KEY), bool):
            vars["_limits"][MAX_ITERATIONS_DECLARED_KEY] = bool(caller_declared_max_iterations)

        # OPERATOR CEILING, refuse-at-start (laurent c786: hard ceiling on
        # agent iterations, default 100, operator-customizable; seam (b)
        # ruled c792/c805 — the HOST serves `_limits.max_iterations_ceiling`
        # into run vars, the runtime is the ONE enforcement site for every
        # lane). Composition: a workflow-declared max_iterations is
        # authoritative UP TO the ceiling; declaring above it refuses LOUD
        # before the run exists — never mid-run truncation. Absent ceiling
        # = no enforcement (server-declared: the runtime never invents
        # 100). A SILENT workflow under a ceiling below the default gets
        # the default clamped down (a default is nobody's word; clamping
        # it is not an override).
        limits = vars.get("_limits")
        if isinstance(limits, dict) and limits.get("max_iterations_ceiling") is not None:
            try:
                ceiling = int(limits["max_iterations_ceiling"])
            except (TypeError, ValueError):
                ceiling = None
            if ceiling is not None and ceiling > 0:
                # Only the CALLER's own value counts as a declaration; the
                # per-key seeding above always leaves `max_iterations` present.
                declared = limits.get("max_iterations") if caller_declared_max_iterations else None
                if declared is None:
                    limits["max_iterations"] = min(
                        int(self._config.max_iterations), ceiling
                    )
                elif int(declared) > ceiling:
                    raise ValueError(
                        f"workflow declares max_iterations={int(declared)} above the "
                        f"operator ceiling {ceiling} - raise the ceiling "
                        "(gateway console / max_iterations_ceiling) or lower the "
                        "workflow's declared value; refusing at start, never "
                        "truncating mid-run"
                    )

        # Ensure a durable `_runtime` namespace exists and seed default provider/model metadata
        # from the Runtime config (best-effort).
        #
        # Rationale:
        # - The Runtime is the orchestration authority (ADR-0001/0014), and `start()` is the
        #   choke point where durable run state is initialized.
        # - Agents/workflows should not have to guess/duplicate routing metadata to make prompt
        #   composition decisions (e.g. native-tools => omit Tools(session) prompt catalogs).
        runtime_ns = vars.get("_runtime")
        if not isinstance(runtime_ns, dict):
            runtime_ns = {}
            vars["_runtime"] = runtime_ns
        # ROUTE TRUTH (silent-substitution defect, 2026-08-02).
        #
        # `_runtime.provider/model` is the answer to "what did this run
        # actually talk to" -- it is what the ledger shows, what the console
        # reports, and what drift detectors compare against. It used to be
        # seeded ONLY from `self._config`, the PROCESS-level default frozen at
        # host construction. A run that carried its own route in `vars`
        # (`{"provider": "lmstudio", "model": "qwen/qwen3-4b"}` -- how every
        # `coding-agent` sub-workflow passes a model) was therefore stamped
        # with whatever the host happened to default to. Reproduced live: a
        # pure-lmstudio 4B session whose sub-runs all read
        # `_runtime.model = "gpt-5.4"`, `_runtime.provider = "openai-compatible"`.
        # The LLM call itself still honored the per-call pin, so nothing
        # misrouted -- but every observer of the run state was told a model
        # that was never called. An operator auditing "which model ran my
        # work" could not get a true answer out of the runtime.
        #
        # Precedence, highest first:
        #   1. `_runtime.provider/model` -- an explicit pin by the host/app.
        #   2. `vars.provider/model`     -- THIS run's selected route.
        #   3. `self._config`            -- the process default (nobody's word).
        try:
            def _clean_route(value: Any) -> Optional[str]:
                return value.strip() if isinstance(value, str) and value.strip() else None

            provider_id = _clean_route(vars.get("provider")) or _clean_route(
                getattr(self._config, "provider", None)
            )
            model_id = _clean_route(vars.get("model")) or _clean_route(
                getattr(self._config, "model", None)
            )
            if provider_id:
                runtime_ns.setdefault("provider", provider_id)
            if model_id:
                runtime_ns.setdefault("model", model_id)
        except Exception:
            pass

        # Seed tool-support metadata from model capabilities (best-effort).
        #
        # This makes the native-vs-prompted tools decision explicit and durable in run state,
        # so adapters/UI helpers don't have to guess or re-run AbstractCore detection logic.
        try:
            caps = getattr(self._config, "model_capabilities", None)
            if isinstance(caps, dict):
                tool_support = caps.get("tool_support")
                if isinstance(tool_support, str) and tool_support.strip():
                    ts = tool_support.strip()
                    # Capability-bit PROVENANCE (abstractagent wave-F P1,
                    # commons c1801): the bits describe the CONFIG model, but
                    # per-run routing (`_runtime.model`) can point at a
                    # DIFFERENT model — a native-default runtime routing to a
                    # prompted model made CodeAct complete silently with
                    # code-as-prose. Stamping WHICH model the bits were
                    # derived for lets consumers detect staleness.
                    cap_model = getattr(self._config, "model", None)
                    cap_model_s = (
                        cap_model.strip()
                        if isinstance(cap_model, str) and cap_model.strip()
                        else None
                    )
                    if cap_model_s:
                        runtime_ns.setdefault("tool_support_model", cap_model_s)

                    # ...but provenance only helps a consumer that CHECKS it.
                    # Stamping the bits unconditionally hands every consumer a
                    # confident `supports_native_tools` derived from a model
                    # this run will never call. So seed the bits ONLY when the
                    # capability model IS the routed model. On a mismatch leave
                    # them unset: absent bits make consumers resolve
                    # capabilities for the real model (or fall back to the safe
                    # prompted posture), which is the failure direction that
                    # does not silently produce code-as-prose.
                    routed_model = runtime_ns.get("model")
                    routed_model_s = (
                        routed_model.strip()
                        if isinstance(routed_model, str) and routed_model.strip()
                        else None
                    )
                    if (
                        cap_model_s is None
                        or routed_model_s is None
                        or routed_model_s == cap_model_s
                    ):
                        runtime_ns.setdefault("tool_support", ts)
                        runtime_ns.setdefault("supports_native_tools", ts == "native")
                    else:
                        runtime_ns.setdefault("tool_support_stale_for_model", routed_model_s)
        except Exception:
            pass

        run = RunState.new(
            workflow_id=workflow.workflow_id,
            entry_node=workflow.entry_node,
            vars=vars,
            actor_id=actor_id,
            session_id=session_id,
            parent_run_id=parent_run_id,
            run_id=explicit_id,
        )
        if explicit_id is None:
            self._save_run_state(run)
            return run, True
        return self._run_store.create_if_absent(run)

    def _anchor_discussion_session(
        self, vars: Optional[Dict[str, Any]], *, session_id: str, run_id: Optional[str]
    ) -> Optional[Dict[str, Any]]:
        """Discussion sessions are anchored by their persisted root (automations
        contract B, amendment 4; operator ruling 2026-09-27): every later ROOT
        start in such a session gets the root's `_meta.discussion` (without the
        seed) and the root's OWN workspace policy — `workspace_root`,
        `workspace_access_mode`, `workspace_allowed_paths`, the root's exact
        `workspace_builtin_allow` when it has one, the read-only
        mounts `_runtime.workspace_read_only_paths` (unioned with any the
        caller adds) and the whole-root `workspace_read_only` flag only if the
        root carries it — OVER whatever the caller passed. A failed lookup
        refuses the start (`SessionAttributionError`). Other sessions are
        untouched."""
        attribution = session_attribution(self._run_store, session_id)
        if attribution is None or attribution.get("kind") != "discussion":
            return vars
        # Imported here: `abstractruntime.utils` pulls optional capability
        # stacks, which the package root must not import (install boundary).
        from ..utils.workspace_paths import READ_ONLY_PATHS_KEY, read_only_paths

        if run_id is not None and run_id == attribution["discussion_root_run_id"]:
            return vars  # the root itself (an idempotent re-start): created as requested
        policy = attribution["workspace_policy"]
        if not policy["top"].get("workspace_root"):
            raise SessionAttributionError(
                f"discussion session {session_id}: root {attribution['discussion_root_run_id']} has no workspace_root"
            )
        out = dict(vars or {})
        caller_mounts = read_only_paths(out)
        meta = dict(out["_meta"]) if isinstance(out.get("_meta"), dict) else {}
        meta["discussion"] = dict(attribution["discussion"])
        out["_meta"] = meta
        for key, value in policy["top"].items():
            out[key] = copy.deepcopy(value)
        runtime_ns = dict(out["_runtime"]) if isinstance(out.get("_runtime"), dict) else {}
        for key, value in policy["runtime"].items():
            runtime_ns[key] = copy.deepcopy(value)
        root_mounts = list(runtime_ns.get(READ_ONLY_PATHS_KEY) or [])
        extra = [m for m in caller_mounts if m not in root_mounts]
        if extra:  # the caller may add mounts, never drop the root's
            runtime_ns[READ_ONLY_PATHS_KEY] = root_mounts + extra
        out["_runtime"] = runtime_ns
        return out

    def _save_run_state(self, run: RunState) -> None:
        """Short publication arbitration, never held during effect execution.

        Runtime objects sharing a store in this writer process share this lock.
        A detached cancelled snapshot cannot be overwritten by an older tick or
        command. Raw store writers retain their existing synchronization contract.
        """
        with _RESUME_LOCKS.hold("publication:" + run.run_id):
            # Keep the normal commit path on the store's narrow control read;
            # large SQLite run documents need not be deserialized per save.
            probe = getattr(self._run_store, "probe_control", None)
            control = probe(run.run_id) if callable(probe) else None
            current = self._run_store.load(run.run_id) if control is None or control[0] == RunStatus.CANCELLED.value else None
            if current is not None and current.status == RunStatus.CANCELLED and current is not run:
                raise _RunPublicationCancelled(current)
            self._run_store.save(run)

    def cancel_run(
        self, run_id: str, *, reason: Optional[str] = None, cancelled_by: str = "api"
    ) -> RunState:
        # Only a parked conversational question needs answer/cancel arbitration.
        # Ordinary in-flight cancellation must NEVER wait behind the tick lock.
        run = self.get_state(run_id)
        if run.status == RunStatus.WAITING and question_of(run.waiting):
            with _RESUME_LOCKS.hold("question-resolution:" + run_id):
                return self._cancel_run_commit(run_id, reason=reason, cancelled_by=cancelled_by)
        return self._cancel_run_commit(run_id, reason=reason, cancelled_by=cancelled_by)

    def _cancel_run_commit(self, run_id: str, *, reason: Optional[str] = None, cancelled_by: str = "api") -> RunState:
        with _RESUME_LOCKS.hold("publication:" + run_id):
            return self._cancel_run_publish(run_id, reason=reason, cancelled_by=cancelled_by)

    def _cancel_run_publish(
        self, run_id: str, *, reason: Optional[str] = None, cancelled_by: str = "api"
    ) -> RunState:
        """Cancel a run.

        Sets the run status to CANCELLED. Only RUNNING or WAITING runs can be cancelled.
        COMPLETED, FAILED, or already CANCELLED runs are returned unchanged.

        STOPS THE EFFECT IN FLIGHT (core.effect_cancellation, 2026-09-23): after the
        CANCELLED state is persisted, every effect of this run that is executing in
        this process has its cancel event set — the LLM call stops decoding within
        one token, the attempt ends as a `cancelled` ledger record naming
        `cancelled_by`, and no further effect (tool batch, next model call) starts.
        An already-CANCELLED run is re-signalled too (a second Stop is idempotent
        and reaches an effect the first one could not).

        Args:
            run_id: The run to cancel.
            reason: Optional cancellation reason (stored in error field).
            cancelled_by: Who asked ("command" for a host command, "reaper", ...);
                recorded on the cancelled effect's ledger record.

        Returns:
            The updated RunState.

        Raises:
            KeyError: If run_id not found.
        """
        run = _detached_run_state(self.get_state(run_id))

        # Terminal states cannot be cancelled
        if run.status in (RunStatus.COMPLETED, RunStatus.FAILED):
            return run
        if run.status == RunStatus.CANCELLED:
            request_effect_cancel(run.run_id, cancelled_by=cancelled_by, reason=run.error or reason)
            return run

        question = question_of(run.waiting)
        if question:
            self._record_question_resolution(run, question, "cancelled", {"cancelled_by": cancelled_by})
        run.status = RunStatus.CANCELLED
        run.error = reason or "Cancelled"
        run.waiting = None
        try:
            control = _ensure_control_namespace(run.vars)
            control.pop("paused", None)
            control["cancelled_by"] = str(cancelled_by or "api")
        except Exception:
            pass
        run.updated_at = utc_now_iso()
        self._run_store.save(run)
        # Persist FIRST, then signal: the tick thread, woken by its provider's
        # cancel error, re-probes the store and must find CANCELLED there.
        request_effect_cancel(run.run_id, cancelled_by=cancelled_by, reason=run.error)
        self._append_terminal_status_event(run)
        return run

    def steer(self, run_id: str, message: Any, *, display_text: Optional[str] = None,
              speaker: Optional[str] = None, client_message_id: Optional[str] = None) -> int:
        """Queue a steer message for a live run (hooks plan H4).

        The message is APPENDED to the steer sidecar — never written into run
        vars from this (host) thread. The tick loop drains pending steers into
        `_runtime.inbox` at its next iteration boundary (where the ReAct reason
        node already looks) and acks delivery with an `abstract.steer_seen`
        ledger record. The tick thread stays the ONLY writer of run state.

        Delivery latency, honestly: a RUNNING run sees the steer at its next
        loop boundary; a PARKED (waiting) run only at its next wake — steers do
        not wake runs (emit_event does). Delivery is at-least-once with a
        run-owned watermark dedup, so a crash-replayed drain never doubles a
        message.

        Accepts a plain string (wrapped as {"role": "system", "content": ...})
        or a dict carrying a non-empty string `content`. Returns the sidecar
        seq.

        Raises: RuntimeError (no sidecar configured), KeyError (unknown run),
        ValueError (terminal run / empty message), PermissionError (entity
        visit run — the H5 rite is not built, so the generic path refuses).
        """
        if self._steer_store is None:
            raise RuntimeError(
                "steer() requires a steer_store — construct Runtime(steer_store=...) "
                "(e.g. InMemorySteerSidecar or SqliteSteerSidecar)."
            )
        run = self.get_state(run_id)
        if run.status in (RunStatus.COMPLETED, RunStatus.FAILED, RunStatus.CANCELLED):
            raise ValueError(f"run '{run_id}' is {run.status.value}; a terminal run cannot be steered")
        self._refuse_entity_steer(run)
        if isinstance(message, str):
            text = message.strip()
            if not text:
                raise ValueError("steer message must be a non-empty string or a dict with string content")
            item: Dict[str, Any] = {"role": "system", "content": text}
        elif isinstance(message, dict) and isinstance(message.get("content"), str) and message["content"].strip():
            # The loop consumer reads string `content`; accepting content-less
            # dicts would ack + record a delivery the model can never see.
            item = copy.deepcopy(message)
        else:
            raise ValueError("steer message must be a non-empty string or a dict with string content")
        if display_text is not None:
            if not isinstance(display_text, str) or not display_text.strip() or len(display_text) > 65_536:
                raise ValueError("display_text must contain 1–65536 characters of human input")
            item["public_message"] = {"text": display_text, "speaker": speaker or "person:operator"}
            if client_message_id is not None:
                if not isinstance(client_message_id, str) or not client_message_id.strip():
                    raise ValueError("client_message_id must be a non-empty string")
                item["public_message"]["client_message_id"] = client_message_id
        seq = int(self._steer_store.append(run.run_id, item))
        recorded = display_text is None or self._record_guidance_acceptance(run, seq, item["public_message"])
        # TOCTOU close (adversary P2): the run may have finished between the
        # status check and the append. Recheck once and retire the message so
        # it cannot sit pending forever on a terminal run.
        try:
            latest = self._run_store.load(run_id)
            if latest is not None and latest.status in (
                RunStatus.COMPLETED,
                RunStatus.FAILED,
                RunStatus.CANCELLED,
            ):
                if recorded:
                    self._steer_store.ack(run.run_id, seq)
                if display_text is not None:
                    return seq  # words accepted/retained, never a claim of adoption
                raise ValueError(
                    f"run '{run_id}' finished while the steer was being queued; message retired"
                )
        except ValueError:
            raise
        except Exception:  # pragma: no cover - recheck is best-effort
            pass
        return seq

    def _record_guidance_acceptance(self, run: RunState, seq: int, public: Dict[str, Any]) -> bool:
        """Repairable projection of the durable sidecar admission, never raw inbox data.

        A receipt failure does not turn an already-durable admission into a
        refusal. The sidecar keeps the exact public words; delivery retries
        the receipt BEFORE acknowledging/removing that source.
        """
        try:
            with _RESUME_LOCKS.hold("guidance-receipt:" + run.run_id):
                key = f"system:user_guidance:{seq}"
                if any(r.get("node_id") == "__host_user_guidance__" and r.get("idempotency_key") == key
                       for r in self._ledger_store.list(run.run_id)):
                    return True
                body = {
                    "id": f"{run.run_id}:guidance:{seq}", "text": public["text"],
                    "run_id": run.run_id, "session_id": run.session_id,
                    "speaker": public["speaker"], "seq": seq, "status": "accepted",
                }
                if public.get("client_message_id"):
                    body["client_message_id"] = public["client_message_id"]
                rec = StepRecord.start(run=run, node_id="__host_user_guidance__",
                    effect=Effect(type=EffectType.EMIT_EVENT, payload={"name": "user_guidance", "scope": "run", "payload": body}),
                    idempotency_key=key)
                rec.finish_success(body)
                self._ledger_store.append(rec)
                return True
        except Exception as exc:
            self._health.record_error("guidance_receipt", str(exc))
            logger.warning("accepted guidance %s#%s awaits public receipt repair: %s", run.run_id, seq, exc)
            return False

    def queue_visit_guidance(self, run_id: str, *, text: str, speaker: str,
                             display_text: Optional[str] = None) -> int:
        """Trusted visit-host door: attributed words, consumed by the visit recall rite.

        This does not call/relax generic steer(), write live run vars, wake a
        wait, or claim that the actor adopted the correction.
        """
        run = self.get_state(run_id)
        ns = run.vars.get("_runtime") or {}
        stamp = ns.get("entity") or {}
        visit = run.vars.get("_visit")
        if (not isinstance(visit, dict) or not isinstance(stamp, dict)
                or not stamp.get("visit_id") or speaker not in (stamp.get("participants") or [])):
            raise PermissionError("visit guidance requires a stamped participant on the current visit")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("visit guidance requires non-empty text")
        if (run.status != RunStatus.RUNNING or run.current_node not in
                {"reason", "parse", "act", "observe", "maybe_review", "review_parse"}):
            raise ValueError("the visit is not taking live guidance now; answer its wait or send the next turn")
        if self._steer_store is None:
            raise RuntimeError("visit guidance requires its durable steer sidecar")
        shown = text if display_text is None else display_text
        if not isinstance(shown, str) or not shown.strip() or len(shown) > 65_536:
            raise ValueError("display_text must contain 1–65536 characters of human input")
        seq = int(self._steer_store.append(run_id, {
            "kind": "visit_guidance", "content": text, "speaker": speaker,
            "visit_id": stamp["visit_id"], "turn_id": str((run.vars.get("_turn") or {}).get("turn_id") or ""),
            "channel": "operator-visit", "public_message": {"text": shown, "speaker": speaker},
        }))
        self._record_guidance_acceptance(run, seq, {"text": shown, "speaker": speaker})
        return seq

    @staticmethod
    def _refuse_entity_steer(run: RunState) -> None:
        """H5 interim (entity rite is an enforced seam, not etiquette): a raw
        inbox steer into a stamped-channel (entity visit) run would bypass the
        ruled steer rite — fresh channel-labeled reconstruction, merge+dedup,
        attributed verbatim. Until that consumer exists, the generic path
        REFUSES entity runs loudly instead of delivering an un-rited steer.

        Two signals (adversary P1: vars alone leave a birth window — the door
        seeds `_visit` only after start): the visit vars namespace OR the visit
        workflow id, which is set at run creation and cannot appear later."""
        is_visit_vars = isinstance(run.vars, dict) and isinstance(run.vars.get("_visit"), dict)
        is_visit_workflow = str(getattr(run, "workflow_id", "") or "") == _ENTITY_VISIT_WORKFLOW_ID
        if is_visit_vars or is_visit_workflow:
            raise PermissionError(
                f"run '{run.run_id}' is an entity visit run; raw steers are refused — "
                "entity steering requires the steer rite (hooks plan H5), which is "
                "not built yet. Speak through the visit channel instead."
            )

    def _drain_steer_messages(self, run: RunState) -> None:
        """Move pending sidecar steers into `_runtime.inbox` (tick-thread only).

        Called at tick iteration boundaries. A sidecar failure is contained to
        a warning — steering must never be able to fail the run it is trying
        to help.

        Ordering (adversary P0: the first cut acked BEFORE saving, so a crash
        between the two silently lost a durable steer):
          1. filter pending by the run-owned watermark (`_runtime.steer_watermark`)
             — the dedup that makes redelivery safe;
          2. recheck external control (a cancel landing during the sidecar read
             must not be clobbered by our save — the loop-top check is stale by
             one I/O);
          3. deliver + advance the watermark + SAVE (delivery and dedup cursor
             land atomically in the run's own durable state);
          4. ledger record (`abstract.steer_seen`, the observable ack);
          5. sidecar ack LAST (pure bookkeeping: a crash before it redelivers,
             and the watermark filters the duplicates).
        """
        if self._steer_store is None:
            return
        try:
            items = self._steer_store.pending(run.run_id)
        except Exception as e:  # pragma: no cover - defensive
            logger.warning("steer sidecar read failed for run %s: %s", run.run_id, e)
            return
        if not items:
            return
        try:
            if not isinstance(run.vars, dict):
                return
            # H5 at DELIVERY time too: refuse to deliver into a visit run even
            # if a message slipped past the append-time guard (birth window).
            visit_guidance = False
            try:
                self._refuse_entity_steer(run)
            except PermissionError:
                stamp = (run.vars.get("_runtime") or {}).get("entity") or {}
                for item in items:
                    msg = item.get("message") or {}
                    if (msg.get("kind") != "visit_guidance" or msg.get("visit_id") != stamp.get("visit_id")
                            or msg.get("speaker") not in (stamp.get("participants") or [])):
                        logger.warning("raw steer refused at visit delivery; use the attributed visit door")
                        return
                visit_guidance = True
            for entry in items:
                msg = entry.get("message") or {}
                public = msg.get("public_message")
                if isinstance(public, dict) and not self._record_guidance_acceptance(run, int(entry["seq"]), public):
                    return  # durable source remains pending; no silent loss or false delivery
            runtime_ns = run.vars.get("_runtime")
            if not isinstance(runtime_ns, dict):
                runtime_ns = {}
                run.vars["_runtime"] = runtime_ns
            watermark = int(runtime_ns.get("steer_watermark") or 0)
            fresh = [e for e in items if int(e.get("seq") or 0) > watermark]
            all_seqs = [int(e.get("seq") or 0) for e in items]
            if not fresh:
                # Everything pending was already delivered (crash between save
                # and sidecar-ack): retire the leftovers, delivery already true.
                self._steer_store.ack(run.run_id, max(all_seqs))
                return
            # A cancel/pause may have landed while we read the sidecar; saving
            # our snapshot over it would resurrect the run (the exact clobber
            # this module exists to remove). Recheck on the freshest state.
            try:
                latest = self._run_store.load(run.run_id)
            except Exception:
                latest = None
            if latest is not None and (
                latest.status in (RunStatus.COMPLETED, RunStatus.FAILED, RunStatus.CANCELLED)
                or _is_paused_run_vars(latest.vars)
            ):
                return
            inbox_key = "visit_guidance_pending" if visit_guidance else "inbox"
            inbox = runtime_ns.get(inbox_key)
            if not isinstance(inbox, list):
                inbox = []
                runtime_ns[inbox_key] = inbox
            # Bounded inbox via BACKPRESSURE, never destruction (backlog
            # 0053, reshaped by the 2026-07-14 adversary P2-2: the first
            # cut drop-oldested at delivery — destroying operator words
            # UNREAD while the `steer_seen` record claimed all of them as
            # seen, and engaging before the sidecar's refuse-at-500 could
            # ever backpressure the sender). Now: deliver only up to the
            # inbox headroom and ack ONLY what was delivered — the excess
            # stays PENDING in the sidecar (watermark redelivery is already
            # crash-safe), and a workflow that never drains its inbox
            # eventually surfaces as the sidecar's loud append refusal.
            headroom = INBOX_MAX_MESSAGES - len(inbox)
            if headroom <= 0:
                self._health.increment("inbox_backpressure_total")
                logger.warning(
                    "run %s _runtime.inbox is full (%d messages); %d steer(s) stay "
                    "pending in the sidecar (the workflow is not draining its inbox)",
                    run.run_id,
                    len(inbox),
                    len(fresh),
                )
                return
            deferred = len(fresh) - headroom
            if deferred > 0:
                fresh = fresh[:headroom]
                self._health.increment("inbox_backpressure_total")
                logger.warning(
                    "run %s _runtime.inbox headroom %d < %d pending steer(s); %d stay "
                    "pending in the sidecar for the next boundary",
                    run.run_id,
                    headroom,
                    headroom + deferred,
                    deferred,
                )
            seqs: list[int] = []
            for entry in fresh:
                message = copy.deepcopy(entry.get("message"))
                if visit_guidance:
                    message["seq"] = int(entry.get("seq") or 0)
                inbox.append(message)
                seqs.append(int(entry.get("seq") or 0))
            last_seq = max(seqs)
            runtime_ns["steer_watermark"] = last_seq
            run.updated_at = utc_now_iso()
            self._save_run_state(run)
            # The observable ack (H4): "seen" is a durable fact in the run's
            # own ledger. Shaped like the abstract.status convention (an
            # EMIT_EVENT record with a namespaced name) so ledger consumers
            # classify it — an effect-less COMPLETED record here read as a
            # phantom node completion in every ledger mapper (adversary P1).
            eff = Effect(
                type=EffectType.EMIT_EVENT,
                payload={
                    "name": "abstract.steer_seen",
                    "scope": "run",
                    "payload": {"seqs": seqs, "count": len(seqs), "node_id": run.current_node},
                },
            )
            rec = StepRecord.start(
                run=run,
                node_id=run.current_node,
                effect=eff,
                idempotency_key=f"system:steer_seen:{last_seq}",
            )
            rec.status = StepStatus.COMPLETED
            rec.result = {"emitted": True, "steer_seen": {"seqs": seqs, "count": len(seqs)}}
            rec.ended_at = utc_now_iso()
            self._ledger_store.append(rec)
            self._steer_store.ack(run.run_id, last_seq)
            self._health.increment("steer_drains_total")
            self._health.increment("steer_messages_delivered_total", len(seqs))
        except Exception as e:  # pragma: no cover - defensive
            self._health.record_error("steer_drain", str(e))
            logger.warning("steer sidecar drain failed for run %s: %s", run.run_id, e)

    @_cancelled_publication_as_state
    def pause_run(self, run_id: str, *, reason: Optional[str] = None) -> RunState:
        if question_of(self.get_state(run_id).waiting):
            with _RESUME_LOCKS.hold("question-resolution:" + run_id):
                return self._pause_run_commit(run_id, reason=reason)
        return self._pause_run_commit(run_id, reason=reason)

    def _pause_run_commit(self, run_id: str, *, reason: Optional[str] = None) -> RunState:
        """Pause a run (durably) until it is explicitly resumed.

        Semantics:
        - Pausing a RUNNING run transitions it to WAITING with a synthetic USER wait.
        - Pausing a WAITING run (non-USER waits such as UNTIL/EVENT/SUBWORKFLOW) sets a
          runtime-owned `paused` flag so schedulers/event emitters can skip it.
        - Pausing an ASK_USER wait is a no-op (already blocked by user input).
        """
        run = self.get_state(run_id)

        if run.status in (RunStatus.COMPLETED, RunStatus.FAILED, RunStatus.CANCELLED):
            return run

        # If already paused, keep as-is.
        if _is_paused_run_vars(run.vars):
            return run

        # Don't interfere with real user prompts (ASK_USER).
        if run.status == RunStatus.WAITING and run.waiting is not None:
            if (getattr(run.waiting, "reason", None) == WaitReason.USER
                    and not question_of(run.waiting) and not _is_pause_wait(run.waiting, run_id=run_id)):
                return run

        control = _ensure_control_namespace(run.vars)
        control["paused"] = True
        control["paused_at"] = utc_now_iso()
        if isinstance(reason, str) and reason.strip():
            control["pause_reason"] = reason.strip()

        if run.status == RunStatus.RUNNING:
            run.status = RunStatus.WAITING
            run.waiting = WaitState(
                reason=WaitReason.USER,
                wait_key=f"pause:{run.run_id}",
                resume_to_node=run.current_node,
                prompt="Paused",
                choices=None,
                allow_free_text=False,
                details={"kind": "pause"},
            )

        run.updated_at = utc_now_iso()
        self._save_run_state(run)
        return run

    @_cancelled_publication_as_state
    def resume_run(self, run_id: str) -> RunState:
        if question_of(self.get_state(run_id).waiting):
            with _RESUME_LOCKS.hold("question-resolution:" + run_id):
                return self._resume_paused_run_commit(run_id)
        return self._resume_paused_run_commit(run_id)

    def _resume_paused_run_commit(self, run_id: str) -> RunState:
        """Resume a previously paused run (durably).

        If the run was paused while RUNNING, this clears the synthetic pause wait
        and returns the run to RUNNING. If the run was paused while WAITING
        (UNTIL/EVENT/SUBWORKFLOW), this only clears the paused flag.
        """
        run = self.get_state(run_id)

        if run.status in (RunStatus.COMPLETED, RunStatus.FAILED, RunStatus.CANCELLED):
            return run

        if not _is_paused_run_vars(run.vars):
            return run

        try:
            control = _ensure_control_namespace(run.vars)
            control.pop("paused", None)
            control.pop("pause_reason", None)
            control["resumed_at"] = utc_now_iso()
        except Exception:
            pass

        if run.status == RunStatus.WAITING and _is_pause_wait(run.waiting, run_id=run_id):
            resume_to = getattr(run.waiting, "resume_to_node", None)
            self._apply_resume_payload(run, payload={}, override_node=resume_to)

        run.updated_at = utc_now_iso()
        self._save_run_state(run)
        return run

    def get_state(self, run_id: str) -> RunState:
        run = self._run_store.load(run_id)
        if run is None:
            raise KeyError(f"Unknown run_id: {run_id}")
        return run

    def get_ledger(self, run_id: str) -> list[dict[str, Any]]:
        return self._ledger_store.list(run_id)

    def subscribe_ledger(
        self,
        callback: Callable[[Dict[str, Any]], None],
        *,
        run_id: Optional[str] = None,
    ) -> Callable[[], None]:
        """Subscribe to ledger append events (in-process only).

        This is an optional capability: not all LedgerStore implementations
        support subscriptions. When unavailable, wrap the configured store with
        `abstractruntime.storage.observable.ObservableLedgerStore`.
        """
        subscribe = getattr(self._ledger_store, "subscribe", None)
        if not callable(subscribe):
            raise RuntimeError(
                "Configured LedgerStore does not support subscriptions. "
                "Wrap it with ObservableLedgerStore to enable `subscribe_ledger()`."
            )
        return subscribe(callback, run_id=run_id)

    # ---------------------------------------------------------------------
    # Trace Helpers (Runtime-Owned)
    # ---------------------------------------------------------------------

    def get_node_traces(self, run_id: str) -> Dict[str, Any]:
        """Return runtime-owned per-node traces for a run.

        Traces are stored in `RunState.vars["_runtime"]["node_traces"]`.
        Returns a deep copy so callers can safely inspect without mutating the run.
        """
        run = self.get_state(run_id)
        runtime_ns = run.vars.get("_runtime")
        traces = runtime_ns.get("node_traces") if isinstance(runtime_ns, dict) else None
        return copy.deepcopy(traces) if isinstance(traces, dict) else {}

    def get_node_trace(self, run_id: str, node_id: str) -> Dict[str, Any]:
        """Return a single node trace object for a run.

        Returns an empty `{node_id, steps: []}` object when missing.
        """
        traces = self.get_node_traces(run_id)
        trace = traces.get(node_id)
        if isinstance(trace, dict):
            return trace
        return {"node_id": node_id, "steps": []}

    # ---------------------------------------------------------------------
    # Evidence Helpers (Runtime-Owned)
    # ---------------------------------------------------------------------

    def list_evidence(self, run_id: str) -> list[dict[str, Any]]:
        """List evidence records for a run (index entries only).

        Evidence is indexed as `kind="evidence"` items inside `vars["_runtime"]["memory_spans"]`.
        """
        run = self.get_state(run_id)
        runtime_ns = run.vars.get("_runtime")
        spans = runtime_ns.get("memory_spans") if isinstance(runtime_ns, dict) else None
        if not isinstance(spans, list):
            return []
        out: list[dict[str, Any]] = []
        for s in spans:
            if not isinstance(s, dict):
                continue
            if s.get("kind") != "evidence":
                continue
            out.append(copy.deepcopy(s))
        return out

    def load_evidence(self, evidence_id: str) -> Optional[dict[str, Any]]:
        """Load an evidence record payload from ArtifactStore by id."""
        artifact_store = self._artifact_store
        if artifact_store is None:
            raise RuntimeError("Evidence requires an ArtifactStore; configure runtime.set_artifact_store(...)")
        payload = artifact_store.load_json(str(evidence_id))
        return payload if isinstance(payload, dict) else None

    # ---------------------------------------------------------------------
    # Limit Management
    # ---------------------------------------------------------------------

    def get_limit_status(self, run_id: str) -> Dict[str, Any]:
        """Get current limit status for a run.

        Returns a structured dict with information about iterations, tokens,
        and history limits, including whether warning thresholds are reached.

        Args:
            run_id: The run to check

        Returns:
            Dict with "iterations", "tokens", and "history" status info

        Raises:
            KeyError: If run_id not found
        """
        run = self.get_state(run_id)
        limits = run.vars.get("_limits", {})

        def pct(current: int, maximum: int) -> float:
            return round(current / maximum * 100, 1) if maximum > 0 else 0

        from .vars import DEFAULT_MAX_ITERATIONS, DEFAULT_MAX_TOKENS

        current_iter = int(limits.get("current_iteration", 0) or 0)
        max_iter = int(limits.get("max_iterations", DEFAULT_MAX_ITERATIONS) or DEFAULT_MAX_ITERATIONS)
        tokens_used = int(limits.get("estimated_tokens_used", 0) or 0)
        max_tokens = int(limits.get("max_tokens", DEFAULT_MAX_TOKENS) or DEFAULT_MAX_TOKENS)
        max_input_tokens = limits.get("max_input_tokens")
        max_output_tokens = limits.get("max_output_tokens")

        return {
            "iterations": {
                "current": current_iter,
                "max": max_iter,
                "pct": pct(current_iter, max_iter),
                "warning": pct(current_iter, max_iter) >= limits.get("warn_iterations_pct", 80),
            },
            "tokens": {
                "estimated_used": tokens_used,
                "max": max_tokens,
                "max_input_tokens": max_input_tokens,
                "max_output_tokens": max_output_tokens,
                "pct": pct(tokens_used, max_tokens),
                "warning": pct(tokens_used, max_tokens) >= limits.get("warn_tokens_pct", 80),
            },
            "history": {
                "max_messages": limits.get("max_history_messages", -1),
            },
        }

    def check_limits(self, run: RunState) -> list[LimitWarning]:
        """Check if any limits are approaching or exceeded.

        This is the hybrid enforcement model: the runtime provides warnings,
        workflow nodes are responsible for enforcement decisions.

        Args:
            run: The RunState to check

        Returns:
            List of LimitWarning objects for any limits at warning threshold or exceeded
        """
        warnings: list[LimitWarning] = []
        limits = run.vars.get("_limits", {})

        from .vars import DEFAULT_MAX_ITERATIONS

        # Check iterations
        current = int(limits.get("current_iteration", 0) or 0)
        max_iter = int(limits.get("max_iterations", DEFAULT_MAX_ITERATIONS) or DEFAULT_MAX_ITERATIONS)
        warn_pct = int(limits.get("warn_iterations_pct", 80) or 80)

        if max_iter > 0:
            if current >= max_iter:
                warnings.append(LimitWarning("iterations", "exceeded", current, max_iter))
            elif (current / max_iter * 100) >= warn_pct:
                warnings.append(LimitWarning("iterations", "warning", current, max_iter))

        # Check tokens
        tokens_used = int(limits.get("estimated_tokens_used", 0) or 0)
        from .vars import DEFAULT_MAX_TOKENS

        max_tokens = int(limits.get("max_tokens", DEFAULT_MAX_TOKENS) or DEFAULT_MAX_TOKENS)
        warn_tokens_pct = int(limits.get("warn_tokens_pct", 80) or 80)

        if max_tokens > 0 and tokens_used > 0:
            if tokens_used >= max_tokens:
                warnings.append(LimitWarning("tokens", "exceeded", tokens_used, max_tokens))
            elif (tokens_used / max_tokens * 100) >= warn_tokens_pct:
                warnings.append(LimitWarning("tokens", "warning", tokens_used, max_tokens))

        return warnings

    @_cancelled_publication_as_none
    def update_limits(self, run_id: str, updates: Dict[str, Any]) -> None:
        """Update limits for a running workflow.

        This allows mid-session updates (e.g., from /max-tokens command).
        Only allowed limit keys are updated; unknown keys are ignored.

        Args:
            run_id: The run to update
            updates: Dict of limit updates (e.g., {"max_tokens": 65536})

        Raises:
            KeyError: If run_id not found
        """
        run = self.get_state(run_id)
        limits = run.vars.setdefault("_limits", {})

        allowed_keys = {
            "max_iterations",
            "max_tokens",
            "max_output_tokens",
            "max_input_tokens",
            "max_history_messages",
            "warn_iterations_pct",
            "warn_tokens_pct",
            "estimated_tokens_used",
            "current_iteration",
        }

        for key, value in updates.items():
            if key in allowed_keys:
                limits[key] = value

        self._save_run_state(run)

    def add_terminal_hook(self, hook: Callable[[RunState], None]) -> None:
        """Register a best-effort callback invoked when a run reaches a terminal status.

        Hooks run at the same seam as the terminal `abstract.status` event (all terminal
        transitions, including explicit cancel). They exist for integrations to release
        run-scoped process-local resources; failures are swallowed (never affect the run).
        """
        if callable(hook):
            self._terminal_hooks.append(hook)

    def _append_terminal_status_event(self, run: RunState) -> None:
        """Best-effort: append a durable `abstract.status` event on terminal runs.

        This exists for UI clients that rely on `emit_event` records (e.g. status bars)
        and should not be required for correctness. Failures must be non-fatal.
        Also invokes registered terminal hooks (see add_terminal_hook) — this is the one
        seam every terminal transition passes through, including explicit cancel.
        """
        try:
            status = getattr(getattr(run, "status", None), "value", None) or str(getattr(run, "status", "") or "")
            status_str = str(status or "").strip().lower()
            if status_str not in {RunStatus.COMPLETED.value, RunStatus.FAILED.value, RunStatus.CANCELLED.value}:
                return

            for hook in list(self._terminal_hooks):
                try:
                    hook(run)
                except Exception:
                    pass

            node_id = str(getattr(run, "current_node", None) or "").strip() or "runtime"
            eff = Effect(
                type=EffectType.EMIT_EVENT,
                payload={"name": "abstract.status", "scope": "session", "payload": {"text": status_str}},
            )
            rec = StepRecord.start(
                run=run,
                node_id=node_id,
                effect=eff,
                idempotency_key=f"system:terminal_status:{status_str}",
            )
            rec.finish_success({"emitted": True, "name": "abstract.status", "payload": {"text": status_str}})
            self._ledger_store.append(rec)
        except Exception:
            # Observability must never compromise durability/execution.
            return

    def _append_progress_event(
        self,
        *,
        run: RunState,
        node_id: str,
        step_id: str,
        idempotency_key: str,
        attempt: int,
        event: Any = None,
        args: tuple[Any, ...] = (),
        kwargs: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Best-effort durable progress event for long-running generated-media work."""

        try:
            payload = _progress_event_payload(
                event,
                *tuple(args or ()),
                run=run,
                node_id=node_id,
                step_id=step_id,
                idempotency_key=idempotency_key,
                attempt=attempt,
                **dict(kwargs or {}),
            )
            eff = Effect(
                type=EffectType.EMIT_EVENT,
                payload={"name": "abstract.progress", "scope": "run", "payload": payload},
            )
            # Key suffix is a pure uniquifier (never probed — this record is
            # appended already-completed). The old ledger-count suffix parsed
            # the ENTIRE ledger per progress tick (backlog 0068: generated-
            # media runs pay one full parse per callback); a uuid costs
            # nothing on every backend and no consumer reads the key shape.
            rec = StepRecord.start(
                run=run,
                node_id=node_id,
                effect=eff,
                idempotency_key=f"system:progress:{step_id}:{uuid.uuid4().hex[:12]}",
            )
            rec.finish_success({"emitted": True, "name": "abstract.progress", "payload": payload})
            self._ledger_store.append(rec)
        except Exception:
            return

    def _runtime_progress_callback(
        self,
        effect: Effect,
        *,
        run: RunState,
        node_id: str,
        step_id: str,
        idempotency_key: str,
        attempt: int,
    ) -> Optional[Callable[..., None]]:
        """The durable progress sink offered to ONE effect attempt, or None.

        Returned, not injected: the caller installs it on
        `core.progress_channel` for the duration of the handler call, so
        `effect.payload` stays JSON-serialisable end to end (a callable in the
        payload broke every consumer that `json.dumps` it). It closes over this
        attempt's step identity, which is why a new one is built per attempt.
        """

        if not _effect_accepts_progress_callback(effect):
            return None

        def _on_progress(event: Any = None, *args: Any, **kwargs: Any) -> None:
            self._append_progress_event(
                run=run,
                node_id=node_id,
                step_id=step_id,
                idempotency_key=idempotency_key,
                attempt=attempt,
                event=event,
                args=tuple(args),
                kwargs=kwargs,
            )

        return _on_progress

    def _runtime_delta_callback(
        self,
        effect: Effect,
        *,
        run: RunState,
        node_id: str,
        step_id: str,
    ) -> Optional[LiveDeltaEmitter]:
        """The live delta emitter offered to ONE LLM_CALL attempt, or None.

        Offered only when all three hold: the effect is an LLM_CALL, the run's
        `_runtime.stream` is exactly True (False is an explicit off, anything
        else is not a request), and a host registered a sink with
        `set_live_delta_sink`. Installed beside the progress callback on
        `core.progress_channel`, never in the payload, and closed with exactly
        one `llm.delta_end` by `_execute_effect_with_retry`.
        """

        sink = self._live_delta_sink
        if sink is None or effect.type != EffectType.LLM_CALL:
            return None
        runtime_ns = run.vars.get("_runtime") if isinstance(run.vars, dict) else None
        if not isinstance(runtime_ns, dict) or runtime_ns.get("stream") is not True:
            return None
        return LiveDeltaEmitter(
            sink,
            run_id=run.run_id,
            parent_run_id=getattr(run, "parent_run_id", None),
            node_id=str(node_id),
            call_id=str(step_id),
        )

    def tick(
        self,
        *,
        workflow: WorkflowSpec,
        run_id: str,
        max_steps: int = 100,
        step_gate: Optional[Callable[[], bool]] = None,
    ) -> RunState:
        """Timed wrapper (backlog 0054/0053): every tick lands in the health
        histogram, and ticks that executed at least one effect step refresh
        the vars-size gauge (gated on step activity so a scheduler sweeping
        parked runs never pays a serialization per probe).

        `step_gate` (host pause, 2026-09-05): an optional callable the loop
        consults at EVERY step boundary; when it answers False the tick
        returns the persisted state without executing the next node. The
        run stays RUNNING and resumes on a later tick — this is how a host
        (the gateway's pause switch) stops execution mid-tick instead of
        waiting for up to `max_steps` LLM/tool steps to finish. A gate that
        raises is treated as open (logged once), never as a silent freeze.
        """
        import time as _time

        t0 = _time.perf_counter()
        try:
            # The whole tick holds the run's mutation lock (see
            # `run_mutation_lock`): writers that load-modify-save the run
            # between two of this tick's steps would otherwise be overwritten
            # by the next save of the in-memory RunState.
            with run_mutation_lock(run_id):
                state = self._tick_impl(workflow=workflow, run_id=run_id, max_steps=max_steps, step_gate=step_gate)
        except _RunPublicationCancelled as cancelled:
            state = cancelled.state
        except EffectInterrupted:
            # The host stopped on purpose mid-effect: not a breakage of this tick
            # (no `record_error`). The run stays RUNNING at its last durable step;
            # the host decides what to say and when to tick again.
            raise
        except EffectKilled:
            # A hard-stop injection that landed BETWEEN effects (its target
            # finished a moment before it was delivered): nothing of this tick's
            # current step was half-done by it, the persisted state is intact,
            # and the next tick continues from there.
            logger.warning(f"tick of run {run_id} interrupted by a kill aimed at an effect that had already finished; resuming from the persisted state")
            state = self.get_state(run_id)
        except BaseException as e:
            # The ring exists to answer "what broke last" — a raising tick is
            # the dominant breakage class and must reach it (adversary P3).
            self._health.record_error("tick", f"{type(e).__name__}: {e}")
            raise
        finally:
            self._health.observe_tick((_time.perf_counter() - t0) * 1000.0)
        try:
            # Gate on the RUN OBJECT's own flag, not the runtime-global step
            # counter (adversary P2-3: with a second thread executing effects
            # on this Runtime — the entity-lane shape — a global before/after
            # compare made 30% of parked-run probes serialize a parked run's
            # full vars, and turned the gauge into last-writer-wins noise).
            if state is not None and getattr(state, "_effect_executed_this_tick", False):
                try:
                    delattr(state, "_effect_executed_this_tick")
                except Exception:
                    pass
                self._observe_vars_size(state)
        except Exception:  # pragma: no cover - observability never fails the tick
            pass
        return state

    _step_gate_error_logged = False

    def _step_gate_open(self, step_gate: Callable[[], bool]) -> bool:
        """True when the host's step gate lets the next step run.

        A raising gate is an open gate: the pre-gate behaviour (execute) is
        the only answer that cannot freeze a run forever, and the failure is
        logged once per runtime so the host hears about its broken gate."""
        try:
            return bool(step_gate())
        except Exception as exc:  # noqa: BLE001 - a gate must never fail a tick
            if not self._step_gate_error_logged:
                self._step_gate_error_logged = True
                logger.warning("tick step_gate raised %s: %s — treating the gate as open", type(exc).__name__, exc)
            return True

    # 0053 vars-size watch: warn once per run per process when serialized
    # vars cross the threshold — the 1.5GB-RSS incident class made visible
    # BEFORE it hurts. The gauge always updates; only the log is once-only.
    VARS_BYTES_WARN_THRESHOLD = 8 * 1024 * 1024

    def _observe_vars_size(self, run: RunState) -> None:
        try:
            size = len(dumps_compact(run.vars).encode("utf-8"))
        except Exception:
            return
        self._health.set_gauge("vars_bytes_last", float(size))
        if size >= self.VARS_BYTES_WARN_THRESHOLD:
            self._health.increment("vars_bytes_threshold_crossings_total")
            if run.run_id not in self._vars_warned_runs:
                self._vars_warned_runs.add(run.run_id)
                logger.warning(
                    "run %s vars serialized to %.1f MB (threshold %.0f MB) — "
                    "state growth will slow every save; check node traces / "
                    "inbox / context.messages growth",
                    run.run_id,
                    size / 1e6,
                    self.VARS_BYTES_WARN_THRESHOLD / 1e6,
                )

    def _tick_impl(
        self,
        *,
        workflow: WorkflowSpec,
        run_id: str,
        max_steps: int = 100,
        step_gate: Optional[Callable[[], bool]] = None,
    ) -> RunState:
        run = self.get_state(run_id)
        # Terminal runs never progress.
        if run.status in (RunStatus.COMPLETED, RunStatus.FAILED, RunStatus.CANCELLED):
            return run
        if _is_paused_run_vars(run.vars):
            return run
        # Host step gate, FIRST consultation: before the due-WAIT auto-resume
        # below mutates the run (a closed gate must leave a WAITING run's
        # `until` untouched on disk AND in the store's cached object).
        if step_gate is not None and not self._step_gate_open(step_gate):
            return run
        if run.status == RunStatus.WAITING:
            # For WAIT_UNTIL we can auto-unblock if time passed
            if run.waiting and run.waiting.reason == WaitReason.UNTIL and run.waiting.until:
                if utc_now_iso() >= run.waiting.until:
                    self._apply_resume_payload(run, payload={}, override_node=run.waiting.resume_to_node)
                else:
                    return run
            elif question_of(run.waiting):
                question = question_of(run.waiting)
                if (self._question_resolution(run_id, question["id"]) is not None
                        or (run.waiting.until and utc_now_iso() >= run.waiting.until)):
                    # Resolve via the same locked commit as an answer; no client timer.
                    with _RESUME_LOCKS.hold("question-resolution:" + run_id):
                        run, finished = self._resume_commit(
                            workflow=workflow, run_id=run_id, wait_key=run.waiting.wait_key,
                            payload=resolution_payload(question_of(run.waiting), "expired"),
                            _question_expiry=True,
                        )
                    if finished:
                        return run
                else:
                    return run
            elif run.waiting and run.waiting.reason == WaitReason.EVENT and run.waiting.until:
                # EVENT wait with a DEADLINE (frozen seam spec D3): the event
                # resume wins before the deadline; past it, the wait resolves
                # as a labeled timeout — {"timed_out": true} lands in the
                # wait's result_key so the workflow's routing node can take
                # the close path. Same lexicographic-UTC due-ness as UNTIL.
                if utc_now_iso() >= run.waiting.until:
                    timeout_payload = {"timed_out": True, "until": run.waiting.until}
                    if run.waiting.result_key:
                        _set_nested(run.vars, run.waiting.result_key, timeout_payload)
                    self._apply_resume_payload(
                        run, payload=timeout_payload, override_node=run.waiting.resume_to_node
                    )
                else:
                    return run
            else:
                return run

        # IMPORTANT (Web hosts / concurrency):
        # A run may be paused/cancelled by an external control plane (e.g. AbstractFlow Web UI)
        # while we're blocked inside a long-running effect (LLM/tool execution).
        #
        # We make `tick()` resilient to that by re-loading the persisted RunState before
        # committing any updates. If an external pause/cancel is observed, we stop without
        # overwriting it.
        def _abort_if_externally_controlled() -> Optional[RunState]:
            # Fast path (backlog 0068): this probe runs at loop top AND before
            # every save, and needs exactly two fields — on the SQLite backend
            # the full-document load cost ~2.4ms per probe at multi-MB states.
            # `probe_control` reads the column twin written in the same
            # transaction as run_json (same truth, same freshness); when the
            # probe answers "not controlled" the full load is skipped
            # entirely. Controlled answers still full-load: the caller
            # returns the RunState. Stores without the method (or pre-0068
            # rows answering None) keep the historical load.
            probe = getattr(self._run_store, "probe_control", None)
            if callable(probe):
                try:
                    probed = probe(run_id)
                except Exception:
                    probed = None
                if probed is not None:
                    status_str, paused = probed
                    if status_str != RunStatus.CANCELLED.value and not paused:
                        return None
            try:
                latest = self.get_state(run_id)
            except Exception:
                return None
            if latest.status == RunStatus.CANCELLED:
                return latest
            if _is_paused_run_vars(latest.vars):
                return latest
            return None

        steps = 0
        while steps < max_steps:
            # Host step gate (see tick()): consulted BEFORE any work for this
            # step, at a boundary where `run` is exactly what the store holds
            # (the previous iteration saved before continuing). Returning
            # here mirrors the externally-controlled early returns below —
            # nothing to persist, nothing half-done.
            # (The first step was already gated at the top of the tick — one
            # consultation per step boundary, never two.)
            if step_gate is not None and steps > 0 and not self._step_gate_open(step_gate):
                return run

            steps += 1

            controlled = _abort_if_externally_controlled()
            if controlled is not None:
                return controlled

            # Steer sidecar drain (H4): deliver queued host steers into
            # `_runtime.inbox` at this boundary — the tick thread is the only
            # writer of run state, so the old inject-into-vars race cannot occur.
            self._drain_steer_messages(run)

            handler = workflow.get_node(run.current_node)
            try:
                setattr(run, "_runtime_artifact_store", self._artifact_store)
                setattr(run, "_runtime_run_store", self._run_store)
                # Controller node handlers append their decision records to
                # the ledger inside the tick (automations contract A).
                setattr(run, "_runtime_ledger_store", self._ledger_store)
                setattr(run, "_runtime_run_id", run.run_id)
                setattr(run, "_runtime_session_id", run.session_id)
                # Email (0992 WP2): the tool handler resolves the executing
                # run's account through this runtime's resolver; the
                # automation controller reads the inbox and the binding.
                setattr(run, "_runtime_email_resolver", self._email_context_resolver)
                setattr(run, "_runtime_session_tool_policy_store", self._session_tool_policy_store)
                # Who sends: "action" only for the runtime's own send-email action
                # (node-function identity), else "agent_tool" (the host applies the
                # user's "Agent email tools" choice to those).
                from ..email.actions import email_use_for_workflow

                setattr(run, "_runtime_email_use", email_use_for_workflow(workflow))
                setattr(run, "_runtime_email_binding", self._email_binding)
                setattr(run, "_runtime_occurrence_input_resolver", self._occurrence_input_resolver)
                setattr(run, "_runtime_event_inbox", self._event_inbox)
            except Exception:
                pass
            try:
                plan = handler(run, self._ctx)
            except Exception as exc:
                refusal = _node_refusal_details(exc)
                if refusal is None:
                    raise
                # A node that refuses its own inputs as given (the refusal contract:
                # `request_refused = True`, e.g. a `generate_music` seed of 7.5) fails the run
                # like a refused effect: typed, recorded on the ledger, never retried. Any
                # other exception still propagates.
                controlled = _abort_if_externally_controlled()
                if controlled is not None:
                    return controlled
                node_id = str(run.current_node or "") or "unknown"
                rec = StepRecord.start(run=run, node_id=node_id, effect=None)
                rec.finish_failure(refusal["message"], details=refusal)
                self._ledger_store.append(rec)
                run.status = RunStatus.FAILED
                run.error = refusal["message"]
                run.error_details = copy.deepcopy(refusal)
                run.updated_at = utc_now_iso()
                self._save_run_state(run)
                self._append_terminal_status_event(run)
                return run

            # Completion
            if plan.complete_output is not None:
                with _RESUME_LOCKS.hold("publication:" + run.run_id):
                    current = self._run_store.load(run.run_id)
                    if current is not None and current.status == RunStatus.CANCELLED and current is not run:
                        raise _RunPublicationCancelled(current)
                    controlled = _abort_if_externally_controlled()
                    if controlled is not None:
                        return controlled
                    run.status = RunStatus.COMPLETED
                    run.output = plan.complete_output
                    run.updated_at = utc_now_iso()
                    # CRASH-ORDERING INVARIANT (0045, docs/architecture.md):
                    # the completion record appends BEFORE the save that makes
                    # completion true. Save-then-append was inversion 1 - a
                    # crash in between minted a COMPLETED run whose ledger
                    # never terminated (the busy-poller incident shape).
                    # Idempotency-keyed so a crash-replay (append landed, save
                    # did not) re-completes without a duplicate terminal record.
                    self._append_completion_record(
                        run, node_id=plan.node_id,
                        result={"completed": True, "output": _jsonable(run.output)},
                    )
                    self._save_run_state(run)
                    self._append_terminal_status_event(run)
                    return run

            # Pure transition
            if plan.effect is None:
                if not plan.next_node:
                    raise ValueError(f"Node '{plan.node_id}' returned no effect and no next_node")
                controlled = _abort_if_externally_controlled()
                if controlled is not None:
                    return controlled
                _record_transition_predecessor(run, node_id=plan.node_id, next_node=plan.next_node)
                run.current_node = plan.next_node
                run.updated_at = utc_now_iso()
                self._save_run_state(run)
                continue

            # Effectful step - check for prior completed result (idempotency)
            effect = plan.effect
            try:
                _warn_if_tool_calls_missing_call_id(run=run, node_id=plan.node_id, effect=effect)
            except Exception:
                pass
            idempotency_key = self._effect_policy.idempotency_key(
                run=run, node_id=plan.node_id, effect=effect
            )
            effect = _ensure_tool_calls_have_runtime_ids(effect=effect, idempotency_key=idempotency_key)
            prior_result = self._find_prior_completed_result(run.run_id, idempotency_key)
            reused_prior_result = prior_result is not None
            if reused_prior_result:
                # Crash-replay collapse (at-most-once doing its job) — was
                # visible only inside node traces before 0054.
                self._health.increment("replay_reuses_total")

            # ISSUANCE COUNTER advance (agent seat P0, 2026-07-13; TIMING
            # hardened by the replay adversary P1, 2026-07-14): the key
            # above hashed the CURRENT `_runtime.effect_seq`; the NEXT
            # issuance must see it advanced so a byte-identical payload
            # re-issued at the same node EXECUTES instead of replaying this
            # step's stale result. The advance is applied IMMEDIATELY BEFORE
            # each save that lands THIS step (completed/waiting/failed/
            # absorbed), never at probe time: file-backed run stores alias
            # loaded RunStates, so a concurrent control-plane save (pause,
            # limits update) between probe and step-save used to serialize
            # the advanced counter WITHOUT the step's result — after a
            # restart the replay recomputed a DIFFERENT key, missed the
            # completed record, and re-executed the effect. With the
            # advance bound to the step's own saves, any out-of-band save
            # carries the UN-advanced counter and crash-replay recomputes
            # THIS key and reuses THIS result — exact at-most-once holds.
            def _advance_effect_seq() -> None:
                try:
                    rt_ns = run.vars.setdefault("_runtime", {})
                    if isinstance(rt_ns, dict):
                        try:
                            current_seq = int(rt_ns.get("effect_seq", 0))
                        except (TypeError, ValueError):
                            current_seq = 0
                        rt_ns["effect_seq"] = current_seq + 1
                except Exception:
                    pass  # a malformed vars tree must not kill the tick; keys stay stable

            # Measure effect execution duration (wall-clock). This is used for
            # host-side UX (badges, throughput estimates) and is stored in the
            # runtime-owned node trace (JSON-safe).
            import time
            t0 = time.perf_counter()

            if prior_result is not None:
                # Reuse prior result - skip re-execution
                outcome = EffectOutcome.completed(prior_result)
            else:
                # For LLM calls, inject runtime grounding into the effect payload so ledger consumers
                # can see exactly what the model was sent (timestamp + country), without mutating the
                # durable run context.
                effect = _maybe_inject_llm_call_grounding_for_ledger(effect=effect)
                # Execute with retry logic
                outcome = self._execute_effect_with_retry(
                    run=run,
                    node_id=plan.node_id,
                    effect=effect,
                    idempotency_key=idempotency_key,
                    default_next_node=plan.next_node,
                )

            duration_ms = float((time.perf_counter() - t0) * 1000.0)

            # SPIN DISCRIMINATOR `_runtime.wait_until_streak` (gateway c4768,
            # from the stale-poller incident c4757: a leaked status poller
            # re-armed wait_until every ~4.5s for two days = an 86,924-record
            # ledger). Semantics, exactly as adopted on the thread: each
            # wait_until PARK increments; ANY other effect dispatch resets —
            # a run doing real work (llm_call/tool_calls/emit_event/
            # start_subworkflow/memory/diary...) is effect-sparse, not idle,
            # and its streak stays 0. A wait_until that RESUMES (completed/
            # timed-out) leaves the streak untouched: the spinner's cycle is
            # park->due->pure nodes->park, and a reset on resume would make
            # the count oscillate 1->0 and never accumulate. The gateway
            # reaper READS this as its O(1) positive spin proof (deny-safe:
            # absent key or low streak = never reap); the mutation rides the
            # SAME save that lands the step, like effect_seq above, so the
            # counter can never disagree with the ledger it summarizes.
            try:
                _etype = getattr(effect.type, "value", None) or str(effect.type)
                _rt_ns = run.vars.get("_runtime")
                if _etype == "wait_until":
                    if outcome.status == "waiting":
                        _rt_ns = run.vars.setdefault("_runtime", {})
                        if isinstance(_rt_ns, dict):
                            try:
                                _streak = int(_rt_ns.get("wait_until_streak", 0))
                            except (TypeError, ValueError):
                                _streak = 0
                            _rt_ns["wait_until_streak"] = _streak + 1
                elif isinstance(_rt_ns, dict) and _rt_ns.get("wait_until_streak"):
                    # Reset only when present-and-nonzero: runs that never
                    # spun never grow the key (vars stay lean).
                    _rt_ns["wait_until_streak"] = 0
            except Exception:
                pass  # bookkeeping must never kill a tick

            # Evidence capture (runtime-owned, durable):
            # After tool execution completes, record provenance-first evidence for a small set of
            # external-boundary tools (web_search/fetch_url/execute_command). This must happen
            # BEFORE we persist node traces / result_key outputs so run state remains bounded.
            try:
                if (
                    not reused_prior_result
                    and effect.type == EffectType.TOOL_CALLS
                    and outcome.status == "completed"
                ):
                    self._maybe_record_tool_evidence(
                        run=run,
                        node_id=plan.node_id,
                        effect=effect,
                        tool_results=outcome.result,
                    )
            except Exception:
                # Evidence capture should never crash the run; failures are recorded in run vars.
                pass

            _record_node_trace(
                run=run,
                node_id=plan.node_id,
                effect=effect,
                outcome=outcome,
                idempotency_key=idempotency_key,
                reused_prior_result=reused_prior_result,
                duration_ms=duration_ms,
                artifact_store=self._artifact_store,
            )

            # Best-effort token observability: surface last-known input token usage in `_limits`.
            #
            # AbstractCore responses generally populate `usage` (prompt/input/output/total tokens).
            # We store the input-side usage as `estimated_tokens_used` so host UIs and workflows
            # can reason about compaction budgets without re-tokenizing.
            try:
                if effect.type == EffectType.LLM_CALL and outcome.status == "completed" and isinstance(outcome.result, dict):
                    usage = outcome.result.get("usage")
                    if isinstance(usage, dict):
                        raw_in = usage.get("input_tokens")
                        if raw_in is None:
                            raw_in = usage.get("prompt_tokens")
                        if raw_in is None:
                            raw_in = usage.get("total_tokens")
                        if raw_in is not None and not isinstance(raw_in, bool):
                            limits = run.vars.get("_limits")
                            if not isinstance(limits, dict):
                                limits = {}
                                run.vars["_limits"] = limits
                            limits["estimated_tokens_used"] = int(raw_in)
            except Exception:
                pass

            if outcome.status == "cancelled":
                # STOPPED MID-EFFECT (core.effect_cancellation). Nothing of this
                # step lands: no result_key write, no transition — so no tool
                # batch starts and no partial output feeds another model call.
                # The normal case: the cancel command already persisted
                # CANCELLED, and the store probe returns it untouched.
                with _RESUME_LOCKS.hold("publication:" + run.run_id):
                    current = self._run_store.load(run.run_id)
                    if current is not None and current.status == RunStatus.CANCELLED and current is not run:
                        raise _RunPublicationCancelled(current)
                    controlled = _abort_if_externally_controlled()
                    if controlled is not None:
                        return controlled
                    # A cancel that did not come through `cancel_run` (e.g. a host
                    # signalled the effect directly): end the run CANCELLED here,
                    # with the attribution, rather than leave it RUNNING.
                    details = outcome.result if isinstance(outcome.result, dict) else {}
                    run.status = RunStatus.CANCELLED
                    run.error = str(details.get("reason") or f"Cancelled ({details.get('cancelled_by') or 'unknown'})")
                    run.waiting = None
                    run.updated_at = utc_now_iso()
                    _advance_effect_seq()
                    self._save_run_state(run)
                    self._append_terminal_status_event(run)
                    return run

            if outcome.status == "failed":
                # OPT-IN FAILURE ABSORPTION (`payload._absorb_failure`, the
                # fdf01e0 rule class generalized): a staged applier over
                # elections (visit close-reflection: summary/interest/diary/
                # feelings) must survive one refused election — a door
                # refusal is the gate doing its job, and terminal-failing
                # the run converts a policy refusal into a dead visit AND
                # kills every stage queued behind it. With the flag set and
                # a next_node to go to, the failure lands LOUDLY in the
                # effect's result_key ({"ok": False, "absorbed_failure":
                # <error>}) and the run continues; the ledger StepRecord and
                # node trace above already recorded the failure honestly.
                # Retries are unaffected: absorption converts only the
                # FINAL failed outcome, after the effect policy's retries.
                with _RESUME_LOCKS.hold("publication:" + run.run_id):
                    current = self._run_store.load(run.run_id)
                    if current is not None and current.status == RunStatus.CANCELLED and current is not run:
                        raise _RunPublicationCancelled(current)
                    absorb = False
                    try:
                        absorb = bool((effect.payload or {}).get("_absorb_failure"))
                    except Exception:
                        absorb = False
                    if absorb and plan.next_node:
                        self._health.increment("absorbed_failures_total")
                        if effect.result_key:
                            absorbed: Dict[str, Any] = {
                                "ok": False,
                                "absorbed_failure": str(outcome.error or "unknown error"),
                            }
                            # The handler's typed fields (`error_details`, e.g. a child that could
                            # not start: `start_failure`), so a caller decides from them, never
                            # from the error text.
                            if isinstance(getattr(outcome, "error_details", None), dict):
                                absorbed["details"] = copy.deepcopy(outcome.error_details)
                            _set_nested(run.vars, effect.result_key, absorbed)
                        controlled = _abort_if_externally_controlled()
                        if controlled is not None:
                            return controlled
                        _record_transition_predecessor(
                            run, node_id=plan.node_id, next_node=plan.next_node
                        )
                        run.current_node = plan.next_node
                        run.updated_at = utc_now_iso()
                        _advance_effect_seq()
                        self._save_run_state(run)
                        continue
                    controlled = _abort_if_externally_controlled()
                    if controlled is not None:
                        return controlled
                    run.status = RunStatus.FAILED
                    run.error = outcome.error or "unknown error"
                    details = getattr(outcome, "error_details", None)
                    run.error_details = copy.deepcopy(details) if isinstance(details, dict) else None
                    run.updated_at = utc_now_iso()
                    _advance_effect_seq()
                    self._save_run_state(run)
                    self._append_terminal_status_event(run)
                    return run

            if outcome.status == "waiting":
                assert outcome.wait is not None
                controlled = _abort_if_externally_controlled()
                if controlled is not None:
                    return controlled
                _record_transition_predecessor(run, node_id=plan.node_id, next_node=plan.next_node)
                run.status = RunStatus.WAITING
                run.waiting = outcome.wait
                run.updated_at = utc_now_iso()
                _advance_effect_seq()
                self._save_run_state(run)
                return run

            # completed
            if effect.result_key and outcome.result is not None:
                _set_nested(run.vars, effect.result_key, outcome.result)

            # Terminal effect node: treat missing next_node as completion.
            #
            # Rationale: StepPlan.complete_output is evaluated *before* effects
            # execute, so an effectful node cannot both execute an effect and
            # complete the run in a single StepPlan. Allowing next_node=None
            # makes "end on an effect node" valid (Blueprint-style UX).
            if not plan.next_node:
                with _RESUME_LOCKS.hold("publication:" + run.run_id):
                    current = self._run_store.load(run.run_id)
                    if current is not None and current.status == RunStatus.CANCELLED and current is not run:
                        raise _RunPublicationCancelled(current)
                    controlled = _abort_if_externally_controlled()
                    if controlled is not None:
                        return controlled
                    run.status = RunStatus.COMPLETED
                    run.output = {"success": True, "result": outcome.result}
                    run.updated_at = utc_now_iso()
                    _advance_effect_seq()
                    # 0045 invariant: terminal evidence appends before the
                    # commit-point save (the effect's own COMPLETED record
                    # exists already; this is the run-level terminal record).
                    self._append_completion_record(
                        run, node_id=plan.node_id,
                        result={"completed": True, "output": _jsonable(run.output)},
                    )
                    self._save_run_state(run)
                    self._append_terminal_status_event(run)
                    return run
            controlled = _abort_if_externally_controlled()
            if controlled is not None:
                return controlled
            _record_transition_predecessor(run, node_id=plan.node_id, next_node=plan.next_node)
            run.current_node = plan.next_node
            run.updated_at = utc_now_iso()
            _advance_effect_seq()
            self._save_run_state(run)

        return run

    def _maybe_record_tool_evidence(
        self,
        *,
        run: RunState,
        node_id: str,
        effect: Effect,
        tool_results: Optional[Dict[str, Any]],
    ) -> None:
        """Best-effort evidence capture for TOOL_CALLS.

        This is intentionally non-fatal: evidence capture must not crash the run,
        but failures should be visible in durable run state for debugging.
        """
        if effect.type != EffectType.TOOL_CALLS:
            return
        if not isinstance(tool_results, dict):
            return
        payload = effect.payload if isinstance(effect.payload, dict) else {}
        tool_calls = payload.get("tool_calls")
        if not isinstance(tool_calls, list) or not tool_calls:
            return

        artifact_store = self._artifact_store
        if artifact_store is None:
            return

        try:
            from ..evidence import EvidenceRecorder

            EvidenceRecorder(artifact_store=artifact_store).record_tool_calls(
                run=run,
                node_id=str(node_id or ""),
                tool_calls=list(tool_calls),
                tool_results=tool_results,
            )
        except Exception as e:
            runtime_ns = _ensure_runtime_namespace(run.vars)
            warnings = runtime_ns.get("evidence_warnings")
            if not isinstance(warnings, list):
                warnings = []
                runtime_ns["evidence_warnings"] = warnings
            warnings.append({"ts": utc_now_iso(), "node_id": str(node_id or ""), "error": str(e)})
            # Bounded (0053): drop-oldest + counter, never unbounded growth.
            if len(warnings) > EVIDENCE_WARNINGS_MAX:
                overflow = len(warnings) - EVIDENCE_WARNINGS_MAX
                del warnings[:overflow]
                runtime_ns["evidence_warnings_dropped"] = (
                    int(runtime_ns.get("evidence_warnings_dropped") or 0) + overflow
                )

    @_cancelled_publication_as_state
    def resume(
        self,
        *,
        workflow: WorkflowSpec,
        run_id: str,
        wait_key: Optional[str],
        payload: Dict[str, Any],
        max_steps: int = 100,
    ) -> RunState:
        # A wait is resumed at most once. The check below and the save that
        # commits the resume run under one per-run lock, so a racing second
        # caller (2026-09-26: the gateway's tick-thread parent resume and its
        # repair pass both resumed one `subworkflow:` wait, and the parent ran
        # its Agent node twice) re-reads the committed state and is refused
        # as "Run is not waiting". The tick after the commit takes the same
        # lock again for its whole duration (`run_mutation_lock`).
        with run_mutation_lock(run_id), _RESUME_LOCKS.hold("question-resolution:" + run_id):
            run, finished = self._resume_commit(
                workflow=workflow, run_id=run_id, wait_key=wait_key, payload=payload
            )
        if finished or max_steps <= 0:
            return run
        return self.tick(workflow=workflow, run_id=run_id, max_steps=max_steps)

    def _question_receipt(self, run: RunState, name: str, data: Dict[str, Any]) -> None:
        """Full durable history; these records are facts, never notification effects."""
        rec = StepRecord.start(
            run=run, node_id="__host_question__",
            effect=Effect(type=EffectType.EMIT_EVENT, payload={"name": name, "scope": "run", "payload": data}),
            idempotency_key=f"system:question:{uuid.uuid4()}",
        )
        rec.finish_success(data)
        self._ledger_store.append(rec)

    def _record_question_resolution(
        self, run: RunState, question: Dict[str, Any], outcome: str, payload: Dict[str, Any]
    ) -> None:
        runtime_ns = _ensure_runtime_namespace(run.vars)
        history = runtime_ns.setdefault("question_outcomes", [])
        if not isinstance(history, list):
            raise ValueError("_runtime.question_outcomes must be a list")
        if any(isinstance(row, dict) and row.get("id") == question["id"] for row in history):
            return
        existing = self._question_resolution(run.run_id, question["id"])
        if existing is not None:
            row = existing["question"]
        else:
            row = {**question, "outcome": outcome, "resolved_at": utc_now_iso()}
            self._question_receipt(run, "abstract.question_resolved", {"question": row, "payload": payload})
        history.append(row)
        if len(history) > QUESTION_HISTORY_LIMIT:
            # Bounded index only; complete entries remain in the ledger.
            del history[:-QUESTION_HISTORY_LIMIT]

    def _question_resolution(self, run_id: str, question_id: str) -> Optional[Dict[str, Any]]:
        """The durable winner also survives receipt append before checkpoint save."""
        for rec in reversed(self._ledger_store.list(run_id)):
            if (rec.get("node_id") != "__host_question__" or rec.get("status") != StepStatus.COMPLETED.value
                    or not str(rec.get("idempotency_key") or "").startswith("system:question:")):
                continue
            effect = rec.get("effect") or {}
            if (effect.get("payload") or {}).get("name") != "abstract.question_resolved":
                continue
            result = rec.get("result") or {}
            if isinstance(result.get("question"), dict) and result["question"].get("id") == question_id:
                return result
        return None

    def _retain_question_reply(
        self, run: RunState, wait_key: str, payload: Dict[str, Any], *, reason: str, save: bool = True
    ) -> bool:
        """Keep late/paused text without applying it to any question or action."""
        question_id = wait_key.removeprefix("question:")
        question = question_of(run.waiting)
        if not question or question.get("id") != question_id:
            history = _ensure_runtime_namespace(run.vars).get("question_outcomes", [])
            question = next((row for row in history if isinstance(row, dict) and row.get("id") == question_id), None)
            if question is None:
                # The bounded index may have rolled over; history remains authoritative.
                for rec in reversed(self._ledger_store.list(run.run_id)):
                    result = rec.get("result") if isinstance(rec, dict) else None
                    candidate = result.get("question") if isinstance(result, dict) else None
                    if isinstance(candidate, dict) and candidate.get("id") == question_id:
                        question = candidate
                        break
        if question is None:
            return False
        receipt = {
            "question_id": question_id, "status": "retained", "reason": reason,
            "payload": copy.deepcopy(payload), "received_at": utc_now_iso(),
            "message": "Your reply was kept as context; it did not answer or resume a question.",
        }
        self._question_receipt(run, "abstract.question_reply_retained", receipt)
        _ensure_runtime_namespace(run.vars)["last_question_reply"] = {
            key: value for key, value in receipt.items() if key != "payload"
        }
        if save:
            run.updated_at = utc_now_iso()
            self._save_run_state(run)
        return True

    def _waiting_record(
        self, run_id: str, wait: Optional[WaitState], effect_type: EffectType
    ) -> Optional[Dict[str, Any]]:
        """The WAITING ledger row of `effect_type` whose wait key is `wait`'s (newest first), or None."""
        wait_key = getattr(wait, "wait_key", None)
        wait_key = wait_key.strip() if isinstance(wait_key, str) else ""
        if not wait_key:
            return None
        for r in reversed(self._ledger_store.list(run_id)):
            if not isinstance(r, dict) or r.get("status") != StepStatus.WAITING.value:
                continue
            rr = r.get("result")
            w = rr.get("wait") if isinstance(rr, dict) else None
            if not isinstance(w, dict) or str(w.get("wait_key") or "") != wait_key:
                continue
            eff = r.get("effect")
            if isinstance(eff, dict) and str(eff.get("type") or "") == effect_type.value:
                return r
        return None

    def _waiting_step_context(
        self, run: RunState, wait: Optional[WaitState], effect_type: EffectType
    ) -> StepContext:
        """The step context of work a RESUME performs for a step that waited (ADR 0011): the waiting step's
        `step_id` and the seq of ITS STARTED row (`find_started_record`, below the WAITING row). Never guessed:
        when the WAITING row or its STARTED row cannot be found (a wait without a key, a ledger the host
        rewrote), the context carries `seq=None` (and no step id if even the WAITING row is missing), so a
        writer stamps the run, never a fabricated row."""
        node_id = str(run.current_node or "")
        try:
            waiting = self._waiting_record(run.run_id, wait, effect_type)
        except Exception:  # noqa: BLE001 - provenance lookup must never block the resume
            waiting = None
        if waiting is None:
            # No WAITING row for this wait key: no step id is known.
            return StepContext(run_id=str(run.run_id), step_id="", seq=None, node_id=node_id, attempt=1,
                               effect_type=effect_type.value)
        step_id = str(waiting.get("step_id") or "")
        attempt = waiting.get("attempt")
        started = None
        try:
            started = self._ledger_store.find_started_record(
                run.run_id, step_id, before_seq=waiting.get("seq")
            ) if step_id else None
        except Exception:  # noqa: BLE001 - see above
            started = None
        # seq=None when the STARTED row is gone: the step is known, its row address is not.
        return StepContext(
            run_id=str(run.run_id),
            step_id=step_id,
            seq=coerce_ledger_seq(started.get("seq")) if isinstance(started, dict) else None,
            node_id=str(waiting.get("node_id") or node_id),
            attempt=int(attempt) if isinstance(attempt, int) and attempt > 0 else 1,
            effect_type=effect_type.value,
            digest=record_digest(started) if isinstance(started, dict) else None,
        )

    def _resume_commit(
        self,
        *,
        workflow: WorkflowSpec,
        run_id: str,
        wait_key: Optional[str],
        payload: Dict[str, Any],
        _question_expiry: bool = False,
    ) -> tuple[RunState, bool]:
        """Validate and persist one resume; returns (run, finished)."""
        run = self.get_state(run_id)
        question = question_of(run.waiting)
        if isinstance(wait_key, str) and wait_key.startswith("question:") and (
            run.status != RunStatus.WAITING or run.waiting is None or wait_key != run.waiting.wait_key
        ):
            if self._retain_question_reply(run, wait_key, payload, reason="already_resolved"):
                return run, True
        if question and _is_paused_run_vars(run.vars):
            if wait_key == run.waiting.wait_key:
                self._retain_question_reply(run, wait_key, payload, reason="paused")
                return run, True
        if _is_paused_run_vars(run.vars):
            raise ValueError("Run is paused")
        if run.status != RunStatus.WAITING or run.waiting is None:
            raise StaleResumeError("Run is not waiting")
        self._health.increment("resumes_total")

        # Validate wait_key if provided
        if wait_key is not None and run.waiting.wait_key is not None and wait_key != run.waiting.wait_key:
            raise StaleResumeError(f"wait_key mismatch: expected '{run.waiting.wait_key}', got '{wait_key}'")

        if question:
            if wait_key != run.waiting.wait_key:
                raise StaleResumeError("conversational question requires its exact wait_key")
            resolved = self._question_resolution(run_id, question["id"])
            expired = bool(run.waiting.until and utc_now_iso() >= run.waiting.until)
            if _question_expiry and not expired and resolved is None:
                raise ValueError("question deadline has not passed")
            if resolved is not None:
                # A crash may have published the winner without saving RunState.
                # Reapply that winner, never arbitrate a second time against a later clock.
                if resolved["question"]["outcome"] == "cancelled":
                    return self._cancel_run_commit(run_id), True
                saved_payload = copy.deepcopy(resolved["payload"])
                if not _question_expiry and payload != saved_payload and payload.get("response") != saved_payload.get("response"):
                    self._retain_question_reply(run, wait_key, payload, reason="already_resolved", save=False)
                payload = saved_payload
            elif expired:
                if not _question_expiry:
                    self._retain_question_reply(run, wait_key, payload, reason="deadline_passed", save=False)
                payload = resolution_payload(question, "expired")
            else:
                if "approved" in payload or not isinstance(payload.get("response"), str) or not payload["response"].strip():
                    raise ValueError("conversational question answer requires a non-empty response string")
                payload = {**payload, **resolution_payload(question, "answered")}
            self._record_question_resolution(run, question, payload["question"]["outcome"], payload)

        resume_to = run.waiting.resume_to_node
        result_key = run.waiting.result_key
        wait_before = run.waiting

        # Keep track of what we actually persisted for this resume (tool resumes may
        # merge blocked-by-allowlist entries back into the payload).
        stored_payload: Dict[str, Any] = payload

        if result_key:
            details = wait_before.details if wait_before is not None else None

            # Special case: subworkflow completion resumed as a tool-style observation.
            if (
                run.waiting.reason == WaitReason.SUBWORKFLOW
                and isinstance(details, dict)
                and bool(details.get("wrap_as_tool_result", False))
                and isinstance(payload, dict)
                and not ("mode" in payload and "results" in payload)
            ):
                tool_name = str(details.get("tool_name") or "start_subworkflow").strip() or "start_subworkflow"
                call_id = str(details.get("call_id") or "subworkflow").strip() or "subworkflow"
                sub_run_id = str(payload.get("sub_run_id") or details.get("sub_run_id") or "").strip()
                child_output = _resolve_artifact_backed_value(payload.get("output"), artifact_store=self._artifact_store)

                answer = ""
                report = ""
                err = None
                success = True
                if isinstance(child_output, dict):
                    # Generic failure envelope support (VisualFlow style).
                    if child_output.get("success") is False:
                        success = False
                        err = str(child_output.get("error") or "Subworkflow failed")
                    a = child_output.get("answer")
                    if isinstance(a, str) and a.strip():
                        answer = a.strip()
                    r = child_output.get("report")
                    if isinstance(r, str) and r.strip():
                        report = r.strip()

                if not answer:
                    if isinstance(child_output, str) and child_output.strip():
                        answer = child_output.strip()
                    else:
                        try:
                            answer = json.dumps(child_output, ensure_ascii=False)
                        except Exception:
                            answer = "" if child_output is None else str(child_output)

                tool_output: Dict[str, Any] = {"rendered": answer, "answer": answer, "sub_run_id": sub_run_id}
                if report and len(report) <= 4000:
                    tool_output["report"] = report

                merged_payload: Dict[str, Any] = {
                    "mode": "executed",
                    "results": [
                        {
                            "call_id": call_id,
                            "name": tool_name,
                            "success": bool(success),
                            "output": tool_output if success else None,
                            "error": None if success else err,
                        }
                    ],
                }
            else:
                # Tool waits may carry blocked-by-allowlist metadata. External hosts typically only execute
                # the filtered subset of tool calls and resume with results for those calls. To keep agent
                # semantics correct (and evidence indices aligned), merge blocked entries back into the
                # resumed payload deterministically.
                merged_payload = payload
                try:
                    # Thin-client tool approvals: resume with {"approved": true|false} and execute the
                    # pending tool calls in-process (runtime-owned), producing tool-results payload.
                    if isinstance(details, dict) and isinstance(payload, dict):
                        mode = str(details.get("mode") or "").strip().lower()
                        tool_calls_any = details.get("tool_calls")
                        is_tool_approval_wait = mode == "approval_required" and isinstance(tool_calls_any, list)
                        is_approval_choice = "approved" in payload and not ("mode" in payload and "results" in payload)

                        if is_tool_approval_wait and is_approval_choice:
                            calls = [dict(x) for x in tool_calls_any if isinstance(x, dict)]

                            def _err(tc: Dict[str, Any], message: str) -> Dict[str, Any]:
                                return {
                                    "call_id": str(tc.get("call_id") or ""),
                                    "runtime_call_id": tc.get("runtime_call_id"),
                                    "name": str(tc.get("name") or ""),
                                    "success": False,
                                    "output": None,
                                    "error": str(message or "Tool call failed"),
                                }

                            approved = bool(payload.get("approved"))
                            deny_reason = str(payload.get("reason") or "Denied by user").strip() or "Denied by user"
                            if not approved:
                                merged_payload = {"mode": "executed", "results": [_err(tc, deny_reason) for tc in calls]}
                            else:
                                tools = getattr(self, "_tool_executor_for_resume", None)
                                if tools is None:
                                    merged_payload = {
                                        "mode": "executed",
                                        "results": [_err(tc, "ToolExecutor is not configured for approval resumes") for tc in calls],
                                    }
                                else:
                                    try:
                                        # Approval is not authorization to widen a run's tool
                                        # ceiling. Re-read ancestors: the grant may have narrowed
                                        # since this wait was persisted (including legacy waits).
                                        ceiling = resolve_tool_scope(run, run_store=self._run_store)
                                        # Nor past a deny the conversation set after the wait
                                        # was shown (session tool policy, contract v1).
                                        denied = self._session_denied_for_resume(run, calls)
                                        allowed_calls = [
                                            tc for tc in calls
                                            if (ceiling is None or str(tc.get("name") or "").strip() in ceiling)
                                            and str(tc.get("name") or "").strip() not in denied
                                        ]
                                        exec_approved = getattr(tools, "execute_approved", None)
                                        # The approved batch runs as THIS run: its email
                                        # binding and this runtime's resolver (0992 WP2).
                                        from ..email.binding import email_run_scope

                                        from ..email.actions import email_use_for_workflow

                                        # The approved tools run as the TOOL_CALLS step that waited for
                                        # approval: publish that step (ADR 0011) so a tool writing memory
                                        # names its ledger row, exactly as it would have without the gate.
                                        with email_run_scope(
                                            run,
                                            resolver=self._email_context_resolver,
                                            use=email_use_for_workflow(workflow),
                                        ), effect_step_context(
                                            self._waiting_step_context(run, wait_before, EffectType.TOOL_CALLS)
                                        ):
                                            out = (
                                                exec_approved(tool_calls=allowed_calls)
                                                if callable(exec_approved)
                                                else tools.execute(tool_calls=allowed_calls)
                                            ) if allowed_calls else {"mode": "executed", "results": []}
                                        if not isinstance(out, dict):
                                            raise TypeError("ToolExecutor returned non-dict")
                                        out_mode = str(out.get("mode") or "").strip().lower()
                                        if out_mode and out_mode != "executed":
                                            raise ValueError(f"ToolExecutor returned non-executed mode '{out_mode}'")
                                        merged_payload = dict(out)
                                        executed_results = out.get("results")
                                        if not isinstance(executed_results, list) or len(executed_results) != len(allowed_calls):
                                            raise ValueError("ToolExecutor returned a mismatched result count")
                                        executed_iter = iter(executed_results)
                                        from ..storage.session_tool_policy import SESSION_POLICY_DENIED_ERROR

                                        merged_payload["results"] = [
                                            _err(tc, f"Tool '{tc.get('name', '')}' is not allowed for this run")
                                            if ceiling is not None and str(tc.get("name") or "").strip() not in ceiling
                                            else _err(tc, SESSION_POLICY_DENIED_ERROR)
                                            if str(tc.get("name") or "").strip() in denied
                                            else next(executed_iter)
                                            for tc in calls
                                        ]
                                    except Exception as e:
                                        merged_payload = {"mode": "executed", "results": [_err(tc, f"Tool execution failed: {e}") for tc in calls]}

                    if isinstance(details, dict):
                        blocked = details.get("blocked_by_index")
                        pre_results = details.get("pre_results_by_index")
                        original_count = details.get("original_call_count")
                        results = merged_payload.get("results") if isinstance(merged_payload, dict) else None
                        fixed_by_index: Dict[str, Any] = {}
                        if isinstance(blocked, dict):
                            fixed_by_index.update(blocked)
                        if isinstance(pre_results, dict):
                            fixed_by_index.update(pre_results)
                        if (
                            fixed_by_index
                            and isinstance(original_count, int)
                            and original_count > 0
                            and isinstance(results, list)
                            and len(results) != original_count
                        ):
                            merged_results: list[Any] = []
                            executed_iter = iter(results)

                            for idx in range(original_count):
                                fixed_entry = fixed_by_index.get(str(idx))
                                if isinstance(fixed_entry, dict):
                                    merged_results.append(fixed_entry)
                                    continue
                                try:
                                    merged_results.append(next(executed_iter))
                                except StopIteration:
                                    merged_results.append(
                                        {
                                            "call_id": "",
                                            "runtime_call_id": None,
                                            "name": "",
                                            "success": False,
                                            "output": None,
                                            "error": "Missing tool result",
                                        }
                                    )

                            merged_payload = dict(merged_payload)
                            merged_payload["results"] = merged_results
                            merged_payload.setdefault("mode", "executed")
                except Exception:
                    merged_payload = payload

            _set_nested(run.vars, result_key, merged_payload)
            stored_payload = merged_payload

            # Ledger-only UIs can get stuck showing a TOOL_CALLS step as "waiting" because the
            # original WAITING record has no corresponding COMPLETED record when execution is
            # delegated to a host and resumed via payload. Best-effort: append a synthetic
            # completion record that reuses the original idempotency_key.
            try:
                if isinstance(wait_before, WaitState):
                    wait_key0 = getattr(wait_before, "wait_key", None)
                    wait_key_str = str(wait_key0).strip() if isinstance(wait_key0, str) else ""
                    if wait_key_str:
                        records = self._ledger_store.list(run.run_id)
                        waiting_rec: Optional[Dict[str, Any]] = None
                        for r in reversed(records):
                            if not isinstance(r, dict):
                                continue
                            if r.get("status") != StepStatus.WAITING.value:
                                continue
                            rr = r.get("result")
                            wait = rr.get("wait") if isinstance(rr, dict) else None
                            if not isinstance(wait, dict):
                                continue
                            if str(wait.get("wait_key") or "") != wait_key_str:
                                continue
                            eff = r.get("effect")
                            if not isinstance(eff, dict):
                                continue
                            if str(eff.get("type") or "") != EffectType.TOOL_CALLS.value:
                                continue
                            waiting_rec = r
                            break

                        if waiting_rec is not None:
                            idem = waiting_rec.get("idempotency_key")
                            idem_str = str(idem).strip() if isinstance(idem, str) else ""
                            if idem_str:
                                # If we already have a COMPLETED record for this idempotency key,
                                # avoid appending duplicates.
                                already_completed = any(
                                    isinstance(r, dict)
                                    and r.get("status") == StepStatus.COMPLETED.value
                                    and str(r.get("idempotency_key") or "") == idem_str
                                    for r in records
                                )
                                if not already_completed:
                                    node_id0 = str(waiting_rec.get("node_id") or run.current_node or "unknown")
                                    attempt0 = waiting_rec.get("attempt")
                                    attempt_int = int(attempt0) if isinstance(attempt0, int) and attempt0 > 0 else 1
                                    completion = StepRecord.start(
                                        run=run,
                                        node_id=node_id0,
                                        effect=None,
                                        attempt=attempt_int,
                                        idempotency_key=idem_str,
                                    )
                                    eff = waiting_rec.get("effect")
                                    completion.effect = eff if isinstance(eff, dict) else None
                                    result_dict = stored_payload if isinstance(stored_payload, dict) else {"result": _jsonable(stored_payload)}
                                    completion.finish_success(result_dict)
                                    self._ledger_store.append(completion)
            except Exception:
                pass
            # Passthrough tool execution: the host resumes with tool results. We still want
            # evidence capture and payload-bounding (store large parts as artifacts) before
            # the run continues.
            try:
                details = run.waiting.details if run.waiting is not None else None
                tool_calls_for_evidence = None
                if isinstance(details, dict):
                    tool_calls_for_evidence = details.get("tool_calls_for_evidence")
                    if not isinstance(tool_calls_for_evidence, list):
                        tool_calls_for_evidence = details.get("tool_calls")

                if isinstance(tool_calls_for_evidence, list):
                    from ..evidence import EvidenceRecorder

                    artifact_store = self._artifact_store
                    if artifact_store is not None and isinstance(payload, dict):
                        EvidenceRecorder(artifact_store=artifact_store).record_tool_calls(
                            run=run,
                            node_id=str(run.current_node or ""),
                            tool_calls=list(tool_calls_for_evidence or []),
                            tool_results=merged_payload,
                        )
            except Exception:
                pass

        # Append a durable "resume" record to the ledger for replay-first clients.
        #
        # Why:
        # - The ledger is the source-of-truth for replay/streaming (ADR-0011/0018).
        # - Without a resume record, user input payloads (ASK_USER / abstract.ask / tool approvals)
        #   only live in RunState.vars and are not visible during ledger-only replay.
        #
        # This is best-effort: failure to append must not compromise correctness.
        try:
            wait_before = run.waiting
            wait_reason_value = None
            wait_key_value = None
            try:
                if wait_before is not None:
                    r0 = getattr(wait_before, "reason", None)
                    wait_reason_value = r0.value if hasattr(r0, "value") else str(r0) if r0 is not None else None
                    wait_key_value = getattr(wait_before, "wait_key", None)
            except Exception:
                wait_reason_value = None
                wait_key_value = None

            payload_for_ledger: Any = stored_payload
            try:
                from ..storage.offloading import _default_max_inline_bytes, offload_large_values

                if self._artifact_store is not None:
                    payload_for_ledger = offload_large_values(
                        stored_payload,
                        artifact_store=self._artifact_store,
                        run_id=str(run.run_id or ""),
                        max_inline_bytes=_default_max_inline_bytes(),
                        base_tags={"source": "resume", "kind": "resume_payload"},
                        root_path="resume.payload",
                        allow_root_replace=False,
                    )
            except Exception:
                payload_for_ledger = stored_payload

            node_id0 = str(getattr(run, "current_node", None) or "")
            rec = StepRecord.start(run=run, node_id=node_id0 or "unknown", effect=None)
            rec.status = StepStatus.COMPLETED
            rec.effect = {
                "type": "resume",
                "payload": {
                    "wait_reason": wait_reason_value,
                    "wait_key": wait_key_value,
                    "resume_to_node": resume_to,
                    "result_key": result_key,
                    "payload": payload_for_ledger,
                },
                "result_key": None,
            }
            rec.result = {"resumed": True}
            rec.ended_at = utc_now_iso()
            self._ledger_store.append(rec)
        except Exception as e:  # noqa: BLE001 - surfaced, never silent (0045 rule 3)
            try:
                self._health.record_error("resume_append", f"{type(e).__name__}: {e}")
            except Exception:  # noqa: BLE001
                pass
            logger.warning(
                "resume record append FAILED for run %s: %s (ledger-only replay "
                "will not see this resume's input payload)", run.run_id, e,
            )

        # Terminal waiting node: if there is no resume target, treat the resume payload as
        # the final output instead of re-executing the waiting node again (which would
        # otherwise create an infinite wait/resume loop).
        if resume_to is None:
            # Capture the wait context for observability before clearing it.
            with _RESUME_LOCKS.hold("publication:" + run.run_id):
                current = self._run_store.load(run.run_id)
                if current is not None and current.status == RunStatus.CANCELLED and current is not run:
                    raise _RunPublicationCancelled(current)
                wait_before = run.waiting
                wait_reason = None
                wait_key0 = None
                try:
                    if wait_before is not None:
                        r0 = getattr(wait_before, "reason", None)
                        wait_reason = r0.value if hasattr(r0, "value") else str(r0) if r0 is not None else None
                        wait_key0 = getattr(wait_before, "wait_key", None)
                except Exception:
                    wait_reason = None
                    wait_key0 = None

                run.status = RunStatus.COMPLETED
                run.waiting = None
                run.output = {"success": True, "result": stored_payload}
                run.updated_at = utc_now_iso()
                # 0045 invariant (inversion 3 was save-then-append): the
                # terminal record appends BEFORE the commit-point save; there
                # is no follow-up tick() to append one later.
                self._append_completion_record(
                    run, node_id=str(getattr(run, "current_node", None) or "") or "unknown",
                    result={
                        "completed": True,
                        "via": "resume",
                        "wait_reason": wait_reason,
                        "wait_key": wait_key0,
                        "output": _jsonable(run.output),
                    },
                )
                self._save_run_state(run)
                self._append_terminal_status_event(run)
                return run, True

        self._apply_resume_payload(run, payload=payload, override_node=resume_to)
        run.updated_at = utc_now_iso()
        self._save_run_state(run)
        return run, False

    # ---------------------------------------------------------------------
    # Internals
    # ---------------------------------------------------------------------

    def _register_builtin_handlers(self) -> None:
        self._handlers[EffectType.WAIT_EVENT] = self._handle_wait_event
        self._handlers[EffectType.WAIT_UNTIL] = self._handle_wait_until
        self._handlers[EffectType.ASK_USER] = self._handle_ask_user
        self._handlers[EffectType.ANSWER_USER] = self._handle_answer_user
        self._handlers[EffectType.EMIT_EVENT] = self._handle_emit_event
        self._handlers[EffectType.SCHEDULE_RUN] = self._handle_schedule_run
        self._handlers[EffectType.PUBLISH_EVENT] = self._handle_publish_event
        self._handlers[EffectType.MEMORY_QUERY] = self._handle_memory_query
        self._handlers[EffectType.MEMORY_TAG] = self._handle_memory_tag
        self._handlers[EffectType.MEMORY_COMPACT] = self._handle_memory_compact
        self._handlers[EffectType.MEMORY_NOTE] = self._handle_memory_note
        self._handlers[EffectType.MEMORY_REHYDRATE] = self._handle_memory_rehydrate
        self._handlers[EffectType.VARS_QUERY] = self._handle_vars_query
        self._handlers[EffectType.START_SUBWORKFLOW] = self._handle_start_subworkflow

    # Built-in memory helpers ------------------------------------------------

    def _global_memory_run_id(self) -> str:
        """Return the global memory run id (stable).

        Hosts can override via `ABSTRACTRUNTIME_GLOBAL_MEMORY_RUN_ID`.
        """
        rid = os.environ.get("ABSTRACTRUNTIME_GLOBAL_MEMORY_RUN_ID")
        rid = str(rid or "").strip()
        if rid and _SAFE_RUN_ID_PATTERN.match(rid):
            return rid
        return _DEFAULT_GLOBAL_MEMORY_RUN_ID

    def _ensure_global_memory_run(self) -> RunState:
        """Load or create the global memory run used as the owner for `scope="global"` spans."""
        rid = self._global_memory_run_id()
        existing = self._run_store.load(rid)
        if existing is not None:
            return existing

        run = RunState(
            run_id=rid,
            workflow_id="__global_memory__",
            status=RunStatus.COMPLETED,
            current_node="done",
            vars={
                "context": {"task": "", "messages": []},
                "scratchpad": {},
                "_runtime": {"memory_spans": []},
                "_temp": {},
                "_limits": {},
            },
            waiting=None,
            output={"messages": []},
            error=None,
            created_at=utc_now_iso(),
            updated_at=utc_now_iso(),
            actor_id=None,
            session_id=None,
            parent_run_id=None,
        )
        self._save_run_state(run)
        return run

    def _session_memory_run_id(self, session_id: str) -> str:
        """Return a stable session memory run id for a durable `session_id`.

        This run is internal and is used only as the owner for `scope="session"` span indices.
        """
        sid = str(session_id or "").strip()
        if not sid:
            raise ValueError("session_id is required")
        if _SAFE_RUN_ID_PATTERN.match(sid):
            rid = f"{_DEFAULT_SESSION_MEMORY_RUN_PREFIX}{sid}"
            if _SAFE_RUN_ID_PATTERN.match(rid):
                return rid
        digest = hashlib.sha256(sid.encode("utf-8")).hexdigest()[:32]
        return f"{_DEFAULT_SESSION_MEMORY_RUN_PREFIX}sha_{digest}"

    def _ensure_session_memory_run(self, session_id: str) -> RunState:
        """Load or create the session memory run used as the owner for `scope=\"session\"` spans."""
        rid = self._session_memory_run_id(session_id)
        existing = self._run_store.load(rid)
        if existing is not None:
            return existing

        run = RunState(
            run_id=rid,
            workflow_id="__session_memory__",
            status=RunStatus.COMPLETED,
            current_node="done",
            vars={
                "context": {"task": "", "messages": []},
                "scratchpad": {},
                "_runtime": {"memory_spans": []},
                "_temp": {},
                "_limits": {},
            },
            waiting=None,
            output={"messages": []},
            error=None,
            created_at=utc_now_iso(),
            updated_at=utc_now_iso(),
            actor_id=None,
            session_id=str(session_id or "").strip() or None,
            parent_run_id=None,
        )
        self._save_run_state(run)
        return run

    def _resolve_run_tree_root_run(self, run: RunState) -> RunState:
        """Resolve the root run of the current run-tree (walk `parent_run_id`).

        This is used as a backward-compatible fallback for legacy runs without `session_id`.
        """
        cur = run
        seen: set[str] = set()
        while True:
            parent_id = getattr(cur, "parent_run_id", None)
            if not isinstance(parent_id, str) or not parent_id.strip():
                return cur
            pid = parent_id.strip()
            if pid in seen:
                # Defensive: break cycles.
                return cur
            seen.add(pid)
            parent = self._run_store.load(pid)
            if parent is None:
                return cur
            cur = parent

    def _resolve_scope_owner_run(self, base_run: RunState, *, scope: str) -> RunState:
        s = str(scope or "").strip().lower() or "run"
        if s == "run":
            return base_run
        if s == "session":
            sid = getattr(base_run, "session_id", None)
            if isinstance(sid, str) and sid.strip():
                return self._ensure_session_memory_run(sid.strip())
            return self._resolve_run_tree_root_run(base_run)
        if s == "global":
            return self._ensure_global_memory_run()
        raise ValueError(f"Unknown memory scope: {scope}")

    def _append_completion_record(
        self, run: RunState, *, node_id: str, result: Dict[str, Any]
    ) -> None:
        """Append the run-level TERMINAL record - BEFORE the commit-point
        save, per the crash-ordering invariant (docs/architecture.md,
        backlog 0045).

        Idempotency-keyed (`system:completion:<node_id>`): a crash after
        this append but before the save replays into the same completion,
        finds the existing record, and skips the duplicate - the harness's
        terminal-record-exactly-once assertion. Append failures are LOUD
        (health counter + warning): replay/streaming clients depend on the
        terminal record to stop following, so losing it silently is the
        busy-poller class."""
        key = f"system:completion:{node_id}"
        try:
            if self._find_prior_completed_result(run.run_id, key) is not None:
                return
        except Exception:  # noqa: BLE001 - a failed probe never blocks completion
            pass
        try:
            rec = StepRecord.start(run=run, node_id=node_id, effect=None, idempotency_key=key)
            rec.status = StepStatus.COMPLETED
            rec.result = result
            rec.ended_at = utc_now_iso()
            self._ledger_store.append(rec)
        except Exception as e:  # noqa: BLE001 - loud, never silent (invariant rule 3)
            try:
                self._health.record_error("terminal_append", f"{type(e).__name__}: {e}")
            except Exception:  # noqa: BLE001
                pass
            logger.warning(
                "terminal completion record append FAILED for run %s node %s: %s "
                "(replay clients may not observe termination until the next status probe)",
                run.run_id, node_id, e,
            )

    def _find_prior_completed_result(
        self, run_id: str, idempotency_key: str
    ) -> Optional[Dict[str, Any]]:
        """Find a prior completed result for an idempotency key.

        Routed through the ledger store's `find_completed_result` (backlog
        0047): SQLite serves a point query on the idempotency index, JSONL a
        write-through cache + bounded backward tail read — this probe runs
        before EVERY effect step, and the previous full-ledger parse was the
        measured scale cliff (O(ledger) per step, quadratic per run).

        Correctness unchanged: keys are issuance-scoped (`_runtime.
        effect_seq`), so a prior COMPLETED record for the current issuance
        can only live at the ledger tail (crash-replay = effect completed,
        the save after it did not land). Duck-typed host stores without the
        method keep the historical inline scan.
        """
        finder = getattr(self._ledger_store, "find_completed_result", None)
        if callable(finder):
            result = finder(run_id, idempotency_key)
        else:
            result = None
            records = self._ledger_store.list(run_id)  # #FALLBACK: store predates 0047
            for record in records:
                if record.get("idempotency_key") == idempotency_key:
                    if record.get("status") == StepStatus.COMPLETED.value:
                        result = record.get("result")
                        break
        # Rehydrate `$slim` markers (0067-M): terminal records drop bytes the
        # STARTED record already holds, so a crash-replayed result must be
        # rebuilt before it flows into vars — otherwise the replayed run
        # diverges from the live path. TARGETED to the two metadata paths
        # the runtime itself dedups (adversary P2-2: a tool result echoing a
        # slimmed record carries marker-shaped DATA, and a whole-tree
        # resolve would corrupt the echo — replayed vars must stay
        # byte-identical, markers-as-data included). Hit-path only
        # (crash-replay), so the full list() here is rare by construction.
        if result is not None and result_metadata_has_markers(result):
            try:
                index = build_started_payload_index(self._ledger_store.list(run_id))
                result = resolve_result_metadata_markers(result, index)
            except Exception:  # pragma: no cover - resolution must not block replay
                logger.warning(
                    "#FALLBACK: slim-marker rehydration failed for run %s; reusing slimmed result",
                    run_id,
                    exc_info=True,
                )
        return result

    def _execute_effect_with_retry(
        self,
        *,
        run: RunState,
        node_id: str,
        effect: Effect,
        idempotency_key: str,
        default_next_node: Optional[str],
    ) -> EffectOutcome:
        """Execute an effect with retry logic.
        
        Retries according to the effect policy. Records each attempt
        in the ledger with attempt number and idempotency key.
        """
        import time

        max_attempts = self._effect_policy.max_attempts(effect)
        last_error: Optional[str] = None
        last_details: Optional[Dict[str, Any]] = None
        self._health.increment("effect_steps_total")
        try:
            # Run-object flag for the tick wrapper's vars-size gauge gate
            # (thread-correct where a global counter compare is not).
            setattr(run, "_effect_executed_this_tick", True)
        except Exception:  # pragma: no cover
            pass

        for attempt in range(1, max_attempts + 1):
            if attempt > 1:
                # A cancel that arrived during the retry backoff: never start
                # another attempt of a cancelled run's effect.
                pending_cancel = run_cancel_requested(run.run_id)
                if pending_cancel is not None:
                    return EffectOutcome.cancelled(
                        {
                            "cancelled_by": pending_cancel.get("cancelled_by"),
                            "reason": "run was cancelled during the retry backoff",
                            "attempt": attempt,
                            "last_error": last_error,
                        }
                    )
                self._health.increment("effect_retries_total")
            # Record attempt start
            rec = StepRecord.start(
                run=run,
                node_id=node_id,
                effect=effect,
                attempt=attempt,
                idempotency_key=idempotency_key,
            )
            effect_for_attempt = _effect_with_invocation_trace(
                effect,
                step_id=rec.step_id,
                idempotency_key=idempotency_key,
                attempt=attempt,
            )
            if effect_for_attempt is not effect:
                rec.effect = _step_record_effect_payload(effect_for_attempt)
            # Byte anchor for terminal slimming (0067-M): digested at the
            # exact moment STARTED persists, so a marker is only ever minted
            # for bytes the STARTED record provably holds.
            try:
                started_digests = capture_started_payload_digests(rec.effect)
            except Exception:  # pragma: no cover - capture must never block execution
                started_digests = None
            started_seq = self._ledger_store.append(rec)
            # The handler's own ledger row (ADR 0011): `(run_id, seq)` of this
            # attempt's STARTED record, published out of band like the
            # progress callback. `seq` is what the store reported, never a
            # guess (None when the backend does not know it).
            step_ctx = StepContext(
                run_id=str(run.run_id),
                step_id=str(rec.step_id),
                seq=coerce_ledger_seq(started_seq),
                node_id=str(node_id),
                attempt=int(attempt),
                effect_type=str(getattr(effect.type, "value", effect.type)),
                digest=record_digest(rec),
            )
            # Out of band, never in the payload (core.progress_channel): the
            # handler reads it from the context, the effect it receives stays
            # JSON.
            progress_callback = self._runtime_progress_callback(
                effect_for_attempt,
                run=run,
                node_id=node_id,
                step_id=rec.step_id,
                idempotency_key=idempotency_key,
                attempt=attempt,
            )
            # Live token deltas ride the same out-of-band channel (None unless
            # the run asked for streaming and a host is listening).
            delta_emitter = self._runtime_delta_callback(
                effect_for_attempt,
                run=run,
                node_id=node_id,
                step_id=rec.step_id,
            )

            # IN-FLIGHT REGISTRATION (core.effect_cancellation): the cancel event
            # travels beside the effect like the progress callback, and the
            # process-wide registry is how `cancel_run` (on ANY Runtime object in
            # this process — hosts build a fresh one per command) reaches it.
            inflight = InflightEffect(
                run_id=run.run_id,
                parent_run_id=getattr(run, "parent_run_id", None),
                node_id=str(node_id),
                step_id=str(rec.step_id),
                effect_type=str(getattr(effect.type, "value", effect.type)),
                attempt=attempt,
            )
            try:
                _payload = effect_for_attempt.payload if isinstance(effect_for_attempt.payload, dict) else {}
                inflight.provider = _payload.get("provider") if isinstance(_payload.get("provider"), str) else None
                inflight.model = _payload.get("model") if isinstance(_payload.get("model"), str) else None
            except Exception:  # pragma: no cover - attribution must never block execution
                pass

            # Execute the effect (catch exceptions as failures)
            def _invoke_registered() -> EffectOutcome:
                with effect_inflight_scope(inflight):
                    # Race close: a cancel requested between the tick's control probe
                    # and this registration makes the entry born-cancelled (the
                    # registry remembers cancelled runs) — the handler never starts.
                    if inflight.cancelled:
                        return EffectOutcome.failed("cancelled before the effect started", retryable=False)
                    try:
                        with effect_progress_callback(progress_callback), effect_delta_callback(
                            delta_emitter
                        ), effect_step_context(step_ctx):
                            return self._execute_effect(run, effect_for_attempt, default_next_node)
                    except Exception as e:
                        return EffectOutcome.failed(f"Effect handler raised exception: {e}")

            # One `llm.delta_end` per attempt that offered live deltas, AFTER
            # the attempt's terminal record is in the ledger (a client that
            # swaps the live bubble for the durable answer never sees a gap),
            # and on every exit path, exceptions included.
            delta_end_reason = "failed"
            delta_end_detail: Optional[str] = None
            try:
                try:
                    outcome = _invoke_registered()
                except EffectInterrupted:
                    # The HOST stopped on purpose while this effect was in flight
                    # (core.effect_cancellation.EffectInterrupted): not a failure of the
                    # effect. No terminal record, no retry consumed: the ledger tail stays
                    # STARTED and the next tick re-sends it (the crash-replay path).
                    delta_end_reason, delta_end_detail = "cancelled", "interrupted"
                    logger.info(
                        f"effect interrupted by a host stop: run={run.run_id} node={node_id} "
                        f"step={rec.step_id}; it is sent again when the host is back"
                    )
                    raise
                except EffectKilled:
                    # HARD STOP (core.effect_cancellation.kill_inflight_effect): the
                    # host injected this into our thread because the effect did not
                    # stop on its cancel event; it unwound the provider through every
                    # `finally`/`with` on the way here. Aimed at THIS attempt when it
                    # carries a `killed_by`. Otherwise it was meant for an effect that
                    # finished a moment before the injection landed on this thread:
                    # this attempt was interrupted by mistake and is re-invoked once,
                    # outside the effect policy's attempt budget.
                    if inflight.killed_by is None:
                        logger.warning(
                            f"effect interrupted by a kill aimed at an effect that had already finished: "
                            f"run={run.run_id} node={node_id} step={rec.step_id} — re-invoking the attempt"
                        )
                        # The interrupted invocation's live text is not the
                        # answer: close it as cancelled, and give the re-invoke
                        # its own call id, so a live view never shows a partial
                        # first answer followed by the full second one.
                        if delta_emitter is not None:
                            try:
                                delta_emitter.end("cancelled", detail="reinvoked")
                            except Exception:  # pragma: no cover - live preview must never break execution
                                logger.warning("live delta_end failed for step %s", rec.step_id, exc_info=True)
                            delta_emitter = self._runtime_delta_callback(
                                effect_for_attempt,
                                run=run,
                                node_id=node_id,
                                step_id=f"{rec.step_id}:reinvoke",
                            )
                        try:
                            outcome = _invoke_registered()
                        except EffectKilled:
                            outcome = EffectOutcome.failed(
                                f"inference killed by {inflight.killed_by or 'an unattributed kill'}", retryable=False
                            )
                    else:
                        outcome = EffectOutcome.failed(
                            f"inference killed by {inflight.killed_by}: the effect did not stop on its cancel event",
                            retryable=False,
                        )

                # Every live text of this attempt goes out BEFORE its durable
                # record: flush the batch now and refuse late fragments (a
                # provider thread or the 40 ms timer), so no delta ever
                # follows the final answer. `delta_end` still comes after.
                if delta_emitter is not None:
                    delta_emitter.seal()
                if outcome.status != "completed" and (inflight.cancelled or outcome.status == "cancelled"):
                    # Whatever the provider raised on its way out (a typed cancel, a
                    # closed stream, a native `cancelled` code), an attempt whose
                    # cancel event was set is a CANCELLED attempt: recorded as such,
                    # never retried, never reported as a failure of the effect.
                    # (A handler that COMPLETED despite a late cancel keeps its
                    # true status; the tick loop still discards it for a cancelled run.)
                    outcome = self._cancelled_outcome(inflight, outcome)
                    rec.finish_cancelled(outcome.result)
                    delta_end_reason = "cancelled"
                    self._ledger_store.append(rec)
                    self._health.increment("effect_cancellations_total")
                    logger.info(
                        f"effect cancelled mid-execution: run={run.run_id} node={node_id} "
                        f"step={rec.step_id} type={inflight.effect_type} "
                        f"cancelled_by={(outcome.result or {}).get('cancelled_by')} "
                        f"stopped_after_cancel_s={(outcome.result or {}).get('stopped_after_cancel_s')}"
                    )
                    return outcome

                if outcome.status == "completed":
                    delta_end_reason = "completed"
                    rec.finish_success(outcome.result)
                    _slim_terminal_record(rec, started_digests=started_digests)
                    self._ledger_store.append(rec)
                    return outcome

                if outcome.status == "waiting":
                    delta_end_reason = "completed"
                    rec.finish_waiting(outcome.wait)
                    _slim_terminal_record(rec, started_digests=started_digests)
                    self._ledger_store.append(rec)
                    self._health.increment("waits_entered_total")
                    return outcome

                # Failed - record and maybe retry
                last_error = outcome.error or "unknown error"
                last_details = getattr(outcome, "error_details", None)
                rec.finish_failure(last_error, details=last_details)
                _slim_terminal_record(rec, started_digests=started_digests)
                self._ledger_store.append(rec)
            finally:
                if delta_emitter is not None:
                    try:
                        if delta_end_reason == "failed" and inflight.cancelled:
                            delta_end_reason = "cancelled"
                        delta_emitter.end(delta_end_reason, detail=delta_end_detail)
                    except Exception:  # pragma: no cover - live preview must never break execution
                        logger.warning("live delta_end failed for step %s", rec.step_id, exc_info=True)

            # Deterministic client errors (invalid request/auth/model-not-found) fail the same
            # way every time; retrying them only adds latency and cost before the same failure.
            if getattr(outcome, "retryable", True) is False:
                self._health.increment("effect_failures_total")
                self._health.record_error("effect", str(last_error or "unknown error"))
                return EffectOutcome.failed(last_error, retryable=False, error_details=last_details)

            if attempt < max_attempts:
                # Wait before retry
                backoff = self._effect_policy.backoff_seconds(
                    effect=effect, attempt=attempt
                )
                if backoff > 0:
                    time.sleep(backoff)

        # All attempts exhausted
        self._health.increment("effect_failures_total")
        self._health.record_error("effect", str(last_error or "unknown error"))
        return EffectOutcome.failed(
            f"Effect failed after {max_attempts} attempts: {last_error}", error_details=last_details
        )

    @staticmethod
    def _cancelled_outcome(inflight: InflightEffect, outcome: EffectOutcome) -> EffectOutcome:
        """The JSON attribution of an attempt stopped by a cancel (ledger + outcome)."""

        import time as _time

        now = _time.monotonic()
        details: Dict[str, Any] = {}
        if isinstance(outcome.result, dict) and outcome.status == "cancelled":
            details.update(outcome.result)
        details.setdefault("cancelled_by", inflight.cancelled_by or "unknown")
        details.setdefault("reason", inflight.cancel_reason)
        details["effect_type"] = inflight.effect_type
        details["provider"] = inflight.provider
        details["model"] = inflight.model
        details["effect_elapsed_s"] = round(max(0.0, now - inflight.started_monotonic), 3)
        if inflight.cancel_requested_at is not None:
            details["cancel_requested_at"] = inflight.cancel_requested_at
        if inflight.cancel_requested_monotonic is not None:
            # The soft-stop latency: cancel requested -> handler returned.
            details["stopped_after_cancel_s"] = round(max(0.0, now - inflight.cancel_requested_monotonic), 3)
        if inflight.killed_by is not None:
            # The hard stop: the effect ignored its cancel event and was
            # unwound in process by the host (never a process kill).
            details["killed_by"] = inflight.killed_by
            details["killed_at"] = inflight.killed_at
            if inflight.kill_requested_monotonic is not None:
                details["stopped_after_kill_s"] = round(max(0.0, now - inflight.kill_requested_monotonic), 3)
        if outcome.status == "failed" and outcome.error:
            # What the provider raised on its way out, kept for diagnosis only.
            details["stop_error"] = str(outcome.error)
        details.pop("cancelled", None)
        return EffectOutcome.cancelled(details)

    def _execute_effect(self, run: RunState, effect: Effect, default_next_node: Optional[str]) -> EffectOutcome:
        if effect.type not in self._handlers:
            return EffectOutcome.failed(f"No effect handler registered for {effect.type.value}")
        handler = self._handlers[effect.type]

        # Backward compatibility: allow older handlers with signature (run, effect).
        # New handlers can accept (run, effect, default_next_node) to implement
        # correct resume semantics for waiting effects without duplicating payload fields.
        try:
            sig = inspect.signature(handler)
        except (TypeError, ValueError):
            sig = None

        if sig is not None:
            params = list(sig.parameters.values())
            has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
            if has_varargs or len(params) >= 3:
                return handler(run, effect, default_next_node)
            return handler(run, effect)

        # If signature inspection fails, fall back to attempting the new call form,
        # then the legacy form (only for arity-mismatch TypeError).
        try:
            return handler(run, effect, default_next_node)
        except TypeError as e:
            msg = str(e)
            if "positional" in msg and "argument" in msg and ("given" in msg or "required" in msg):
                return handler(run, effect)
            raise

    def _apply_resume_payload(self, run: RunState, *, payload: Dict[str, Any], override_node: Optional[str]) -> None:
        run.status = RunStatus.RUNNING
        run.waiting = None
        if override_node:
            run.current_node = override_node

    # Built-in wait handlers ------------------------------------------------

    def _handle_wait_event(self, run: RunState, effect: Effect, default_next_node: Optional[str]) -> EffectOutcome:
        wait_key = effect.payload.get("wait_key")
        if not wait_key:
            # Allow structured payloads (scope/name) so hosts can compute stable keys.
            scope = effect.payload.get("scope", "session")
            name = effect.payload.get("name") or effect.payload.get("event_name")
            if not isinstance(name, str) or not name.strip():
                return EffectOutcome.failed("wait_event requires payload.wait_key or payload.name")

            session_id = effect.payload.get("session_id") or run.session_id or run.run_id
            try:
                wait_key = build_event_wait_key(
                    scope=str(scope or "session"),
                    name=str(name),
                    session_id=str(session_id) if session_id is not None else None,
                    workflow_id=run.workflow_id,
                    run_id=run.run_id,
                )
            except Exception as e:
                return EffectOutcome.failed(f"wait_event invalid payload: {e}")
        resume_to = effect.payload.get("resume_to_node") or default_next_node
        # Optional UX metadata for hosts:
        # - "prompt"/"choices"/"allow_free_text" enable durable human-in-the-loop
        #   waits using EVENT as the wakeup mechanism (useful for thin clients).
        prompt: Optional[str] = None
        try:
            p = effect.payload.get("prompt")
            if isinstance(p, str) and p.strip():
                prompt = p
        except Exception:
            prompt = None

        choices: Optional[List[str]] = None
        try:
            raw_choices = effect.payload.get("choices")
            if isinstance(raw_choices, list):
                normalized: List[str] = []
                for c in raw_choices:
                    if isinstance(c, str) and c.strip():
                        normalized.append(c.strip())
                choices = normalized
        except Exception:
            choices = None

        allow_free_text = True
        try:
            aft = effect.payload.get("allow_free_text")
            if aft is None:
                aft = effect.payload.get("allowFreeText")
            if aft is not None:
                allow_free_text = bool(aft)
        except Exception:
            allow_free_text = True

        details = None
        try:
            d = effect.payload.get("details")
            if isinstance(d, dict):
                details = dict(d)
        except Exception:
            details = None

        # Optional DEADLINE beside the event key (frozen seam spec D3, thread
        # 0013: a visit parked on the visitor's next message times out into
        # its close path instead of needing a reaper daemon). Semantics: the
        # event resume wins any time before the deadline; once `until`
        # passes, the tick/scheduler due-scan resumes the run with
        # {"timed_out": true} in result_key. Normalized to aware-UTC at this
        # single write boundary — due-ness is a lexicographic ISO string
        # comparison everywhere (the WAIT_UNTIL invariant).
        until_utc: Optional[str] = None
        raw_until = effect.payload.get("until")
        if raw_until:
            until_utc = normalize_utc_iso(raw_until)
            if until_utc is None:
                return EffectOutcome.failed(
                    f"wait_event payload.until is not a valid ISO timestamp: {raw_until!r}"
                )

        wait = WaitState(
            reason=WaitReason.EVENT,
            wait_key=str(wait_key),
            until=until_utc,
            resume_to_node=resume_to,
            result_key=effect.result_key,
            prompt=prompt,
            choices=choices,
            allow_free_text=allow_free_text,
            details=details,
        )
        return EffectOutcome.waiting(wait)

    def _list_event_waiters(self, wait_keys: list[str]) -> tuple[list[RunState], bool]:
        """(candidate waiters, used_index) for an emit.

        Prefers the store's O(waiters) lookup (EventWaiterQueryableRunStore)
        and falls back to the O(store) scan for any store that does not serve
        it — including a decorator that declares the method but wraps an inner
        store without it (OffloadingRunStore raises NotImplementedError there,
        by design: an explicit passthrough, never a silent one).
        """
        lookup = getattr(self._run_store, "list_event_waiters", None)
        if callable(lookup):
            try:
                return list(lookup(wait_keys=list(wait_keys), limit=10_000) or []), True
            except (NotImplementedError, AttributeError, TypeError) as e:
                logger.debug(f"emit_event: store cannot serve list_event_waiters ({e}); scanning")
        return (
            list(
                self._run_store.list_runs(
                    status=RunStatus.WAITING,
                    wait_reason=WaitReason.EVENT,
                    limit=10_000,
                )
                or []
            ),
            False,
        )

    def _event_listener_names_in_session(self, prefix: str) -> list[str]:
        """`available_listeners_in_session` under an indexed lookup.

        Same output the scan produced as a side effect (up to 15 event names
        parked in this session, paused runs excluded, newest first) — computed
        only when an emit found no listener and is about to say so.
        """
        lookup = getattr(self._run_store, "list_event_waiters_by_prefix", None)
        if not callable(lookup):
            return []
        try:
            runs = list(lookup(prefix=prefix, limit=64) or [])
        except (NotImplementedError, AttributeError, TypeError):
            return []
        names: list[str] = []
        for r in runs:
            if _is_paused_run_vars(getattr(r, "vars", None)):
                continue
            w = getattr(r, "waiting", None)
            wk = getattr(w, "wait_key", None) if w is not None else None
            if not isinstance(wk, str) or not wk.startswith(prefix):
                continue
            suffix = wk[len(prefix) :]
            if suffix and suffix not in names and len(names) < 15:
                names.append(suffix)
        return names

    def _handle_publish_event(self, run: RunState, effect: Effect, default_next_node: Optional[str]) -> EffectOutcome:
        """Handle PUBLISH_EVENT ("Publish to channel"; see `core/publish.py`)."""
        from .publish import PublishError, strip_visual_envelope, validate_publish

        handler = self._publish_event_handler
        if handler is None:
            return EffectOutcome.failed("publish_event is not available on this host (no publish_event handler is registered)", retryable=False)
        try:
            payload = validate_publish(strip_visual_envelope(effect.payload or {}))
        except PublishError as exc:
            return EffectOutcome.failed(f"invalid publish request: {exc}", retryable=False)
        try:
            step_id = str(self._effect_policy.idempotency_key(run=run, node_id=run.current_node, effect=effect))
        except Exception:
            step_id = f"{run.current_node}"
        try:
            published = handler(run, payload, step_id)
        except ValueError as exc:  # the host refused the payload: a sentence
            return EffectOutcome.failed(f"the event was refused: {exc}", retryable=False)
        if not isinstance(published, dict) or not published.get("event_id"):
            return EffectOutcome.failed("the host's publish_event handler returned no event_id", retryable=False)
        return EffectOutcome.completed(result={
            "event_id": str(published["event_id"]),
            "sequence": published.get("sequence"),
            "alerted": bool(published.get("alerted")),
        })

    def _handle_schedule_run(self, run: RunState, effect: Effect, default_next_node: Optional[str]) -> EffectOutcome:
        """Handle SCHEDULE_RUN (framework backlog 1045): plan a wake, let the host create it.

        Payload: `{at | after_s | on: {source_id, source_version?, connection_id?, config?},
        task | note, tools?, session_id? (the caller's), mode: same_session | independent,
        title?}`; an agent builtin adds `tool_name` / `call_id` and gets a tool-style result.
        Result: `{automation_id, session_id, mode, kind, at | on, allowed_tools, dropped_tools}`.
        The plan's `request_id` derives from the effect's idempotency key, so a replayed effect
        re-finds the same automation instead of creating a second one.
        """
        import hashlib

        from ..automations.wakes import ScheduleRunError, plan_schedule_run

        payload = dict(effect.payload or {})
        tool_name = payload.get("tool_name")
        call_id = str(payload.get("call_id") or "schedule_run")

        def fail(message: str) -> EffectOutcome:
            if tool_name:
                return EffectOutcome.completed(result={"mode": "executed", "results": [
                    {"call_id": call_id, "name": str(tool_name), "success": False, "output": None, "error": message}]})
            return EffectOutcome.failed(message, retryable=False)

        handler = self._schedule_run_handler
        if handler is None:
            return fail("schedule_run is not available on this host (no schedule_run handler is registered)")
        try:
            key = self._effect_policy.idempotency_key(run=run, node_id=run.current_node, effect=effect)
        except Exception:
            key = f"{run.run_id}:{run.current_node}"
        request_id = "wake:" + hashlib.sha256(f"{run.run_id}\n{key}".encode("utf-8")).hexdigest()[:32]
        now = datetime.now(timezone.utc).isoformat()
        try:
            plan = plan_schedule_run(run, payload, now=now, run_store=self._run_store, request_id=request_id)
        except ScheduleRunError as exc:
            return fail(str(exc))
        try:
            created = handler(run, plan)
        except Exception as exc:  # noqa: BLE001 - the host's refusal is the tool's error
            return fail(f"the wake could not be created: {exc}")
        automation_id = (created or {}).get("automation_id") if isinstance(created, dict) else None
        if not automation_id:
            return fail("the host's schedule_run handler returned no automation_id")
        out: Dict[str, Any] = {
            "automation_id": str(automation_id),
            "session_id": plan.get("session_id"),
            "mode": plan["mode"],
            "kind": plan["kind"],
            "notify": bool(plan.get("notify")),
            **plan["when"],
            "allowed_tools": list(plan["allowed_tools"]),
            "dropped_tools": list(plan["dropped_tools"]),
        }
        if tool_name:
            return EffectOutcome.completed(result={"mode": "executed", "results": [
                {"call_id": call_id, "name": str(tool_name), "success": True, "output": out, "error": None}]})
        return EffectOutcome.completed(result=out)

    def _handle_emit_event(self, run: RunState, effect: Effect, default_next_node: Optional[str]) -> EffectOutcome:
        """Emit a durable event and resume matching WAIT_EVENT runs.

        Payload:
          - name: str (required)  event name
          - scope: str (optional, default "session")  "session" | "workflow" | "run" | "global"
          - session_id: str (optional)  target session id (for cross-workflow targeted delivery)
          - payload: dict (optional)  event payload delivered to listeners
          - max_steps: int (optional, default 100)  tick budget per resumed run

        Notes:
        - This is durable because it resumes WAIT_EVENT runs via Runtime.resume(), which
          checkpoints run state and appends ledger records for subsequent steps.
        - Delivery is best-effort and at-least-once; listeners should be idempotent if needed.
        """
        name = effect.payload.get("name") or effect.payload.get("event_name")
        if not isinstance(name, str) or not name.strip():
            return EffectOutcome.failed("emit_event requires payload.name")

        scope = effect.payload.get("scope", "session")
        target_session_id = effect.payload.get("session_id")
        payload = effect.payload.get("payload") or {}
        if not isinstance(payload, dict):
            payload = {"value": payload}

        # NOTE: we intentionally resume listeners with max_steps=0 (no execution).
        # Hosts (web backend, workers, schedulers) should drive RUNNING runs and
        # stream their StepRecords deterministically (better observability and UX).
        try:
            max_steps = int(effect.payload.get("max_steps", 0) or 0)
        except Exception:
            max_steps = 0
        if max_steps < 0:
            max_steps = 0

        # Determine target scope id (default: current session/run).
        session_id = target_session_id
        if session_id is None and str(scope or "session").strip().lower() == "session":
            session_id = run.session_id or run.run_id

        try:
            wait_key = build_event_wait_key(
                scope=str(scope or "session"),
                name=str(name),
                session_id=str(session_id) if session_id is not None else None,
                workflow_id=run.workflow_id,
                run_id=run.run_id,
            )
        except Exception as e:
            return EffectOutcome.failed(f"emit_event invalid payload: {e}")

        # Wildcard listeners ("*") receive all events within the same scope_id.
        wildcard_wait_key: Optional[str] = None
        try:
            wildcard_wait_key = build_event_wait_key(
                scope=str(scope or "session"),
                name="*",
                session_id=str(session_id) if session_id is not None else None,
                workflow_id=run.workflow_id,
                run_id=run.run_id,
            )
        except Exception:
            wildcard_wait_key = None

        if not isinstance(self._run_store, QueryableRunStore):
            return EffectOutcome.failed(
                "emit_event requires a QueryableRunStore to find waiting runs. "
                "Use InMemoryRunStore/JsonFileRunStore or provide a queryable store."
            )

        # Find all runs waiting for this event key. The whole-store scan is
        # the FALLBACK: it is O(store) (57ms at 9,326 run files, 0.17-0.25s on
        # the operator's 15GB one) and an agent chat turn emits twice, so a
        # store that can answer "who waits on this key" directly is asked
        # instead (mission B2). Same runs, same order — see
        # EventWaiterQueryableRunStore.
        event_keys = [wait_key]
        if wildcard_wait_key and wildcard_wait_key != wait_key:
            event_keys.append(wildcard_wait_key)
        candidates, indexed_lookup = self._list_event_waiters(event_keys)

        delivered_to: list[str] = []
        resumed: list[Dict[str, Any]] = []
        envelope = {
            "event_id": effect.payload.get("event_id") or None,
            "name": str(name),
            "scope": str(scope or "session"),
            "session_id": str(session_id) if session_id is not None else None,
            "payload": dict(payload),
            "emitted_at": utc_now_iso(),
            "emitter": {
                "run_id": run.run_id,
                "workflow_id": run.workflow_id,
                "node_id": run.current_node,
            },
        }

        available_in_session: list[str] = []
        prefix = f"evt:session:{session_id}:"

        # First pass: find matching runs and compute best-effort diagnostics without
        # requiring a workflow_registry. This allows UI-only EMIT_EVENT usage
        # (e.g. AbstractCode notifications) in deployments that do not use
        # WAIT_EVENT listeners.
        matched: list[tuple[RunState, Optional[str]]] = []
        for r in candidates:
            if _is_paused_run_vars(getattr(r, "vars", None)):
                continue
            w = getattr(r, "waiting", None)
            if w is None:
                continue
            wk = getattr(w, "wait_key", None)
            if not indexed_lookup and isinstance(wk, str) and wk.startswith(prefix):
                # Help users debug name mismatches (best-effort). Under an
                # indexed lookup `candidates` are key-matched already, so the
                # same diagnostic is gathered below — and ONLY when it is
                # about to be reported, never on the delivery path.
                suffix = wk[len(prefix) :]
                if suffix and suffix not in available_in_session and len(available_in_session) < 15:
                    available_in_session.append(suffix)
            if wk != wait_key and (wildcard_wait_key is None or wk != wildcard_wait_key):
                continue

            matched.append((r, wk if isinstance(wk, str) else None))

        # If there are no matching listeners, emitting is still a useful side effect
        # for hosts (ledger observability, UI events). In that case, do not require
        # a workflow_registry.
        if not matched:
            if indexed_lookup:
                available_in_session = self._event_listener_names_in_session(prefix)
            out0: Dict[str, Any] = {
                "wait_key": wait_key,
                "name": str(name),
                "scope": str(scope or "session"),
                "delivered": 0,
                "delivered_to": [],
                "resumed": [],
            }
            if available_in_session:
                out0["available_listeners_in_session"] = available_in_session
            return EffectOutcome.completed(out0)

        if self._workflow_registry is None:
            return EffectOutcome.failed(
                "emit_event requires a workflow_registry to resume target runs. "
                "Set it via Runtime(workflow_registry=...) or runtime.set_workflow_registry(...)."
            )

        for r, wk in matched:
            wf = self._workflow_registry.get(r.workflow_id)
            if wf is None:
                # Can't resume without the spec; skip but include diagnostic in result.
                resumed.append({"run_id": r.run_id, "status": "skipped", "error": "workflow_not_registered"})
                continue

            try:
                # Resume using the run's own wait_key (supports wildcard listeners).
                resume_key = wk if isinstance(wk, str) and wk else None
                new_state = self.resume(
                    workflow=wf,
                    run_id=r.run_id,
                    wait_key=resume_key,
                    payload=envelope,
                    max_steps=max_steps,
                )
                delivered_to.append(r.run_id)
                resumed.append({"run_id": r.run_id, "status": new_state.status.value})
            except Exception as e:
                resumed.append({"run_id": r.run_id, "status": "error", "error": str(e)})

        out: Dict[str, Any] = {
            "wait_key": wait_key,
            "name": str(name),
            "scope": str(scope or "session"),
            "delivered": len(delivered_to),
            "delivered_to": delivered_to,
            "resumed": resumed,
        }
        if not delivered_to and available_in_session:
            out["available_listeners_in_session"] = available_in_session
        return EffectOutcome.completed(out)

    def _handle_wait_until(self, run: RunState, effect: Effect, default_next_node: Optional[str]) -> EffectOutcome:
        until = effect.payload.get("until")
        if not until:
            return EffectOutcome.failed("wait_until requires payload.until (ISO timestamp)")

        # Normalize to aware-UTC at the single write boundary: due-ness is an
        # ISO *string* comparison here and in RunStore.list_due_wait_until, so
        # offset timestamps (e.g. +02:00) would silently mis-order otherwise.
        until_utc = normalize_utc_iso(until)
        if until_utc is None:
            return EffectOutcome.failed(f"wait_until payload.until is not a valid ISO timestamp: {until!r}")

        resume_to = effect.payload.get("resume_to_node") or default_next_node
        if utc_now_iso() >= until_utc:
            # immediate
            return EffectOutcome.completed({"until": until_utc, "ready": True})

        wait = WaitState(
            reason=WaitReason.UNTIL,
            until=until_utc,
            resume_to_node=resume_to,
            result_key=effect.result_key,
        )
        return EffectOutcome.waiting(wait)

    def _handle_ask_user(self, run: RunState, effect: Effect, default_next_node: Optional[str]) -> EffectOutcome:
        prompt = effect.payload.get("prompt")
        if not prompt:
            return EffectOutcome.failed("ask_user requires payload.prompt")

        resume_to = effect.payload.get("resume_to_node") or default_next_node
        wait_key = effect.payload.get("wait_key") or f"user:{run.run_id}:{run.current_node}"
        choices = effect.payload.get("choices")
        allow_free_text = bool(effect.payload.get("allow_free_text", True))

        question = None
        if effect.payload.get("question") is not None:
            ctx = current_step_context(run.run_id)
            issuance = self._effect_policy.idempotency_key(run=run, node_id=run.current_node, effect=effect) if ctx else None
            published_at = utc_now_iso()
            if issuance:
                # A crash after the WAITING row but before the run save must
                # preserve the published generation and its original deadline.
                for row in reversed(self._ledger_store.list(run.run_id)):
                    old_wait = ((row.get("result") or {}).get("wait") or {})
                    old = (old_wait.get("details") or {}).get("question") or {}
                    if old.get("id") == issuance:
                        published_at = old["published_at"]
                        break
            try:
                question = make_question(effect.payload["question"], published_at=published_at,
                                         issuance_id=issuance)
            except ValueError as exc:
                return EffectOutcome.failed(str(exc), retryable=False)
            wait_key = f"question:{question['id']}"

        wait = WaitState(
            reason=WaitReason.USER,
            wait_key=str(wait_key),
            until=question["deadline"] if question else None,
            details={"question": question} if question else None,
            resume_to_node=resume_to,
            result_key=effect.result_key,
            prompt=str(prompt),
            choices=list(choices) if isinstance(choices, list) else None,
            allow_free_text=allow_free_text,
        )
        return EffectOutcome.waiting(wait)

    def _handle_answer_user(
        self, run: RunState, effect: Effect, default_next_node: Optional[str]
    ) -> EffectOutcome:
        """Handle ANSWER_USER effect.

        This effect is intentionally non-blocking: it completes immediately and
        returns the message payload so the host UI can render it.
        """
        message = effect.payload.get("message")
        if message is None:
            # Backward/compat convenience aliases.
            message = effect.payload.get("text") or effect.payload.get("content")
        if message is None:
            return EffectOutcome.failed("answer_user requires payload.message")
        level_raw = effect.payload.get("level")
        level = str(level_raw).strip().lower() if isinstance(level_raw, str) else ""
        if level in {"warn"}:
            level = "warning"
        if level not in {"message", "warning", "error", "info"}:
            level = "message"
        if level == "info":
            level = "message"
        return EffectOutcome.completed({"message": str(message), "level": level})

    def _handle_start_subworkflow(
        self, run: RunState, effect: Effect, default_next_node: Optional[str]
    ) -> EffectOutcome:
        """Handle START_SUBWORKFLOW effect.

        Payload:
            workflow_id: str - ID of the subworkflow to start (required)
            vars: dict - Initial variables for the subworkflow (optional)
            resolve_vars: list[str] - top-level vars whose artifact refs are resolved for the
                child only (strict; optional)
            async: bool - If True, don't wait for completion (optional, default False)

        Sync mode (async=False):
            - Starts the subworkflow and runs it until completion or waiting
            - If subworkflow completes: returns its output
            - If subworkflow waits: parent also waits (WaitReason.SUBWORKFLOW)

        Async mode (async=True):
            - Starts the subworkflow and returns immediately
            - Returns {"sub_run_id": "..."} so parent can track it
        """
        payload0 = effect.payload if isinstance(effect.payload, dict) else {}
        wrap_as_tool_result = bool(payload0.get("wrap_as_tool_result", False))
        tool_name_raw = payload0.get("tool_name")
        if tool_name_raw is None:
            tool_name_raw = payload0.get("toolName")
        tool_name = str(tool_name_raw or "").strip()
        call_id_raw = payload0.get("call_id")
        if call_id_raw is None:
            call_id_raw = payload0.get("callId")
        call_id = str(call_id_raw or "").strip()

        def _tool_result(*, success: bool, output: Any, error: Optional[str]) -> Dict[str, Any]:
            name = tool_name or "start_subworkflow"
            cid = call_id or "subworkflow"
            return {
                "mode": "executed",
                "results": [
                    {
                        "call_id": cid,
                        "name": name,
                        "success": bool(success),
                        "output": output if success else None,
                        "error": None if success else str(error or "Subworkflow failed"),
                    }
                ],
            }

        def _tool_output_for_subworkflow(*, sub_run_id: str, output: Any) -> Dict[str, Any]:
            output = _resolve_artifact_backed_value(output, artifact_store=self._artifact_store)
            rendered = ""
            answer = ""
            report = ""
            if isinstance(output, dict):
                a = output.get("answer")
                if isinstance(a, str) and a.strip():
                    answer = a.strip()
                r = output.get("report")
                if isinstance(r, str) and r.strip():
                    report = r.strip()
            if not answer:
                if isinstance(output, str) and output.strip():
                    answer = output.strip()
                else:
                    try:
                        answer = json.dumps(output, ensure_ascii=False)
                    except Exception:
                        answer = str(output)
            rendered = answer
            out = {"rendered": rendered, "answer": answer, "sub_run_id": str(sub_run_id)}
            # Keep the tool observation bounded; the full child run can be inspected via run id if needed.
            if report and len(report) <= 4000:
                out["report"] = report
            return out

        workflow_id = effect.payload.get("workflow_id")
        if not workflow_id:
            if wrap_as_tool_result:
                return EffectOutcome.completed(_tool_result(success=False, output=None, error="start_subworkflow requires payload.workflow_id"))
            return EffectOutcome.failed("start_subworkflow requires payload.workflow_id")

        if self._workflow_registry is None:
            if wrap_as_tool_result:
                return EffectOutcome.completed(
                    _tool_result(
                        success=False,
                        output=None,
                        error=(
                            "start_subworkflow requires a workflow_registry. "
                            "Set it via Runtime(workflow_registry=...) or runtime.set_workflow_registry(...)"
                        ),
                    )
                )
            return EffectOutcome.failed(
                "start_subworkflow requires a workflow_registry. "
                "Set it via Runtime(workflow_registry=...) or runtime.set_workflow_registry(...)"
            )

        # Look up the subworkflow
        sub_workflow = self._workflow_registry.get(workflow_id)
        if sub_workflow is None:
            if wrap_as_tool_result:
                return EffectOutcome.completed(
                    _tool_result(success=False, output=None, error=f"Workflow '{workflow_id}' not found in registry")
                )
            return EffectOutcome.failed(
                f"Workflow '{workflow_id}' not found in registry",
                retryable=False,  # deterministic: the same lookup fails the same way
                error_details=start_failure_details(START_FAILURE_WORKFLOW_NOT_FOUND, workflow_id),
            )

        sub_vars_raw = effect.payload.get("vars")
        sub_vars: Dict[str, Any] = dict(sub_vars_raw) if isinstance(sub_vars_raw, dict) else {}
        if isinstance(sub_vars.get("_runtime"), dict):
            sub_vars["_runtime"] = dict(sub_vars["_runtime"])
        # `resolve_vars`: top-level vars whose artifact refs the CHILD receives resolved, so the
        # parent's effect record (ledger, node traces) carries refs only (the automation
        # controller's email occurrences: inbound bodies never enter the controller's records).
        # Strict: a missing artifact fails the start instead of running without its input.
        resolve_keys = effect.payload.get("resolve_vars")
        if isinstance(resolve_keys, list) and resolve_keys:
            from ..automations.attention import resolve_strict

            try:
                for _key in resolve_keys:
                    if isinstance(_key, str) and _key in sub_vars:
                        sub_vars[_key] = resolve_strict(sub_vars[_key], artifact_store=self._artifact_store)
            except Exception as exc:  # noqa: BLE001 - UnresolvableReference or a store failure
                msg = f"start_subworkflow could not resolve vars {sorted(k for k in resolve_keys if isinstance(k, str))}: {exc}"
                if wrap_as_tool_result:
                    return EffectOutcome.completed(_tool_result(success=False, output=None, error=msg))
                return EffectOutcome.failed(
                    msg, retryable=False, error_details=start_failure_details(START_FAILURE_INPUTS_UNRESOLVABLE, workflow_id)
                )

        # Inherit workspace policy into child runs by default.
        #
        # Why: in VisualFlow, agents/subflows run as START_SUBWORKFLOW runs. Tool execution inside the
        # child must respect the same workspace scope the user configured for the parent run.
        #
        # Policy: only inherit when the child did not explicitly override the keys.
        try:
            parent_vars = run.vars if isinstance(getattr(run, "vars", None), dict) else {}
            for k in ("workspace_root", "workspace_access_mode", "workspace_allowed_paths", "workspace_ignored_paths", "workspace_builtin_deny_prefixes", "workspace_builtin_allow"):
                if k in sub_vars:
                    continue
                v = parent_vars.get(k)
                if v is None:
                    continue
                if isinstance(v, str):
                    if not v.strip():
                        continue
                    sub_vars[k] = v
                    continue
                sub_vars[k] = v
            # Skills teaching crosses the subflow hop too (0087 adversary
            # P1-2, 2026-07-15: the block held exactly ONE composition level
            # — wrapping an Agent node in a subflow, the ordinary
            # modularization gesture, silently stripped it while provider/
            # model at least degrade with a #FALLBACK). Same setdefault
            # semantics as the workspace keys: an explicit child block wins.
            parent_rt = parent_vars.get("_runtime")
            skills_block = (parent_rt or {}).get("skills_block") if isinstance(parent_rt, dict) else None
            if isinstance(skills_block, str) and skills_block.strip():
                sub_rt = sub_vars.get("_runtime")
                if not isinstance(sub_rt, dict):
                    sub_rt = {}
                    sub_vars["_runtime"] = sub_rt
                sub_rt.setdefault("skills_block", skills_block)
            # Per-run TOOL POLICY crosses the hop too (coder-tui c4384 live
            # find, 2026-07-22 — the skills_block P1-2 class exactly): thin
            # clients send input_data._runtime.tool_policy on the ROOT run,
            # but bundle-hosted agents execute tool_calls in CHILD runs
            # whose fresh vars never carried it — so the run-policy
            # consumer (_execute_with_run_policy) found nothing and the
            # approval wait still round-tripped. Same setdefault semantics:
            # an explicit child policy wins.
            tool_policy = (parent_rt or {}).get("tool_policy") if isinstance(parent_rt, dict) else None
            if isinstance(tool_policy, dict) and tool_policy:
                sub_rt = sub_vars.get("_runtime")
                if not isinstance(sub_rt, dict):
                    sub_rt = {}
                    sub_vars["_runtime"] = sub_rt
                sub_rt.setdefault("tool_policy", dict(tool_policy))
            # UNTRUSTED INPUT crosses the hop with the PARENT winning (framework backlog 0992
            # re-gate): a run that reads text written by other people (an email-triggered
            # occurrence) hands its flag AND its tool policy to every child, over whatever the
            # child's own vars carry, so a flow- or model-shaped child policy can never widen
            # what the occurrence may run unasked.
            if isinstance(parent_rt, dict) and parent_rt.get("untrusted_input") is True:
                sub_rt = sub_vars.get("_runtime")
                if not isinstance(sub_rt, dict):
                    sub_rt = {}
                    sub_vars["_runtime"] = sub_rt
                sub_rt["untrusted_input"] = True
                if isinstance(tool_policy, dict):
                    sub_rt["tool_policy"] = copy.deepcopy(tool_policy)
                else:
                    sub_rt.pop("tool_policy", None)
            # operator_email crosses the hop too (gateway c4702, dm#246 -
            # the FOURTH rider of the skills_block P1-2 class, exactly as
            # c4388 predicted): bundle agents run send_email in CHILD runs,
            # so without this the recipient refiner sees no self-value and
            # the self-send auto-path is dead (deny-safe but feature-dead).
            # Same setdefault semantics; an explicit child value wins; the
            # value is a plain string, copied by assignment.
            operator_email = (parent_rt or {}).get("operator_email") if isinstance(parent_rt, dict) else None
            if isinstance(operator_email, str) and operator_email.strip():
                sub_rt = sub_vars.get("_runtime")
                if not isinstance(sub_rt, dict):
                    sub_rt = {}
                    sub_vars["_runtime"] = sub_rt
                sub_rt.setdefault("operator_email", operator_email)
            # Email binding + pre-authorised recipients cross the hop (framework
            # backlog 0992 WP2): bundle agents run send_email in CHILD runs.
            # Unlike the riders above, the PARENT's value WINS: these keys decide
            # which account a run acts for and whom it may mail without asking,
            # so a child's own vars (flow- or model-shaped) never override them.
            # A parent without the key leaves the child's value as it is (the
            # automation controller's occurrence vars carry the frozen binding).
            if isinstance(parent_rt, dict):
                from ..email.binding import EMAIL_ACCOUNT_KEY, EMAIL_ALLOWED_RECIPIENTS_KEY

                for _email_key in (EMAIL_ACCOUNT_KEY, EMAIL_ALLOWED_RECIPIENTS_KEY):
                    _email_val = parent_rt.get(_email_key)
                    if _email_val is None:
                        continue
                    sub_rt = sub_vars.get("_runtime")
                    if not isinstance(sub_rt, dict):
                        sub_rt = {}
                        sub_vars["_runtime"] = sub_rt
                    sub_rt[_email_key] = copy.deepcopy(_email_val)
            # prompt_cache posture crosses the hop too (BENCH-B 2026-08-03, the
            # FIFTH rider of the skills_block P1-2 class): `--no-prompt-cache`
            # serialized `_runtime.prompt_cache=false` on the ROOT run, but
            # llm_calls execute in child/grandchild runs whose fresh vars never
            # carried it — the effect handler read the EXECUTING run's vars,
            # found nothing, re-defaulted to enabled, and all 48 "nocache"
            # llm_calls derived session keys (hit_extend), silently invalidating
            # the A/B. Unlike every rider above, False is a MEANINGFUL value
            # here, so the gate is PRESENCE with the consumer's types (bool or
            # dict — exactly what _maybe_inject_prompt_cache_key reads), never
            # truthiness. Same setdefault semantics: an explicit child posture
            # wins. Dicts cross as a copy (child mutation must not rewrite the
            # parent's posture). Inheriting an enabled posture is behaviourally
            # identical to the old re-default, so cached runs are unchanged.
            prompt_cache = (parent_rt or {}).get("prompt_cache") if isinstance(parent_rt, dict) else None
            if isinstance(prompt_cache, (bool, dict)):
                sub_rt = sub_vars.get("_runtime")
                if not isinstance(sub_rt, dict):
                    sub_rt = {}
                    sub_vars["_runtime"] = sub_rt
                sub_rt.setdefault(
                    "prompt_cache",
                    dict(prompt_cache) if isinstance(prompt_cache, dict) else prompt_cache,
                )
            # reasoning `thinking` crosses the hop too (2026-08-03 handoff, the
            # SIXTH rider of the skills_block P1-2 class): thin clients set
            # `_runtime.thinking` on the ROOT run, but bundle agents do their
            # LLM work in subflow-spawned CHILD runs (and in react-wrapper
            # grandchildren, whose visual-Agent spawn inherits from the
            # EXECUTING run — so a stripped child propagates the loss another
            # level down). The per-call consumer
            # (abstractagent generation_params.runtime_llm_params) reads the
            # executing run's `_runtime.thinking`, found nothing, and every
            # child LLM call silently ran at the provider/relay default —
            # store witness 2026-08-03: roots medium, working children None,
            # five of eight bench arms with reasoning OFF while every layer
            # above reported medium. Like prompt_cache, False is a MEANINGFUL
            # value ("reasoning off" is a decision, not an absence), so the
            # gate is PRESENCE with the consumer's types (bool, or non-empty
            # str), never truthiness. Same setdefault semantics: an explicit
            # child value wins. Scalars cross by assignment; consumers
            # normalize and drop invalid levels (never this hop's job).
            thinking = (parent_rt or {}).get("thinking") if isinstance(parent_rt, dict) else None
            if isinstance(thinking, bool) or (isinstance(thinking, str) and thinking.strip()):
                sub_rt = sub_vars.get("_runtime")
                if not isinstance(sub_rt, dict):
                    sub_rt = {}
                    sub_vars["_runtime"] = sub_rt
                sub_rt.setdefault("thinking", thinking)
            # Execution policy follows the same run tree. None means inherit;
            # False is an explicit Off. Keep Core's bool/dict vocabulary intact
            # and do not share mutable controls between parent and child.
            speculation = (parent_rt or {}).get("speculation") if isinstance(parent_rt, dict) else None
            if speculation is not None:
                sub_rt = sub_vars.get("_runtime")
                if not isinstance(sub_rt, dict):
                    sub_rt = {}
                    sub_vars["_runtime"] = sub_rt
                if sub_rt.get("speculation") is None:
                    sub_rt["speculation"] = copy.deepcopy(speculation)
            # Live token streaming follows the run tree too: bundle agents do
            # their LLM work in CHILD runs, so a root-only `stream` would
            # stream nothing. Strict booleans only (True on, False explicit
            # off); an explicit child value wins.
            stream = (parent_rt or {}).get("stream") if isinstance(parent_rt, dict) else None
            if isinstance(stream, bool):
                sub_rt = sub_vars.get("_runtime")
                if not isinstance(sub_rt, dict):
                    sub_rt = {}
                    sub_vars["_runtime"] = sub_rt
                sub_rt.setdefault("stream", stream)
            conversation = (parent_rt or {}).get("conversation") if isinstance(parent_rt, dict) else None
            if isinstance(conversation, dict) and isinstance(conversation.get("enabled"), bool):
                sub_rt = sub_vars.setdefault("_runtime", {})
                sub_rt.setdefault("conversation", copy.deepcopy(conversation))
            # The iteration budget governs the whole run tree (operator
            # 2026-11-08: a requested 50 must reach the agent in a CHILD
            # flow). An explicit child `_limits.max_iterations` (a delegated
            # sub-agent's narrower budget) is kept. Otherwise a DECLARED
            # parent budget (request / host default) governs the child, over
            # a flat `max_iterations` a subflow pin passes (a workflow value;
            # review 2026-11-09 finding 2), and a seeded parent budget rides
            # only where the child names none, still marked as seeded.
            from .vars import MAX_ITERATIONS_DECLARED_KEY, declared_max_iterations

            parent_limits = run.vars.get("_limits")
            parent_max_iter = parent_limits.get("max_iterations") if isinstance(parent_limits, dict) else None
            parent_declared = declared_max_iterations(parent_limits)
            sub_limits_in = sub_vars.get("_limits")
            child_explicit = isinstance(sub_limits_in, dict) and sub_limits_in.get("max_iterations") is not None
            if not child_explicit and (
                parent_declared is not None or (parent_max_iter is not None and sub_vars.get("max_iterations") is None)
            ):
                sub_limits = dict(sub_limits_in) if isinstance(sub_limits_in, dict) else {}
                sub_limits["max_iterations"] = parent_declared if parent_declared is not None else parent_max_iter
                sub_limits[MAX_ITERATIONS_DECLARED_KEY] = parent_declared is not None
                sub_vars["_limits"] = sub_limits
        except Exception:
            pass
        # The host's built-in workspace protection is authoritative for the run
        # tree: a child may add deny prefixes, never remove one, and never widen
        # the allow list. Outside the best-effort block above, like the tool
        # ceiling below: a security rule must not be skipped on an exception.
        # Imported here: `abstractruntime.utils` pulls optional capability
        # stacks, which the package root must not import (install boundary).
        from ..utils.workspace_paths import merge_builtin_workspace_protection

        parent_ws_vars = run.vars if isinstance(getattr(run, "vars", None), dict) else {}
        sub_vars.update(merge_builtin_workspace_protection(parent_ws_vars, sub_vars))
        # A child may narrow, never widen, an explicit run tool grant. Keep
        # this security check outside the best-effort inheritance block above.
        sub_rt = sub_vars.get("_runtime")
        try:
            ceiling = resolve_tool_scope(
                run, run_store=self._run_store,
                local_scope=sub_rt if isinstance(sub_rt, dict) else None,
            )
        except ToolScopeError as exc:
            if wrap_as_tool_result:
                return EffectOutcome.completed(_tool_result(success=False, output=None, error=str(exc)))
            return EffectOutcome.failed(str(exc))
        if ceiling is not None:
            sub_rt = dict(sub_rt) if isinstance(sub_rt, dict) else {}
            sub_rt["allowed_tools"] = sorted(ceiling)
            sub_vars["_runtime"] = sub_rt
        is_async = bool(effect.payload.get("async", False))
        wait_for_completion = bool(effect.payload.get("wait", False))
        include_traces = bool(effect.payload.get("include_traces", False))
        resume_to = effect.payload.get("resume_to_node") or default_next_node

        # Optional override: allow the caller (e.g. VisualFlow compiler) to pass an explicit
        # session_id for the child run. When omitted, children inherit the parent's session.
        session_override = effect.payload.get("session_id")
        if session_override is None:
            session_override = effect.payload.get("sessionId")
        session_id: Optional[str]
        if isinstance(session_override, str) and session_override.strip():
            session_id = session_override.strip()
        else:
            session_id = getattr(run, "session_id", None)

        # Automation attribution crosses the hop (automations contract B): a
        # child of an occurrence (or of any descendant) is a DESCENDANT — never
        # an occurrence itself, so it is never a session turn — and a child of
        # a discussion carries the discussion provenance without the (large)
        # seed. Set by the runtime, not inheritable-by-choice: a child cannot
        # clear or rewrite it.
        parent_meta = parent_ws_vars.get("_meta") if isinstance(parent_ws_vars.get("_meta"), dict) else {}
        parent_occurrence = parent_meta.get("occurrence")
        parent_discussion = parent_meta.get("discussion")
        if isinstance(parent_occurrence, dict) or isinstance(parent_discussion, dict):
            child_meta = dict(sub_vars["_meta"]) if isinstance(sub_vars.get("_meta"), dict) else {}
            if isinstance(parent_occurrence, dict):
                child_meta["occurrence"] = {**parent_occurrence, "role": "descendant"}
            if isinstance(parent_discussion, dict):
                child_meta["discussion"] = {
                    k: v for k, v in parent_discussion.items() if k != "seed_messages"
                }
            sub_vars["_meta"] = child_meta

        # Explicit child id (automations contract C1): the child is created
        # through the store's create-if-absent. On a replay (the parent
        # crashed after the child was created but before its wait was saved)
        # the SAME child is found and loaded, never reseeded, and the wait is
        # reconstructed below exactly as on the first dispatch.
        explicit_child_id = effect.payload.get("run_id")
        if explicit_child_id is not None and not (isinstance(explicit_child_id, str) and explicit_child_id.strip()):
            return EffectOutcome.failed("start_subworkflow payload.run_id must be a non-empty string")

        # Start the subworkflow with parent tracking
        sub_run, sub_created = self._start_run(
            workflow=sub_workflow,
            vars=sub_vars,
            actor_id=run.actor_id,  # Inherit actor from parent
            session_id=session_id,
            parent_run_id=run.run_id,  # Track parent for hierarchy
            run_id=explicit_child_id.strip() if isinstance(explicit_child_id, str) else None,
        )
        sub_run_id = sub_run.run_id

        if (
            is_async
            and wait_for_completion
            and not sub_created
            and sub_run.status in (RunStatus.COMPLETED, RunStatus.FAILED, RunStatus.CANCELLED)
            and resume_to == default_next_node
        ):
            # The child finished before the parent's wait was ever saved (the
            # replay case): nobody will resume a wait for it, so deliver now
            # the outcome the host's parent resume would have delivered.
            child_out: Dict[str, Any] = (
                dict(sub_run.output) if isinstance(sub_run.output, dict) else {"result": sub_run.output}
            )
            if sub_run.status != RunStatus.COMPLETED:
                child_out.setdefault("success", False)
                if sub_run.status == RunStatus.CANCELLED:
                    child_out.setdefault("cancelled", True)
                if isinstance(sub_run.error, str) and sub_run.error.strip():
                    child_out.setdefault("error", sub_run.error.strip())
            if wrap_as_tool_result:
                ok = child_out.get("success") is not False
                return EffectOutcome.completed(
                    _tool_result(
                        success=ok,
                        output=_tool_output_for_subworkflow(sub_run_id=sub_run_id, output=child_out) if ok else None,
                        error=None if ok else str(child_out.get("error") or "Subworkflow failed"),
                    )
                )
            return EffectOutcome.completed({"sub_run_id": sub_run_id, "output": child_out})

        if is_async:
            # Async mode: start the child and return immediately.
            #
            # If `wait=True`, we *also* transition the parent into a durable WAITING state
            # so a host (e.g. AbstractFlow WebSocket runner loop) can:
            # - tick the child run incrementally (and stream node traces in real time)
            # - resume the parent once the child completes (by calling runtime.resume(...))
            #
            # Without `wait=True`, this remains fire-and-forget.
            if wait_for_completion:
                wait = WaitState(
                    reason=WaitReason.SUBWORKFLOW,
                    wait_key=f"subworkflow:{sub_run_id}",
                    resume_to_node=resume_to,
                    result_key=effect.result_key,
                    details={
                        "sub_run_id": sub_run_id,
                        "sub_workflow_id": workflow_id,
                        "async": True,
                        "include_traces": include_traces,
                    },
                )
                if wrap_as_tool_result:
                    if isinstance(wait.details, dict):
                        wait.details["wrap_as_tool_result"] = True
                        wait.details["tool_name"] = tool_name or "start_subworkflow"
                        wait.details["call_id"] = call_id or "subworkflow"
                return EffectOutcome.waiting(wait)

            # Fire-and-forget: caller is responsible for driving/observing the child.
            if wrap_as_tool_result:
                return EffectOutcome.completed(
                    _tool_result(
                        success=True,
                        output={"rendered": f"Started subworkflow {sub_run_id}", "sub_run_id": sub_run_id, "async": True},
                        error=None,
                    )
                )
            return EffectOutcome.completed({"sub_run_id": sub_run_id, "async": True})

        # Sync mode: run the subworkflow until completion or waiting
        try:
            sub_state = self.tick(workflow=sub_workflow, run_id=sub_run_id)
        except Exception as e:
            # Child raised an exception - propagate as failure
            return EffectOutcome.failed(f"Subworkflow '{workflow_id}' failed: {e}")

        if sub_state.status == RunStatus.COMPLETED:
            # Subworkflow completed - return its output
            if wrap_as_tool_result:
                return EffectOutcome.completed(
                    _tool_result(
                        success=True,
                        output=_tool_output_for_subworkflow(sub_run_id=sub_run_id, output=sub_state.output),
                        error=None,
                    )
                )
            result: Dict[str, Any] = {"sub_run_id": sub_run_id, "output": sub_state.output}
            if include_traces:
                result["node_traces"] = self.get_node_traces(sub_run_id)
            return EffectOutcome.completed(result)

        if sub_state.status == RunStatus.FAILED:
            # Subworkflow failed - propagate error
            if wrap_as_tool_result:
                return EffectOutcome.completed(
                    _tool_result(
                        success=False,
                        output=None,
                        error=f"Subworkflow '{workflow_id}' failed: {sub_state.error}",
                    )
                )
            return EffectOutcome.failed(f"Subworkflow '{workflow_id}' failed: {sub_state.error}")

        if sub_state.status == RunStatus.WAITING:
            # Subworkflow is waiting - parent must also wait
            wait = WaitState(
                reason=WaitReason.SUBWORKFLOW,
                wait_key=f"subworkflow:{sub_run_id}",
                resume_to_node=resume_to,
                result_key=effect.result_key,
                details={
                    "sub_run_id": sub_run_id,
                    "sub_workflow_id": workflow_id,
                    "include_traces": include_traces,
                    "sub_waiting": {
                        "reason": sub_state.waiting.reason.value if sub_state.waiting else None,
                        "wait_key": sub_state.waiting.wait_key if sub_state.waiting else None,
                    },
                },
            )
            if wrap_as_tool_result:
                if isinstance(wait.details, dict):
                    wait.details["wrap_as_tool_result"] = True
                    wait.details["tool_name"] = tool_name or "start_subworkflow"
                    wait.details["call_id"] = call_id or "subworkflow"
            return EffectOutcome.waiting(wait)

        if sub_state.status == RunStatus.CANCELLED:
            # A child stopped mid-tick (core.effect_cancellation). If THIS run's
            # own effect was cancelled too (a Stop on the root cancels the tree),
            # the parent step ends cancelled. A child cancelled ON ITS OWN must
            # not strand the parent: it gets the same stable shape the gateway
            # hands an async parent when its child ends cancelled
            # ({success: False, cancelled: True, error}) and proceeds.
            from .effect_cancellation import current_effect_cancel_event

            own = current_effect_cancel_event()
            if own is not None and own.is_set():
                return EffectOutcome.cancelled(
                    {"reason": f"subworkflow '{workflow_id}' cancelled", "sub_run_id": sub_run_id}
                )
            child_out: Dict[str, Any] = (
                dict(sub_state.output) if isinstance(sub_state.output, dict) else {"result": sub_state.output}
            )
            child_out.setdefault("success", False)
            child_out.setdefault("cancelled", True)
            if isinstance(sub_state.error, str) and sub_state.error.strip():
                child_out.setdefault("error", sub_state.error.strip())
            if wrap_as_tool_result:
                return EffectOutcome.completed(
                    _tool_result(
                        success=False,
                        output=None,
                        error=f"Subworkflow '{workflow_id}' was cancelled: {child_out.get('error') or 'Cancelled'}",
                    )
                )
            return EffectOutcome.completed({"sub_run_id": sub_run_id, "output": child_out})

        # Unexpected status
        return EffectOutcome.failed(f"Unexpected subworkflow status: {sub_state.status.value}")

    # Built-in memory handlers ---------------------------------------------

    def _handle_memory_query(self, run: RunState, effect: Effect, default_next_node: Optional[str]) -> EffectOutcome:
        """Handle MEMORY_QUERY.

        This effect supports provenance-first recall over archived memory spans stored in ArtifactStore.
        It is intentionally metadata-first and embedding-free (semantic retrieval belongs in AbstractMemory).

        Payload (all optional unless otherwise stated):
          - span_id: str | int | list[str|int]  (artifact_id or 1-based index into _runtime.memory_spans)
          - query: str                          (keyword substring match)
          - since: str                          (ISO8601, span intersection filter)
          - until: str                          (ISO8601, span intersection filter)
          - tags: dict[str, str|list[str]]      (span tag filter; values can be multi-valued)
          - tags_mode: "all"|"any"              (default "all"; AND/OR across tag keys)
          - authors: list[str]                  (alias: usernames; matches span.created_by case-insensitively)
          - locations: list[str]                (matches span.location case-insensitively)
          - limit_spans: int                    (default 5)
          - deep: bool                          (default True when query is set; scans archived messages)
          - deep_limit_spans: int               (default 50)
          - deep_limit_messages_per_span: int   (default 400)
          - connected: bool                     (include connected spans via time adjacency + shared tags)
          - neighbor_hops: int                  (default 1 when connected=True)
          - connect_by: list[str]               (default ["topic","person"])
          - max_messages: int                   (default 80; total messages rendered across all spans)
          - tool_name: str                      (default "recall_memory"; for formatting)
          - call_id: str                        (tool-call id passthrough)
        """
        from .vars import ensure_namespaces, parse_vars_path, resolve_vars_path

        ensure_namespaces(run.vars)
        runtime_ns = run.vars.get("_runtime")
        if not isinstance(runtime_ns, dict):
            runtime_ns = {}
            run.vars["_runtime"] = runtime_ns

        artifact_store = self._artifact_store
        if artifact_store is None:
            return EffectOutcome.failed(
                "MEMORY_QUERY requires an ArtifactStore; configure runtime.set_artifact_store(...)"
            )

        payload = dict(effect.payload or {})
        tool_name = str(payload.get("tool_name") or "recall_memory")
        call_id = str(payload.get("call_id") or "memory")

        # Recall effort policy (optional; no silent fallback).
        recall_level_raw = payload.get("recall_level")
        if recall_level_raw is None:
            recall_level_raw = payload.get("recallLevel")
        try:
            from ..memory.recall_levels import parse_recall_level, policy_for

            recall_level = parse_recall_level(recall_level_raw)
        except Exception as e:
            return EffectOutcome.failed(str(e))

        recall_warnings: list[str] = []
        recall_effort: dict[str, Any] = {}

        # Scope routing (run/session/global). Scope affects which run owns the span index queried.
        scope = str(payload.get("scope") or "run").strip().lower() or "run"
        if scope not in {"run", "session", "global", "all"}:
            return EffectOutcome.failed(f"Unknown memory_query scope: {scope}")

        # Return mode controls whether we include structured meta in the tool result.
        return_mode = str(payload.get("return") or payload.get("return_mode") or "rendered").strip().lower() or "rendered"
        if return_mode not in {"rendered", "meta", "both"}:
            return EffectOutcome.failed(f"Unknown memory_query return mode: {return_mode}")

        query = payload.get("query")
        query_text = str(query or "").strip()
        since = payload.get("since")
        until = payload.get("until")
        tags = payload.get("tags")
        tags_dict: Optional[Dict[str, Any]] = None
        if isinstance(tags, dict):
            # Accept str or list[str] values. Ignore reserved key "kind".
            out_tags: Dict[str, Any] = {}
            for k, v in tags.items():
                if not isinstance(k, str) or not k.strip():
                    continue
                if k == "kind":
                    continue
                if isinstance(v, str) and v.strip():
                    out_tags[k.strip()] = v.strip()
                elif isinstance(v, (list, tuple)):
                    vals = [str(x).strip() for x in v if isinstance(x, str) and str(x).strip()]
                    if vals:
                        out_tags[k.strip()] = vals
            tags_dict = out_tags or None

        tags_mode_raw = payload.get("tags_mode")
        if tags_mode_raw is None:
            tags_mode_raw = payload.get("tagsMode")
        if tags_mode_raw is None:
            tags_mode_raw = payload.get("tag_mode")
        tags_mode = str(tags_mode_raw or "all").strip().lower() or "all"
        if tags_mode in {"and"}:
            tags_mode = "all"
        if tags_mode in {"or"}:
            tags_mode = "any"
        if tags_mode not in {"all", "any"}:
            tags_mode = "all"

        def _norm_str_list(value: Any) -> list[str]:
            if value is None:
                return []
            if isinstance(value, str):
                v = value.strip()
                return [v] if v else []
            if not isinstance(value, list):
                return []
            out: list[str] = []
            for x in value:
                if isinstance(x, str) and x.strip():
                    out.append(x.strip())
            # preserve order but dedup (case-insensitive)
            seen: set[str] = set()
            deduped: list[str] = []
            for s in out:
                key = s.lower()
                if key in seen:
                    continue
                seen.add(key)
                deduped.append(s)
            return deduped

        authors = _norm_str_list(payload.get("authors") if "authors" in payload else payload.get("usernames"))
        if not authors:
            authors = _norm_str_list(payload.get("users"))
        locations = _norm_str_list(payload.get("locations") if "locations" in payload else payload.get("location"))

        limit_spans_provided = "limit_spans" in payload
        try:
            limit_spans = int(payload.get("limit_spans", 5) or 5)
        except Exception:
            limit_spans = 5
        if limit_spans < 1:
            limit_spans = 1

        deep_provided = "deep" in payload
        deep = payload.get("deep")
        if deep is None:
            deep_enabled = bool(query_text)
        else:
            deep_enabled = bool(deep)

        deep_limit_spans_provided = "deep_limit_spans" in payload
        try:
            deep_limit_spans = int(payload.get("deep_limit_spans", 50) or 50)
        except Exception:
            deep_limit_spans = 50
        if deep_limit_spans < 1:
            deep_limit_spans = 1

        deep_limit_messages_provided = "deep_limit_messages_per_span" in payload
        try:
            deep_limit_messages_per_span = int(payload.get("deep_limit_messages_per_span", 400) or 400)
        except Exception:
            deep_limit_messages_per_span = 400
        if deep_limit_messages_per_span < 1:
            deep_limit_messages_per_span = 1

        connected_provided = "connected" in payload
        connected = bool(payload.get("connected", False))
        try:
            neighbor_hops = int(payload.get("neighbor_hops", 1) or 1)
        except Exception:
            neighbor_hops = 1
        if neighbor_hops < 0:
            neighbor_hops = 0

        connect_by = payload.get("connect_by")
        if isinstance(connect_by, list):
            connect_keys = [str(x) for x in connect_by if isinstance(x, (str, int, float)) and str(x).strip()]
        else:
            connect_keys = ["topic", "person"]

        max_messages_provided = "max_messages" in payload
        try:
            max_messages = int(payload.get("max_messages", -1) or -1)
        except Exception:
            max_messages = -1
        # `-1` means "no truncation" for rendered messages.
        if max_messages < -1:
            max_messages = -1
        if max_messages != -1 and max_messages < 1:
            max_messages = 1

        # Apply recall_level budgets when explicitly provided (no silent downgrade).
        if recall_level is not None:
            pol = policy_for(recall_level)

            if not limit_spans_provided:
                limit_spans = pol.span.limit_spans_default
            if limit_spans > pol.span.limit_spans_max:
                recall_warnings.append(
                    f"recall_level={recall_level.value}: clamped limit_spans from {limit_spans} to {pol.span.limit_spans_max}"
                )
                limit_spans = pol.span.limit_spans_max

            if deep_enabled and not pol.span.deep_allowed:
                recall_warnings.append(
                    f"recall_level={recall_level.value}: deep scan disabled (not allowed at this level)"
                )
                deep_enabled = False

            if deep_enabled and not deep_limit_spans_provided:
                deep_limit_spans = min(deep_limit_spans, pol.span.deep_limit_spans_max)
            if deep_limit_spans > pol.span.deep_limit_spans_max:
                recall_warnings.append(
                    f"recall_level={recall_level.value}: clamped deep_limit_spans from {deep_limit_spans} to {pol.span.deep_limit_spans_max}"
                )
                deep_limit_spans = pol.span.deep_limit_spans_max

            if deep_enabled and not deep_limit_messages_provided:
                deep_limit_messages_per_span = min(deep_limit_messages_per_span, pol.span.deep_limit_messages_per_span_max)
            if deep_limit_messages_per_span > pol.span.deep_limit_messages_per_span_max:
                recall_warnings.append(
                    f"recall_level={recall_level.value}: clamped deep_limit_messages_per_span from {deep_limit_messages_per_span} to {pol.span.deep_limit_messages_per_span_max}"
                )
                deep_limit_messages_per_span = pol.span.deep_limit_messages_per_span_max

            if connected and not pol.span.connected_allowed:
                recall_warnings.append(
                    f"recall_level={recall_level.value}: connected expansion disabled (not allowed at this level)"
                )
                connected = False

            if neighbor_hops > pol.span.neighbor_hops_max:
                recall_warnings.append(
                    f"recall_level={recall_level.value}: clamped neighbor_hops from {neighbor_hops} to {pol.span.neighbor_hops_max}"
                )
                neighbor_hops = pol.span.neighbor_hops_max

            # Enforce bounded rendering budget (max_messages). -1 means "unbounded" and is not allowed when policy is active.
            if not max_messages_provided:
                max_messages = pol.span.max_messages_default
            elif max_messages == -1:
                recall_warnings.append(
                    f"recall_level={recall_level.value}: max_messages=-1 (unbounded) is not allowed; clamped to {pol.span.max_messages_max}"
                )
                max_messages = pol.span.max_messages_max
            elif max_messages > pol.span.max_messages_max:
                recall_warnings.append(
                    f"recall_level={recall_level.value}: clamped max_messages from {max_messages} to {pol.span.max_messages_max}"
                )
                max_messages = pol.span.max_messages_max

            recall_effort = {
                "recall_level": recall_level.value,
                "applied": {
                    "limit_spans": limit_spans,
                    "deep": bool(deep_enabled),
                    "deep_limit_spans": deep_limit_spans,
                    "deep_limit_messages_per_span": deep_limit_messages_per_span,
                    "connected": bool(connected),
                    "neighbor_hops": neighbor_hops,
                    "max_messages": max_messages,
                },
            }

        from ..memory.active_context import ActiveContextPolicy, TimeRange

        # Select run(s) to query.
        runs_to_query: list[RunState] = []
        if scope == "run":
            runs_to_query = [run]
        elif scope == "session":
            runs_to_query = [self._resolve_scope_owner_run(run, scope="session")]
        elif scope == "global":
            runs_to_query = [self._resolve_scope_owner_run(run, scope="global")]
        else:  # all
            # Deterministic order; dedup by run_id.
            root = self._resolve_scope_owner_run(run, scope="session")
            global_run = self._resolve_scope_owner_run(run, scope="global")
            seen_ids: set[str] = set()
            for r in (run, root, global_run):
                if r.run_id in seen_ids:
                    continue
                seen_ids.add(r.run_id)
                runs_to_query.append(r)

        # Collect per-run span indexes (metadata) and summary maps for rendering.
        spans_by_run_id: dict[str, list[dict[str, Any]]] = {}
        all_spans: list[dict[str, Any]] = []
        all_summary_by_artifact: dict[str, str] = {}
        for target in runs_to_query:
            spans = ActiveContextPolicy.list_memory_spans_from_run(target)
            # `memory_spans` is a general span-like index (conversation spans, notes, evidence, etc).
            # MEMORY_QUERY is specifically for provenance-first *memory recall*, not evidence retrieval.
            spans = [s for s in spans if not (isinstance(s, dict) and str(s.get("kind") or "") == "evidence")]
            spans_by_run_id[target.run_id] = spans
            all_spans.extend([dict(s) for s in spans if isinstance(s, dict)])
            all_summary_by_artifact.update(ActiveContextPolicy.summary_text_by_artifact_id_from_run(target))

        # Resolve explicit span ids if provided.
        span_id_payload = payload.get("span_id")
        span_ids_payload = payload.get("span_ids")
        explicit_ids = span_ids_payload if isinstance(span_ids_payload, list) else span_id_payload

        all_selected: list[str] = []

        if explicit_ids is not None:
            explicit_list = list(explicit_ids) if isinstance(explicit_ids, list) else [explicit_ids]

            # Indices are inherently scoped to a single run's span list; for `scope="all"`,
            # require stable artifact ids to avoid ambiguity.
            if scope == "all":
                for x in explicit_list:
                    if isinstance(x, int):
                        return EffectOutcome.failed("memory_query scope='all' requires explicit span_ids as artifact ids (no indices)")
                    if isinstance(x, str) and x.strip().isdigit():
                        return EffectOutcome.failed("memory_query scope='all' requires explicit span_ids as artifact ids (no indices)")
                # Treat as artifact ids.
                all_selected = _dedup_preserve_order([str(x).strip() for x in explicit_list if str(x).strip()])
            else:
                # Single-run resolution for indices.
                target = runs_to_query[0]
                spans = spans_by_run_id.get(target.run_id, [])
                all_selected = ActiveContextPolicy.resolve_span_ids_from_spans(explicit_list, spans)
        else:
            # Filter spans per target and union.
            time_range = None
            if since or until:
                time_range = TimeRange(
                    start=str(since) if since else None,
                    end=str(until) if until else None,
                )

            for target in runs_to_query:
                spans = spans_by_run_id.get(target.run_id, [])
                matches = ActiveContextPolicy.filter_spans_from_run(
                    target,
                    artifact_store=artifact_store,
                    time_range=time_range,
                    tags=tags_dict,
                    tags_mode=tags_mode,
                    authors=authors or None,
                    locations=locations or None,
                    query=query_text or None,
                    limit=limit_spans,
                )
                selected = [str(s.get("artifact_id") or "") for s in matches if isinstance(s, dict) and s.get("artifact_id")]

                if deep_enabled and query_text:
                    # Deep scan is bounded and should respect metadata filters (tags/authors/locations/time).
                    deep_candidates = ActiveContextPolicy.filter_spans_from_run(
                        target,
                        artifact_store=artifact_store,
                        time_range=time_range,
                        tags=tags_dict,
                        tags_mode=tags_mode,
                        authors=authors or None,
                        locations=locations or None,
                        query=None,
                        limit=deep_limit_spans,
                    )
                    selected = _dedup_preserve_order(
                        selected
                        + _deep_scan_span_ids(
                            spans=deep_candidates,
                            artifact_store=artifact_store,
                            query=query_text,
                            limit_spans=deep_limit_spans,
                            limit_messages_per_span=deep_limit_messages_per_span,
                        )
                    )

                if connected and selected:
                    connect_candidates = ActiveContextPolicy.filter_spans_from_run(
                        target,
                        artifact_store=artifact_store,
                        time_range=time_range,
                        tags=tags_dict,
                        tags_mode=tags_mode,
                        authors=authors or None,
                        locations=locations or None,
                        query=None,
                        limit=max(1000, len(spans)),
                    )
                    selected = _dedup_preserve_order(
                        _expand_connected_span_ids(
                            spans=connect_candidates,
                            seed_artifact_ids=selected,
                            connect_keys=connect_keys,
                            neighbor_hops=neighbor_hops,
                            limit=max(limit_spans, len(selected)),
                        )
                    )

                all_selected = _dedup_preserve_order(all_selected + selected)

        rendered_text = ""
        if return_mode in {"rendered", "both"}:
            # Render output (provenance + messages). Note: this may load artifacts.
            rendered_text = _render_memory_query_output(
                spans=all_spans,
                artifact_store=artifact_store,
                selected_artifact_ids=all_selected,
                summary_by_artifact=all_summary_by_artifact,
                max_messages=max_messages,
            )

        # Structured meta output (for deterministic workflows).
        meta: dict[str, Any] = {}
        if return_mode in {"meta", "both"}:
            # Index span record by artifact id (first match wins deterministically).
            by_artifact: dict[str, dict[str, Any]] = {}
            for s in all_spans:
                try:
                    aid = str(s.get("artifact_id") or "").strip()
                except Exception:
                    aid = ""
                if not aid or aid in by_artifact:
                    continue
                by_artifact[aid] = s

            matches: list[dict[str, Any]] = []
            for aid in all_selected:
                span = by_artifact.get(aid)
                if not isinstance(span, dict):
                    continue
                m: dict[str, Any] = {
                    "span_id": aid,
                    "kind": span.get("kind"),
                    "created_at": span.get("created_at"),
                    "from_timestamp": span.get("from_timestamp"),
                    "to_timestamp": span.get("to_timestamp"),
                    "tags": span.get("tags") if isinstance(span.get("tags"), dict) else {},
                }
                for k in ("created_by", "location"):
                    if k in span:
                        m[k] = span.get(k)
                # Include known preview fields without enforcing a global schema.
                for k in ("note_preview", "message_count", "summary_message_id"):
                    if k in span:
                        m[k] = span.get(k)
                matches.append(m)

            meta = {"matches": matches, "span_ids": list(all_selected)}

        # Attach recall policy transparency (warnings + applied budgets).
        if recall_level is not None:
            if return_mode in {"meta", "both"}:
                if recall_effort:
                    meta["effort"] = recall_effort
                if recall_warnings:
                    meta["warnings"] = list(recall_warnings)
            if return_mode in {"rendered", "both"} and recall_warnings:
                warnings_block = "\n".join([f"- {w}" for w in recall_warnings if str(w).strip()])
                rendered_text = f"[recall warnings]\n{warnings_block}\n\n{rendered_text}".strip()

        result = {
            "mode": "executed",
            "results": [
                {
                    "call_id": call_id,
                    "name": tool_name,
                    "success": True,
                    "output": rendered_text if return_mode in {"rendered", "both"} else "",
                    "error": None,
                    "meta": meta if meta else None,
                }
            ],
        }
        return EffectOutcome.completed(result=result)

    def _handle_vars_query(self, run: RunState, effect: Effect, default_next_node: Optional[str]) -> EffectOutcome:
        """Handle VARS_QUERY.

        This is a JSON-safe, runtime-owned introspection primitive intended for:
        - progressive recall/debugging (e.g., inspect `scratchpad`)
        - host tooling parity (schema-only tools that map to runtime effects)

        Payload (all optional unless stated):
          - path: str                 (default "scratchpad"; supports dot path or JSON pointer "/a/b/0")
          - keys_only: bool           (default False; when True, return keys/length instead of full value)
          - target_run_id: str        (optional; inspect another run state)
          - tool_name: str            (default "inspect_vars"; for tool-style output)
          - call_id: str              (tool-call id passthrough)
        """
        import json

        from .vars import ensure_namespaces, parse_vars_path, resolve_vars_path

        payload = dict(effect.payload or {})
        tool_name = str(payload.get("tool_name") or "inspect_vars")
        call_id = str(payload.get("call_id") or "vars")

        target_run_id = payload.get("target_run_id")
        if target_run_id is not None:
            target_run_id = str(target_run_id).strip() or None

        path = payload.get("path")
        if path is None:
            path = payload.get("var_path")
        path_text = str(path or "").strip() or "scratchpad"

        keys_only = bool(payload.get("keys_only", False))

        target_run = run
        if target_run_id and target_run_id != run.run_id:
            loaded = self._run_store.load(target_run_id)
            if loaded is None:
                return EffectOutcome.completed(
                    result={
                        "mode": "executed",
                        "results": [
                            {
                                "call_id": call_id,
                                "name": tool_name,
                                "success": False,
                                "output": None,
                                "error": f"Unknown target_run_id: {target_run_id}",
                            }
                        ],
                    }
                )
            target_run = loaded

        ensure_namespaces(target_run.vars)

        try:
            tokens = parse_vars_path(path_text)
            value = resolve_vars_path(target_run.vars, tokens)
        except Exception as e:
            return EffectOutcome.completed(
                result={
                    "mode": "executed",
                    "results": [
                        {
                            "call_id": call_id,
                            "name": tool_name,
                            "success": False,
                            "output": None,
                            "error": str(e),
                        }
                    ],
                }
            )

        out: Dict[str, Any] = {"path": path_text, "type": type(value).__name__}
        if keys_only:
            if isinstance(value, dict):
                out["keys"] = sorted([str(k) for k in value.keys()])
            elif isinstance(value, list):
                out["length"] = len(value)
            else:
                out["value"] = value
        else:
            out["value"] = value

        text = json.dumps(out, ensure_ascii=False, indent=2, sort_keys=True, default=str)

        return EffectOutcome.completed(
            result={
                "mode": "executed",
                "results": [
                    {
                        "call_id": call_id,
                        "name": tool_name,
                        "success": True,
                        "output": text,
                        "error": None,
                    }
                ],
            }
        )

    @_cancelled_publication_as_effect
    def _handle_memory_tag(self, run: RunState, effect: Effect, default_next_node: Optional[str]) -> EffectOutcome:
        """Handle MEMORY_TAG.

        Payload (required unless stated):
          - span_id: str | int   (artifact_id or 1-based index into `_runtime.memory_spans`)
          - scope: str           (optional, default "run")  "run" | "session" | "global" | "all"
          - tags: dict[str,str]  (merged into span["tags"] by default)
          - merge: bool          (optional, default True; when False, replaces span["tags"])
          - target_run_id: str   (optional; defaults to current run_id; used as the base run for scope routing)
          - tool_name: str       (optional; for tool-style output, default "remember")
          - call_id: str         (optional; passthrough for tool-style output)

        Notes:
        - This mutates the owner run's span index (`_runtime.memory_spans`) only; it does not change artifacts.
        - Tagging is intentionally JSON-safe (string->string).
        """
        import json

        from .vars import ensure_namespaces

        payload = dict(effect.payload or {})
        tool_name = str(payload.get("tool_name") or "remember")
        call_id = str(payload.get("call_id") or "memory")

        base_run_id = str(payload.get("target_run_id") or run.run_id).strip() or run.run_id
        base_run = run
        if base_run_id != run.run_id:
            loaded = self._run_store.load(base_run_id)
            if loaded is None:
                return EffectOutcome.failed(f"Unknown target_run_id: {base_run_id}")
            base_run = loaded
        ensure_namespaces(base_run.vars)

        scope = str(payload.get("scope") or "run").strip().lower() or "run"
        if scope not in {"run", "session", "global", "all"}:
            return EffectOutcome.failed(f"Unknown memory_tag scope: {scope}")

        span_id = payload.get("span_id")
        tags = payload.get("tags")
        if span_id is None:
            return EffectOutcome.failed("MEMORY_TAG requires payload.span_id")
        if not isinstance(tags, dict) or not tags:
            return EffectOutcome.failed("MEMORY_TAG requires payload.tags as a non-empty dict[str,str]")

        merge = bool(payload.get("merge", True))

        clean_tags: Dict[str, str] = {}
        for k, v in tags.items():
            if isinstance(k, str) and isinstance(v, str) and k and v:
                if k == "kind":
                    continue
                clean_tags[k] = v
        if not clean_tags:
            return EffectOutcome.failed("MEMORY_TAG requires at least one non-empty string tag")

        artifact_id: Optional[str] = None
        index_hint: Optional[int] = None

        if isinstance(span_id, int):
            index_hint = span_id
        elif isinstance(span_id, str):
            s = span_id.strip()
            if not s:
                return EffectOutcome.failed("MEMORY_TAG requires a non-empty span_id")
            if s.isdigit():
                index_hint = int(s)
            else:
                artifact_id = s
        else:
            return EffectOutcome.failed("MEMORY_TAG requires span_id as str or int")

        if scope == "all" and index_hint is not None:
            return EffectOutcome.failed("memory_tag scope='all' requires span_id as artifact id (no indices)")

        def _ensure_spans(target_run: RunState) -> list[dict[str, Any]]:
            ensure_namespaces(target_run.vars)
            target_runtime_ns = target_run.vars.get("_runtime")
            if not isinstance(target_runtime_ns, dict):
                target_runtime_ns = {}
                target_run.vars["_runtime"] = target_runtime_ns
            spans_any = target_runtime_ns.get("memory_spans")
            if not isinstance(spans_any, list):
                spans_any = []
                target_runtime_ns["memory_spans"] = spans_any
            return spans_any  # type: ignore[return-value]

        def _resolve_target_index(spans_list: list[Any], *, artifact_id_value: str, index_value: Optional[int]) -> Optional[int]:
            if index_value is not None:
                idx = int(index_value) - 1
                if idx < 0 or idx >= len(spans_list):
                    return None
                span = spans_list[idx]
                if not isinstance(span, dict):
                    return None
                return idx
            for i, span in enumerate(spans_list):
                if not isinstance(span, dict):
                    continue
                if str(span.get("artifact_id") or "") == artifact_id_value:
                    return i
            return None

        def _apply_tags(target_run: RunState, spans_list: list[Any]) -> Optional[dict[str, Any]]:
            artifact_id_local = artifact_id
            target_index_local: Optional[int] = None

            # Resolve index->artifact id when an index hint is used.
            if index_hint is not None:
                idx = int(index_hint) - 1
                if idx < 0 or idx >= len(spans_list):
                    return None
                span = spans_list[idx]
                if not isinstance(span, dict):
                    return None
                resolved = str(span.get("artifact_id") or "").strip()
                if not resolved:
                    return None
                artifact_id_local = resolved
                target_index_local = idx

            if not artifact_id_local:
                return None

            if target_index_local is None:
                target_index_local = _resolve_target_index(
                    spans_list, artifact_id_value=str(artifact_id_local), index_value=None
                )
            if target_index_local is None:
                return None

            target = spans_list[target_index_local]
            if not isinstance(target, dict):
                return None

            existing_tags = target.get("tags")
            if not isinstance(existing_tags, dict):
                existing_tags = {}

            if merge:
                merged_tags = dict(existing_tags)
                merged_tags.update(clean_tags)
            else:
                merged_tags = dict(clean_tags)

            target["tags"] = merged_tags
            target["tagged_at"] = utc_now_iso()
            if run.actor_id:
                target["tagged_by"] = str(run.actor_id)
            return {"run_id": target_run.run_id, "artifact_id": str(artifact_id_local), "tags": merged_tags}

        # Resolve which run(s) to tag.
        runs_to_tag: list[RunState] = []
        if scope == "all":
            root = self._resolve_scope_owner_run(base_run, scope="session")
            global_run = self._resolve_scope_owner_run(base_run, scope="global")
            seen_ids: set[str] = set()
            for r in (base_run, root, global_run):
                if r.run_id in seen_ids:
                    continue
                seen_ids.add(r.run_id)
                runs_to_tag.append(r)
        else:
            try:
                runs_to_tag = [self._resolve_scope_owner_run(base_run, scope=scope)]
            except Exception as e:
                return EffectOutcome.failed(str(e))

        applied: list[dict[str, Any]] = []
        for target_run in runs_to_tag:
            spans_list = _ensure_spans(target_run)
            entry = _apply_tags(target_run, spans_list)
            if entry is None:
                continue
            applied.append(entry)
            if target_run is not run:
                target_run.updated_at = utc_now_iso()
                self._save_run_state(target_run)

        if not applied:
            if artifact_id:
                return EffectOutcome.failed(f"Unknown span_id: {artifact_id}")
            if index_hint is not None:
                return EffectOutcome.failed(f"Unknown span index: {index_hint}")
            return EffectOutcome.failed("Could not resolve span_id")

        rendered_tags = json.dumps(applied[0].get("tags") or {}, ensure_ascii=False, sort_keys=True)
        rendered_runs = ",".join([str(x.get("run_id") or "") for x in applied if x.get("run_id")])
        text = f"Tagged span_id={applied[0].get('artifact_id')} scope={scope} runs=[{rendered_runs}] tags={rendered_tags}"

        result = {
            "mode": "executed",
            "results": [
                {
                    "call_id": call_id,
                    "name": tool_name,
                    "success": True,
                    "output": text,
                    "error": None,
                    "meta": {"applied": applied},
                }
            ],
        }
        return EffectOutcome.completed(result=result)

    @_cancelled_publication_as_effect
    def _handle_memory_compact(self, run: RunState, effect: Effect, default_next_node: Optional[str]) -> EffectOutcome:
        """Handle MEMORY_COMPACT.

        This is a runtime-owned compaction of a run's active context:
        - archives the compacted messages to ArtifactStore (provenance preserved)
        - inserts a system summary message that includes `span_id=...` (LLM-visible handle)
        - updates `_runtime.memory_spans` index with metadata/tags

        Payload (optional unless stated):
          - preserve_recent: int        (default 6; preserves N most recent non-system messages)
          - compression_mode: str       ("light"|"standard"|"heavy", default "standard")
          - focus: str                  (optional; topic to prioritize)
          - target_run_id: str          (optional; defaults to current run)
          - tool_name: str              (optional; for tool-style output, default "compact_memory")
          - call_id: str                (optional)
        """
        import json
        from uuid import uuid4

        from .vars import ensure_namespaces
        from ..memory.compaction import normalize_messages, split_for_compaction, span_metadata_from_messages

        ensure_namespaces(run.vars)

        artifact_store = self._artifact_store
        if artifact_store is None:
            return EffectOutcome.failed(
                "MEMORY_COMPACT requires an ArtifactStore; configure runtime.set_artifact_store(...)"
            )

        payload = dict(effect.payload or {})
        tool_name = str(payload.get("tool_name") or "compact_memory")
        call_id = str(payload.get("call_id") or "memory")

        target_run_id = payload.get("target_run_id")
        if target_run_id is not None:
            target_run_id = str(target_run_id).strip() or None

        try:
            preserve_recent = int(payload.get("preserve_recent", 6) or 6)
        except Exception:
            preserve_recent = 6
        if preserve_recent < 0:
            preserve_recent = 0

        compression_mode = str(payload.get("compression_mode") or "standard").strip().lower()
        if compression_mode not in ("light", "standard", "heavy"):
            compression_mode = "standard"

        focus = payload.get("focus")
        focus_text = str(focus).strip() if isinstance(focus, str) else ""
        focus_text = focus_text or None

        # Resolve which run is being compacted.
        target_run = run
        if target_run_id and target_run_id != run.run_id:
            loaded = self._run_store.load(target_run_id)
            if loaded is None:
                return EffectOutcome.failed(f"Unknown target_run_id: {target_run_id}")
            target_run = loaded
        ensure_namespaces(target_run.vars)

        ctx = target_run.vars.get("context")
        if not isinstance(ctx, dict):
            return EffectOutcome.failed("MEMORY_COMPACT requires vars.context to be a dict")
        messages_raw = ctx.get("messages")
        if not isinstance(messages_raw, list) or not messages_raw:
            return EffectOutcome.completed(
                result={
                    "mode": "executed",
                    "results": [
                        {
                            "call_id": call_id,
                            "name": tool_name,
                            "success": True,
                            "output": "No messages to compact.",
                            "error": None,
                        }
                    ],
                }
            )

        now_iso = utc_now_iso
        messages = normalize_messages(messages_raw, now_iso=now_iso)
        split = split_for_compaction(messages, preserve_recent=preserve_recent)

        if not split.older_messages:
            return EffectOutcome.completed(
                result={
                    "mode": "executed",
                    "results": [
                        {
                            "call_id": call_id,
                            "name": tool_name,
                            "success": True,
                            "output": f"Nothing to compact (non-system messages <= preserve_recent={preserve_recent}).",
                            "error": None,
                        }
                    ],
                }
            )

        # ------------------------------------------------------------------
        # 1) LLM summary - use integration layer summarizer if available
        # ------------------------------------------------------------------
        #
        # When chat_summarizer is injected (from AbstractCore integration layer),
        # use it for adaptive chunking based on max_tokens. This handles cases
        # where the environment can't use the model's full context window
        # (e.g., GPU memory constraints).
        #
        # When max_tokens == -1 (AUTO): Uses model's full capability
        # When max_tokens > 0: Chunks messages if they exceed the limit

        sub_run_id: Optional[str] = None  # Track for provenance if using fallback

        if self._chat_summarizer is not None:
            # Use AbstractCore's BasicSummarizer with adaptive chunking
            try:
                summarize_kwargs: Dict[str, Any] = {}
                route = target_run.vars.get("_runtime") if isinstance(target_run.vars.get("_runtime"), dict) else {}
                route_provider = str(route.get("provider") or "").strip() or None
                route_model = str(route.get("model") or "").strip() or None
                if route_provider and route_model and _accepts_kwarg(
                    self._chat_summarizer.summarize_chat_history, "model"
                ):
                    # Summarize a run with the model it runs on, never by
                    # loading the default just for the summary.
                    summarize_kwargs = {"provider": route_provider, "model": route_model}
                summarizer_result = self._chat_summarizer.summarize_chat_history(
                    messages=split.older_messages,
                    preserve_recent=0,  # Already split; don't preserve again
                    focus=focus_text,
                    compression_mode=compression_mode,
                    **summarize_kwargs,
                )
                summary_text_out = summarizer_result.get("summary", "(summary unavailable)")
                key_points = list(summarizer_result.get("key_points") or [])
                confidence = summarizer_result.get("confidence")
            except Exception as e:
                return EffectOutcome.failed(f"Summarizer failed: {e}")
        else:
            # Fallback: Original prompt-based approach (for non-AbstractCore runtimes)
            older_text = "\n".join([f"{m.get('role')}: {m.get('content')}" for m in split.older_messages])
            focus_line = f"Focus: {focus_text}\n" if focus_text else ""
            mode_line = f"Compression mode: {compression_mode}\n"

            prompt = (
                "You are compressing older conversation context for an agent runtime.\n"
                "Write a faithful, compact summary that preserves decisions, constraints, names, file paths, commands, and open questions.\n"
                "Do NOT invent details. If something is unknown, say so.\n"
                f"{mode_line}"
                f"{focus_line}"
                "Return STRICT JSON with keys: summary (string), key_points (array of strings), confidence (number 0..1).\n\n"
                "OLDER MESSAGES (to be archived):\n"
                f"{older_text}\n"
            )

            # Best-effort output budget for the summary itself.
            limits = target_run.vars.get("_limits") if isinstance(target_run.vars.get("_limits"), dict) else {}
            max_out = limits.get("max_output_tokens")
            try:
                max_out_tokens = int(max_out) if max_out is not None else None
            except Exception:
                max_out_tokens = None

            llm_payload: Dict[str, Any] = {"prompt": prompt}
            if max_out_tokens is not None:
                llm_payload["params"] = {"max_tokens": max_out_tokens}

            def llm_node(sub_run: RunState, sub_ctx) -> StepPlan:
                return StepPlan(
                    node_id="llm",
                    effect=Effect(type=EffectType.LLM_CALL, payload=llm_payload, result_key="_temp.llm"),
                    next_node="done",
                )

            def done_node(sub_run: RunState, sub_ctx) -> StepPlan:
                temp = sub_run.vars.get("_temp") if isinstance(sub_run.vars.get("_temp"), dict) else {}
                return StepPlan(node_id="done", complete_output={"response": temp.get("llm")})

            wf = WorkflowSpec(workflow_id="wf_memory_compact_llm", entry_node="llm", nodes={"llm": llm_node, "done": done_node})

            sub_run_id = self.start(
                workflow=wf,
                vars={"context": {"prompt": prompt}, "scratchpad": {}, "_runtime": {}, "_temp": {}, "_limits": dict(limits)},
                actor_id=run.actor_id,
                session_id=getattr(run, "session_id", None),
                parent_run_id=run.run_id,
            )

            sub_state = self.tick(workflow=wf, run_id=sub_run_id)
            if sub_state.status == RunStatus.WAITING:
                return EffectOutcome.failed("MEMORY_COMPACT does not support waiting subworkflows yet")
            if sub_state.status == RunStatus.FAILED:
                return EffectOutcome.failed(sub_state.error or "Compaction LLM subworkflow failed")
            response = (sub_state.output or {}).get("response")
            if not isinstance(response, dict):
                response = {}

            content = response.get("content")
            content_text = "" if content is None else str(content).strip()
            lowered = content_text.lower()
            if any(
                keyword in lowered
                for keyword in (
                    "operation not permitted",
                    "failed to connect",
                    "connection refused",
                    "timed out",
                    "timeout",
                    "not running",
                    "model not found",
                )
            ):
                return EffectOutcome.failed(f"Compaction LLM unavailable: {content_text}")

            summary_text_out = content_text
            key_points: list[str] = []
            confidence: Optional[float] = None

            # Parse JSON if present (support fenced output).
            if content_text:
                candidate = content_text
                if "```" in candidate:
                    # extract first JSON-ish block
                    start = candidate.find("{")
                    end = candidate.rfind("}")
                    if 0 <= start < end:
                        candidate = candidate[start : end + 1]
                try:
                    parsed = json.loads(candidate)
                    if isinstance(parsed, dict):
                        if parsed.get("summary") is not None:
                            summary_text_out = str(parsed.get("summary") or "").strip() or summary_text_out
                        kp = parsed.get("key_points")
                        if isinstance(kp, list):
                            key_points = [str(x) for x in kp if isinstance(x, (str, int, float))][:20]
                        conf = parsed.get("confidence")
                        if isinstance(conf, (int, float)):
                            confidence = float(conf)
                except Exception:
                    pass

            summary_text_out = summary_text_out.strip()
            if not summary_text_out:
                summary_text_out = "(summary unavailable)"

        # ------------------------------------------------------------------
        # 2) Archive older messages + update run state with summary
        # ------------------------------------------------------------------

        span_meta = span_metadata_from_messages(split.older_messages)
        artifact_payload = {
            "messages": split.older_messages,
            "span": span_meta,
            "created_at": now_iso(),
        }
        artifact_tags: Dict[str, str] = {
            "kind": "conversation_span",
            "compression_mode": compression_mode,
            "preserve_recent": str(preserve_recent),
        }
        if focus_text:
            artifact_tags["focus"] = focus_text

        meta = artifact_store.store_json(artifact_payload, run_id=target_run.run_id, tags=artifact_tags)
        archived_ref = meta.artifact_id

        summary_message_id = f"msg_{uuid4().hex}"
        summary_prefix = f"[CONVERSATION HISTORY SUMMARY span_id={archived_ref}]"
        summary_metadata: Dict[str, Any] = {
            "message_id": summary_message_id,
            "kind": "memory_summary",
            "compression_mode": compression_mode,
            "preserve_recent": preserve_recent,
            "source_artifact_id": archived_ref,
            "source_message_count": int(span_meta.get("message_count") or 0),
            "source_from_timestamp": span_meta.get("from_timestamp"),
            "source_to_timestamp": span_meta.get("to_timestamp"),
            "source_from_message_id": span_meta.get("from_message_id"),
            "source_to_message_id": span_meta.get("to_message_id"),
        }
        if focus_text:
            summary_metadata["focus"] = focus_text

        summary_message = {
            "role": "system",
            "content": f"{summary_prefix}: {summary_text_out}",
            "timestamp": now_iso(),
            "metadata": summary_metadata,
        }

        new_messages = list(split.system_messages) + [summary_message] + list(split.recent_messages)
        ctx["messages"] = new_messages
        if isinstance(getattr(target_run, "output", None), dict):
            target_run.output["messages"] = new_messages

        runtime_ns = target_run.vars.get("_runtime")
        if not isinstance(runtime_ns, dict):
            runtime_ns = {}
            target_run.vars["_runtime"] = runtime_ns
        spans = runtime_ns.get("memory_spans")
        if not isinstance(spans, list):
            spans = []
            runtime_ns["memory_spans"] = spans
        span_record: Dict[str, Any] = {
            "kind": "conversation_span",
            "artifact_id": archived_ref,
            "created_at": now_iso(),
            "summary_message_id": summary_message_id,
            "from_timestamp": span_meta.get("from_timestamp"),
            "to_timestamp": span_meta.get("to_timestamp"),
            "from_message_id": span_meta.get("from_message_id"),
            "to_message_id": span_meta.get("to_message_id"),
            "message_count": int(span_meta.get("message_count") or 0),
            "compression_mode": compression_mode,
            "focus": focus_text,
        }
        if run.actor_id:
            span_record["created_by"] = str(run.actor_id)
        spans.append(span_record)

        if target_run is not run:
            target_run.updated_at = now_iso()
            self._save_run_state(target_run)

        out = {
            "llm_run_id": sub_run_id,
            "span_id": archived_ref,
            "summary_message_id": summary_message_id,
            "preserve_recent": preserve_recent,
            "compression_mode": compression_mode,
            "focus": focus_text,
            "key_points": key_points,
            "confidence": confidence,
        }
        text = f"Compacted {len(split.older_messages)} messages into span_id={archived_ref}."
        result = {
            "mode": "executed",
            "results": [
                {
                    "call_id": call_id,
                    "name": tool_name,
                    "success": True,
                    "output": text,
                    "error": None,
                    "meta": out,
                }
            ],
        }
        return EffectOutcome.completed(result=result)

    @_cancelled_publication_as_effect
    def _handle_memory_note(self, run: RunState, effect: Effect, default_next_node: Optional[str]) -> EffectOutcome:
        """Handle MEMORY_NOTE.

        Store a small, durable memory note (key insight/decision) with tags and provenance sources.

        Payload:
          - note: str                (required)
          - tags: dict[str,str]      (optional)
          - sources: dict            (optional)
              - run_id: str          (optional; defaults to current run_id)
              - span_ids: list[str]  (optional; referenced span ids)
              - message_ids: list[str] (optional; referenced message ids)
          - target_run_id: str       (optional; defaults to current run_id)
          - tool_name: str           (optional; default "remember_note")
          - call_id: str             (optional; passthrough)
        """
        import json

        from .vars import ensure_namespaces

        ensure_namespaces(run.vars)
        runtime_ns = run.vars.get("_runtime")
        if not isinstance(runtime_ns, dict):
            runtime_ns = {}
            run.vars["_runtime"] = runtime_ns

        artifact_store = self._artifact_store
        if artifact_store is None:
            return EffectOutcome.failed(
                "MEMORY_NOTE requires an ArtifactStore; configure runtime.set_artifact_store(...)"
            )

        payload = dict(effect.payload or {})
        tool_name = str(payload.get("tool_name") or "remember_note")
        call_id = str(payload.get("call_id") or "memory")

        base_run_id = str(payload.get("target_run_id") or run.run_id).strip() or run.run_id
        base_run = run
        if base_run_id != run.run_id:
            loaded = self._run_store.load(base_run_id)
            if loaded is None:
                return EffectOutcome.failed(f"Unknown target_run_id: {base_run_id}")
            base_run = loaded
            ensure_namespaces(base_run.vars)

        scope = str(payload.get("scope") or "run").strip().lower() or "run"
        try:
            target_run = self._resolve_scope_owner_run(base_run, scope=scope)
        except Exception as e:
            return EffectOutcome.failed(str(e))
        ensure_namespaces(target_run.vars)

        target_runtime_ns = target_run.vars.get("_runtime")
        if not isinstance(target_runtime_ns, dict):
            target_runtime_ns = {}
            target_run.vars["_runtime"] = target_runtime_ns
        spans = target_runtime_ns.get("memory_spans")
        if not isinstance(spans, list):
            spans = []
            target_runtime_ns["memory_spans"] = spans

        note = payload.get("note")
        note_text = str(note or "").strip()
        if not note_text:
            return EffectOutcome.failed("MEMORY_NOTE requires payload.note (non-empty string)")

        location_raw = payload.get("location")
        location = str(location_raw).strip() if isinstance(location_raw, str) else ""

        tags = payload.get("tags")
        clean_tags: Dict[str, str] = {}
        if isinstance(tags, dict):
            for k, v in tags.items():
                if isinstance(k, str) and isinstance(v, str) and k and v:
                    if k == "kind":
                        continue
                    clean_tags[k] = v

        sources = payload.get("sources")
        sources_dict = dict(sources) if isinstance(sources, dict) else {}

        def _norm_list(value: Any) -> list[str]:
            if not isinstance(value, list):
                return []
            out: list[str] = []
            for item in value:
                if isinstance(item, str):
                    s = item.strip()
                    if s:
                        out.append(s)
                elif isinstance(item, int):
                    out.append(str(item))
            # preserve order but dedup
            seen: set[str] = set()
            deduped: list[str] = []
            for s in out:
                if s in seen:
                    continue
                seen.add(s)
                deduped.append(s)
            return deduped

        # Provenance default: the run that emitted this effect (not the scope owner).
        source_run_id = str(sources_dict.get("run_id") or run.run_id).strip() or run.run_id
        span_ids = _norm_list(sources_dict.get("span_ids"))
        message_ids = _norm_list(sources_dict.get("message_ids"))

        created_at = utc_now_iso()
        artifact_payload: Dict[str, Any] = {
            "note": note_text,
            "sources": {"run_id": source_run_id, "span_ids": span_ids, "message_ids": message_ids},
            "created_at": created_at,
        }
        if location:
            artifact_payload["location"] = location
        if run.actor_id:
            artifact_payload["actor_id"] = str(run.actor_id)
        session_id = getattr(target_run, "session_id", None) or getattr(run, "session_id", None)
        if session_id:
            artifact_payload["session_id"] = str(session_id)

        artifact_tags: Dict[str, str] = {"kind": "memory_note"}
        artifact_tags.update(clean_tags)
        meta = artifact_store.store_json(artifact_payload, run_id=target_run.run_id, tags=artifact_tags)
        artifact_id = meta.artifact_id

        preview = note_text
        if len(preview) > 160:
            #[WARNING:TRUNCATION] bounded memory_note preview for spans listing
            marker = "… (truncated)"
            keep = max(0, 160 - len(marker))
            if keep <= 0:
                preview = marker[:160].rstrip()
            else:
                preview = preview[:keep].rstrip() + marker

        span_record: Dict[str, Any] = {
            "kind": "memory_note",
            "artifact_id": artifact_id,
            "created_at": created_at,
            # Treat notes as point-in-time spans for time-range filtering.
            "from_timestamp": created_at,
            "to_timestamp": created_at,
            "message_count": 0,
            "note_preview": preview,
        }
        if location:
            span_record["location"] = location
        if clean_tags:
            span_record["tags"] = dict(clean_tags)
        if span_ids or message_ids:
            span_record["sources"] = {"run_id": source_run_id, "span_ids": span_ids, "message_ids": message_ids}
        if run.actor_id:
            span_record["created_by"] = str(run.actor_id)

        spans.append(span_record)

        def _coerce_bool(value: Any) -> bool:
            if isinstance(value, bool):
                return bool(value)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                try:
                    return float(value) != 0.0
                except Exception:
                    return False
            if isinstance(value, str):
                s = value.strip().lower()
                if not s:
                    return False
                if s in {"false", "0", "no", "off"}:
                    return False
                if s in {"true", "1", "yes", "on"}:
                    return True
            return False

        # Optional UX convenience: keep the stored note immediately visible to downstream LLM calls by
        # rehydrating it into `base_run.context.messages` as a synthetic system message.
        keep_raw = payload.get("keep_in_context")
        if keep_raw is None:
            keep_raw = payload.get("keepInContext")
        keep_in_context = _coerce_bool(keep_raw)
        kept: Optional[Dict[str, Any]] = None
        if keep_in_context:
            try:
                from ..memory.active_context import ActiveContextPolicy

                policy = ActiveContextPolicy(run_store=self._run_store, artifact_store=artifact_store)
                out = policy.rehydrate_into_context_from_run(
                    base_run,
                    span_ids=[artifact_id],
                    placement="end",
                    dedup_by="message_id",
                    max_messages=1,
                )
                kept = {"inserted": out.get("inserted", 0), "skipped": out.get("skipped", 0)}

                # Persist when mutating a different run than the currently executing one.
                if base_run is not run:
                    base_run.updated_at = utc_now_iso()
                    self._save_run_state(base_run)
            except Exception as e:
                kept = {"inserted": 0, "skipped": 0, "error": str(e)}

        if target_run is not run:
            target_run.updated_at = utc_now_iso()
            self._save_run_state(target_run)

        rendered_tags = json.dumps(clean_tags, ensure_ascii=False, sort_keys=True) if clean_tags else "{}"
        text = f"Stored memory_note span_id={artifact_id} tags={rendered_tags}"
        meta_out: Dict[str, Any] = {"span_id": artifact_id, "created_at": created_at, "note_preview": preview}
        if isinstance(kept, dict):
            meta_out["kept_in_context"] = kept

        result = {
            "mode": "executed",
            "results": [
                {
                    "call_id": call_id,
                    "name": tool_name,
                    "success": True,
                    "output": text,
                    "error": None,
                    "meta": meta_out,
                }
            ],
        }
        return EffectOutcome.completed(result=result)

    @_cancelled_publication_as_effect
    def _handle_memory_rehydrate(self, run: RunState, effect: Effect, default_next_node: Optional[str]) -> EffectOutcome:
        """Handle MEMORY_REHYDRATE.

        This is a runtime-owned, deterministic mutation of `context.messages`:
        - loads archived conversation span artifacts from ArtifactStore
        - inserts them into `context.messages` with dedup
        - persists the mutated run (RunStore checkpoint)

        Payload (required unless stated):
          - span_ids: list[str|int]  (required; artifact ids preferred; indices allowed)
          - placement: str          ("after_summary"|"after_system"|"end", default "after_summary")
          - dedup_by: str           (default "message_id")
          - max_messages: int       (optional; max inserted messages)
          - target_run_id: str      (optional; defaults to current run)
        """
        from .vars import ensure_namespaces

        ensure_namespaces(run.vars)
        artifact_store = self._artifact_store
        if artifact_store is None:
            return EffectOutcome.failed(
                "MEMORY_REHYDRATE requires an ArtifactStore; configure runtime.set_artifact_store(...)"
            )

        payload = dict(effect.payload or {})
        target_run_id = str(payload.get("target_run_id") or run.run_id).strip() or run.run_id

        # Recall effort policy (optional; no silent fallback).
        recall_level_raw = payload.get("recall_level")
        if recall_level_raw is None:
            recall_level_raw = payload.get("recallLevel")
        try:
            from ..memory.recall_levels import parse_recall_level, policy_for

            recall_level = parse_recall_level(recall_level_raw)
        except Exception as e:
            return EffectOutcome.failed(str(e))

        recall_warnings: list[str] = []
        recall_effort: dict[str, Any] = {}

        # Normalize span_ids (accept legacy `span_id` too).
        raw_span_ids = payload.get("span_ids")
        if raw_span_ids is None:
            raw_span_ids = payload.get("span_id")
        if raw_span_ids is None:
            return EffectOutcome.failed("MEMORY_REHYDRATE requires payload.span_ids (or legacy span_id)")
        span_ids: list[Any] = []
        if isinstance(raw_span_ids, list):
            span_ids = list(raw_span_ids)
        elif raw_span_ids is not None:
            span_ids = [raw_span_ids]
        if not span_ids:
            # Empty rehydrate is a valid no-op (common when recall returns no spans).
            return EffectOutcome.completed(result={"inserted": 0, "skipped": 0, "artifacts": []})

        placement = str(payload.get("placement") or "after_summary").strip() or "after_summary"
        dedup_by = str(payload.get("dedup_by") or "message_id").strip() or "message_id"
        max_messages = payload.get("max_messages")
        max_messages_provided = "max_messages" in payload

        if recall_level is not None:
            pol = policy_for(recall_level)
            raw_max = max_messages
            parsed: Optional[int] = None
            if raw_max is not None and not isinstance(raw_max, bool):
                try:
                    parsed = int(float(raw_max))
                except Exception:
                    parsed = None
            if not max_messages_provided or parsed is None:
                parsed = pol.rehydrate.max_messages_default
            if parsed < 1:
                recall_warnings.append(
                    f"recall_level={recall_level.value}: max_messages must be >=1; using {pol.rehydrate.max_messages_default}"
                )
                parsed = pol.rehydrate.max_messages_default
            if parsed > pol.rehydrate.max_messages_max:
                recall_warnings.append(
                    f"recall_level={recall_level.value}: clamped max_messages from {parsed} to {pol.rehydrate.max_messages_max}"
                )
                parsed = pol.rehydrate.max_messages_max

            max_messages = parsed
            recall_effort = {
                "recall_level": recall_level.value,
                "applied": {"max_messages": int(parsed)},
            }

        # Load the target run (may be different from current).
        target_run = run
        if target_run_id != run.run_id:
            loaded = self._run_store.load(target_run_id)
            if loaded is None:
                return EffectOutcome.failed(f"Unknown target_run_id: {target_run_id}")
            target_run = loaded
            ensure_namespaces(target_run.vars)

        # Best-effort: rehydrate only span kinds that are meaningful to inject into
        # `context.messages` for downstream LLM calls.
        #
        # Rationale:
        # - conversation_span: archived chat messages
        # - memory_note: durable notes (rehydrated as a synthetic message by ActiveContextPolicy)
        #
        # Evidence and other span kinds are intentionally skipped by default.
        from ..memory.active_context import ActiveContextPolicy

        spans = ActiveContextPolicy.list_memory_spans_from_run(target_run)
        resolved = ActiveContextPolicy.resolve_span_ids_from_spans(span_ids, spans)
        if not resolved:
            return EffectOutcome.completed(result={"inserted": 0, "skipped": 0, "artifacts": []})

        kind_by_artifact: dict[str, str] = {}
        for s in spans:
            if not isinstance(s, dict):
                continue
            aid = str(s.get("artifact_id") or "").strip()
            if not aid or aid in kind_by_artifact:
                continue
            kind_by_artifact[aid] = str(s.get("kind") or "").strip()

        to_rehydrate: list[str] = []
        skipped_artifacts: list[dict[str, Any]] = []
        allowed_kinds = {"conversation_span", "memory_note"}
        for aid in resolved:
            kind = kind_by_artifact.get(aid, "")
            if kind and kind not in allowed_kinds:
                skipped_artifacts.append(
                    {"span_id": aid, "inserted": 0, "skipped": 0, "error": None, "kind": kind}
                )
                continue
            to_rehydrate.append(aid)

        # Reuse the canonical policy implementation (no duplicated logic).
        # Mutate the in-memory RunState to keep runtime tick semantics consistent.
        policy = ActiveContextPolicy(run_store=self._run_store, artifact_store=artifact_store)
        out = policy.rehydrate_into_context_from_run(
            target_run,
            span_ids=to_rehydrate,
            placement=placement,
            dedup_by=dedup_by,
            max_messages=max_messages,
        )

        # Persist when mutating a different run than the currently executing one.
        if target_run is not run:
            target_run.updated_at = utc_now_iso()
            self._save_run_state(target_run)

        # Normalize output shape to match backlog expectations (`span_id` field, optional kind).
        artifacts_out: list[dict[str, Any]] = []
        artifacts = out.get("artifacts")
        if isinstance(artifacts, list):
            for a in artifacts:
                if not isinstance(a, dict):
                    continue
                aid = str(a.get("artifact_id") or "").strip()
                artifacts_out.append(
                    {
                        "span_id": aid,
                        "inserted": a.get("inserted"),
                        "skipped": a.get("skipped"),
                        "error": a.get("error"),
                        "kind": kind_by_artifact.get(aid) or None,
                        "preview": a.get("preview"),
                    }
                )
        artifacts_out.extend(skipped_artifacts)

        return EffectOutcome.completed(
            result={
                "inserted": out.get("inserted", 0),
                "skipped": out.get("skipped", 0),
                "artifacts": artifacts_out,
                "effort": recall_effort if recall_effort else None,
                "warnings": list(recall_warnings) if recall_warnings else None,
            }
        )


def _dedup_preserve_order(values: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for v in values:
        s = str(v or "").strip()
        if not s or s in seen:
            continue
        seen.add(s)
        out.append(s)
    return out


def _span_sort_key(span: dict) -> tuple[str, str]:
    """Sort key for span adjacency. Prefer from_timestamp, then created_at."""
    from_ts = str(span.get("from_timestamp") or "")
    created = str(span.get("created_at") or "")
    return (from_ts or created, created)


def _expand_connected_span_ids(
    *,
    spans: list[dict[str, Any]],
    seed_artifact_ids: list[str],
    connect_keys: list[str],
    neighbor_hops: int,
    limit: int,
) -> list[str]:
    """Expand seed spans to include deterministic neighbors (time + shared tags)."""
    if not spans or not seed_artifact_ids:
        return list(seed_artifact_ids)

    ordered = [s for s in spans if isinstance(s, dict) and s.get("artifact_id")]
    ordered.sort(key=_span_sort_key)
    idx_by_artifact: dict[str, int] = {str(s["artifact_id"]): i for i, s in enumerate(ordered)}

    # Build tag index for requested keys.
    tag_index: dict[tuple[str, str], list[str]] = {}
    for s in ordered:
        tags = s.get("tags") if isinstance(s.get("tags"), dict) else {}
        for k in connect_keys:
            v = tags.get(k)
            if isinstance(v, str) and v:
                tag_index.setdefault((k, v), []).append(str(s["artifact_id"]))

    out: list[str] = []
    for aid in seed_artifact_ids:
        if len(out) >= limit:
            break
        out.append(aid)

        idx = idx_by_artifact.get(aid)
        if idx is not None and neighbor_hops > 0:
            for delta in range(1, neighbor_hops + 1):
                for j in (idx - delta, idx + delta):
                    if 0 <= j < len(ordered):
                        out.append(str(ordered[j]["artifact_id"]))

        if connect_keys:
            s = ordered[idx] if idx is not None and 0 <= idx < len(ordered) else None
            if isinstance(s, dict):
                tags = s.get("tags") if isinstance(s.get("tags"), dict) else {}
                for k in connect_keys:
                    v = tags.get(k)
                    if isinstance(v, str) and v:
                        out.extend(tag_index.get((k, v), []))

    return _dedup_preserve_order(out)[:limit]


def _deep_scan_span_ids(
    *,
    spans: list[dict[str, Any]],
    artifact_store: Any,
    query: str,
    limit_spans: int,
    limit_messages_per_span: int,
) -> list[str]:
    """Fallback keyword scan over archived messages when metadata/summary is insufficient."""
    q = str(query or "").strip().lower()
    if not q:
        return []

    scanned = 0
    matches: list[str] = []
    for s in spans:
        if scanned >= limit_spans:
            break
        if not isinstance(s, dict):
            continue
        artifact_id = s.get("artifact_id")
        if not isinstance(artifact_id, str) or not artifact_id:
            continue
        scanned += 1

        payload = artifact_store.load_json(artifact_id)
        if not isinstance(payload, dict):
            continue
        messages = payload.get("messages")
        if not isinstance(messages, list) or not messages:
            continue

        for m in messages[:limit_messages_per_span]:
            if not isinstance(m, dict):
                continue
            content = m.get("content")
            if not content:
                continue
            if q in str(content).lower():
                matches.append(artifact_id)
                break

    return _dedup_preserve_order(matches)


def _render_memory_query_output(
    *,
    spans: list[dict[str, Any]],
    artifact_store: Any,
    selected_artifact_ids: list[str],
    summary_by_artifact: dict[str, str],
    max_messages: int,
) -> str:
    if not selected_artifact_ids:
        return "No matching memory spans."

    span_by_id: dict[str, dict[str, Any]] = {
        str(s.get("artifact_id")): s for s in spans if isinstance(s, dict) and s.get("artifact_id")
    }

    lines: list[str] = []
    lines.append("Recalled memory spans (provenance-preserving):")

    remaining: Optional[int] = None if int(max_messages) == -1 else int(max_messages)
    for i, aid in enumerate(selected_artifact_ids, start=1):
        span = span_by_id.get(aid, {})
        kind = span.get("kind") or "span"
        created = span.get("created_at") or ""
        from_ts = span.get("from_timestamp") or ""
        to_ts = span.get("to_timestamp") or ""
        count = span.get("message_count") or ""
        created_by = span.get("created_by") or ""
        location = span.get("location") or ""
        tags = span.get("tags") if isinstance(span.get("tags"), dict) else {}
        tags_txt = ", ".join([f"{k}={v}" for k, v in sorted(tags.items()) if isinstance(v, str) and v])

        lines.append("")
        lines.append(f"[{i}] span_id={aid} kind={kind} msgs={count} created_at={created}")
        if from_ts or to_ts:
            lines.append(f"    time_range: {from_ts} .. {to_ts}")
        if isinstance(created_by, str) and str(created_by).strip():
            lines.append(f"    created_by: {str(created_by).strip()}")
        if isinstance(location, str) and str(location).strip():
            lines.append(f"    location: {str(location).strip()}")
        if tags_txt:
            lines.append(f"    tags: {tags_txt}")

        summary = summary_by_artifact.get(aid)
        if summary:
            lines.append(f"    summary: {str(summary).strip()}")

        if remaining is not None and remaining <= 0:
            continue

        payload = artifact_store.load_json(aid)
        if not isinstance(payload, dict):
            lines.append("    (artifact payload unavailable)")
            continue
        if kind == "memory_note" or "note" in payload:
            note = str(payload.get("note") or "").strip()
            if note:
                lines.append("    note: " + note)
            else:
                lines.append("    (note payload missing note text)")

            if not (isinstance(location, str) and location.strip()):
                loc = payload.get("location")
                if isinstance(loc, str) and loc.strip():
                    lines.append(f"    location: {loc.strip()}")

            sources = payload.get("sources")
            if isinstance(sources, dict):
                src_run = sources.get("run_id")
                span_ids = sources.get("span_ids")
                msg_ids = sources.get("message_ids")
                if isinstance(src_run, str) and src_run:
                    lines.append(f"    sources.run_id: {src_run}")
                if isinstance(span_ids, list) and span_ids:
                    cleaned = [str(x) for x in span_ids if isinstance(x, (str, int))]
                    if cleaned:
                        lines.append(f"    sources.span_ids: {', '.join(cleaned[:12])}")
                if isinstance(msg_ids, list) and msg_ids:
                    cleaned = [str(x) for x in msg_ids if isinstance(x, (str, int))]
                    if cleaned:
                        lines.append(f"    sources.message_ids: {', '.join(cleaned[:12])}")
            continue

        messages = payload.get("messages")
        if not isinstance(messages, list):
            lines.append("    (artifact missing messages)")
            continue

        # Render messages with a global cap.
        rendered = 0
        for m in messages:
            if remaining is not None and remaining <= 0:
                break
            if not isinstance(m, dict):
                continue
            role = str(m.get("role") or "unknown")
            content = str(m.get("content") or "")
            ts = str(m.get("timestamp") or "")
            prefix = f"    - {role}: "
            if ts:
                prefix = f"    - {ts} {role}: "
            lines.append(prefix + content)
            rendered += 1
            if remaining is not None:
                remaining -= 1

        total = sum(1 for m in messages if isinstance(m, dict))
        if remaining is not None and rendered < total:
            lines.append(f"    (remaining {total - rendered} messages omitted by max_messages={int(max_messages)})")

    return "\n".join(lines)


def _set_nested(target: Dict[str, Any], dotted_key: str, value: Any) -> None:
    """Set nested dict value using dot notation."""

    parts = dotted_key.split(".")
    cur: Dict[str, Any] = target
    for p in parts[:-1]:
        nxt = cur.get(p)
        if not isinstance(nxt, dict):
            nxt = {}
            cur[p] = nxt
        cur = nxt
    cur[parts[-1]] = value
