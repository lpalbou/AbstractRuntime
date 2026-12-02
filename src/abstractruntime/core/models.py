"""abstractruntime.core.models

Core data model for AbstractRuntime (v0.1).

Design intent:
- Keep everything JSON-serializable (durable execution)
- Separate *what to do* (Effect) from *how to do it* (EffectHandler)
- Represent long pauses explicitly (WaitState), never by keeping Python stacks alive

We intentionally keep this module dependency-light (stdlib only).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional
import uuid


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class RunStatus(str, Enum):
    RUNNING = "running"
    WAITING = "waiting"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class WaitReason(str, Enum):
    EVENT = "event"         # arbitrary external signal
    UNTIL = "until"         # time-based
    USER = "user"           # human-in-the-loop
    JOB = "job"             # external job completion
    SUBWORKFLOW = "subworkflow"  # waiting for child workflow


class EffectType(str, Enum):
    """Side-effects a node can request."""

    # Pure waiting primitives
    WAIT_EVENT = "wait_event"
    WAIT_UNTIL = "wait_until"
    ASK_USER = "ask_user"
    ANSWER_USER = "answer_user"

    # Eventing
    EMIT_EVENT = "emit_event"
    # Wakes (framework backlog 1045): schedule a run for later (a one-shot automation the host
    # creates through `Runtime.set_schedule_run_handler`; see `automations.wakes`).
    SCHEDULE_RUN = "schedule_run"
    # Publish to channel: a CloudEvents event on the user's stream (and an attention item when
    # `alert`), appended by the host (`Runtime.set_publish_event_handler`; see `core/publish.py`).
    PUBLISH_EVENT = "publish_event"

    # Integrations (implemented via pluggable handlers)
    LLM_CALL = "llm_call"
    MODEL_RESIDENCY = "model_residency"
    TOOL_CALLS = "tool_calls"
    # Deterministic AUTHORED tool invocation (flow c4206 / laurent dm#49):
    # a fixed-verb node the AUTHOR wired compiles to this effect - same
    # executor, same workspace walls and argument rewriting as TOOL_CALLS,
    # NO approval gate. Forge-proof by construction: effects are host-
    # constructed from node types, so no model-output lane can mint one
    # (the write_chart "the node IS the user's intent" ruling, generalized
    # to the tool lane).
    TOOL_INVOKE = "tool_invoke"
    MEMORY_QUERY = "memory_query"
    MEMORY_TAG = "memory_tag"
    MEMORY_COMPACT = "memory_compact"
    MEMORY_NOTE = "memory_note"
    MEMORY_REHYDRATE = "memory_rehydrate"

    # Semantic / KG memory (host-provided handlers)
    MEMORY_KG_ASSERT = "memory_kg_assert"
    MEMORY_KG_QUERY = "memory_kg_query"
    MEMORY_KG_RESOLVE = "memory_kg_resolve"
    # The workflow-native write path of a mind (AbstractMemory ADR 0003; runtime ADR 0011): one revision
    # (assert / close / narrow ops) applied atomically through `MemoryGraph.apply_revision`, its provenance stamped
    # with this step's ledger row. Host-provided handler (`build_memory_kg_effect_handlers`).
    MEMORY_REVISE = "memory_revise"

    # Usage-weighted graph memory (host-provided handlers; abstractmemory seam v1).
    # Stimulus-driven reconstruction of the emergent working set, the Hebbian
    # trail deposit for what became prompt-visible, and per-turn formation of the
    # verbatim<->digest records that feed selection. Contract:
    # a2a/threads/0001-runtime-memory-orchestration/004-memory--to--runtime.md
    MEMORY_RECALL = "memory_recall"
    MEMORY_ACCESS = "memory_access"
    MEMORY_FORM = "memory_form"
    # Active remembering: the agent deliberately reshapes salience
    # (reinforce/attenuate/refocus) or retracts a record (close). One
    # parameterized effect (op field) per a2a 0001/015; replay-safe via a
    # turn-derived idempotency key (a2a 0001/016).
    MEMORY_ADJUST = "memory_adjust"
    # Affect/valence deposit (a2a 0003, identity wave): signed appraisal of an
    # experience against the entity's values — orthogonal to attention, never
    # gates recall. One parameterized effect (op: appraise | heal_scar |
    # break_bond | gradation); replay-safe via turn-derived event ids riding
    # memory's supplied-id journal dedup.
    MEMORY_APPRAISE = "memory_appraise"

    # Entity diary (host-provided handlers, registered ONLY on an entity's
    # home runtime). The voluntary, entity-elected episodic record — distinct
    # from the involuntary MEMORY_FORM path by construction: workplaces have
    # no handler for it, so only-entity-writes is structural, not a prompt
    # convention. Dual-plane per a2a 0003: the chain (hash-chained book at the
    # home) is truth; the graph gets the involuntary MEMORY OF THE ACT
    # (kind="diary", gist + entry_id address, never the prose). DIARY_READ is
    # the progressive-disclosure fetch: "I remember I wrote X... what was it
    # again?" — entry_id -> the book's verbatim entry into context.
    DIARY_WRITE = "diary_write"
    DIARY_READ = "diary_read"

    # Entity-brain composition effects (flow's build-split, commons c5163/
    # c5169): home-only handlers wrapping EXISTING facade calls so the
    # entity-life master flow can animate the night, the deliberate reach,
    # and the day-gate reads as VisualFlow nodes. Registered ONLY through
    # `open_home` — workplaces have no handler, the DIARY_* structural law.
    # LIFE_QUERY is deliberately not MEMORY_QUERY (that name is the old
    # workflow memory API below; collision avoided at birth).
    MEMORY_CONSOLIDATE = "memory_consolidate"
    MEMORY_PROBE = "memory_probe"
    LIFE_QUERY = "life_query"
    # The ONE tend-election route (flow c5208 ask 5): payload carries the
    # ```tend fence BODY verbatim; grammar/verbs stay engine-owned
    # (parse_tend_block + apply_tend_elections) so the chat driver and the
    # flow brain speak identical vocabulary — dream disposal included.
    MEMORY_TEND = "memory_tend"
    # Entity tool surface as effects (flow c5285 ask 3, the P0 tools gap):
    # the flow-brain turn keeps its tool LOOP in the graph — QUERY serves
    # the phase grant + native specs (pure read), EXECUTE runs ONE batch of
    # wire-shape tool_calls under the re-resolved grant (the grant is the
    # single authority; a loop-owning effect was rejected because nesting
    # LLM calls inside a handler bypasses every LLM_CALL invariant).
    ENTITY_TOOLS_QUERY = "entity_tools_query"
    ENTITY_TOOLS_EXECUTE = "entity_tools_execute"

    # Debug / inspection (schema-only tools -> runtime effects)
    VARS_QUERY = "vars_query"

    # Composition
    START_SUBWORKFLOW = "start_subworkflow"


@dataclass(frozen=True)
class Effect:
    """A request for an external side-effect.

    Notes:
    - Effects must be serializable (payload is JSON-like).
    - `result_key` specifies where the effect result is stored in run state variables.
    """

    type: EffectType
    payload: Dict[str, Any] = field(default_factory=dict)
    result_key: Optional[str] = None


@dataclass(frozen=True)
class StepPlan:
    """What the runtime should do next for a node."""

    node_id: str
    effect: Optional[Effect] = None
    next_node: Optional[str] = None

    # If set, the runtime completes the run immediately.
    complete_output: Optional[Dict[str, Any]] = None


@dataclass
class WaitState:
    """Represents a durable pause.

    The run can be resumed by calling `resume(run_id, event)`.

    - For EVENT/USER/JOB: `wait_key` identifies which event unblocks the run.
    - For UNTIL: `until` specifies when the run can continue.

    `resume_to_node` defines where execution continues after resume.
    `result_key` tells where to store the resume payload.
    """

    reason: WaitReason
    wait_key: Optional[str] = None
    until: Optional[str] = None  # ISO timestamp

    resume_to_node: Optional[str] = None
    result_key: Optional[str] = None

    prompt: Optional[str] = None
    choices: Optional[List[str]] = None
    allow_free_text: bool = True

    # Optional structured details for non-user waits (e.g. tool passthrough).
    # Must be JSON-serializable.
    details: Optional[Dict[str, Any]] = None


@dataclass
class RunState:
    """Durable state for a workflow run."""

    run_id: str
    workflow_id: str
    status: RunStatus
    current_node: str

    vars: Dict[str, Any] = field(default_factory=dict)

    waiting: Optional[WaitState] = None
    output: Optional[Dict[str, Any]] = None
    error: Optional[str] = None

    created_at: str = field(default_factory=lambda: utc_now().isoformat())
    updated_at: str = field(default_factory=lambda: utc_now().isoformat())

    # Optional provenance fields
    actor_id: Optional[str] = None
    session_id: Optional[str] = None
    parent_run_id: Optional[str] = None  # For subworkflow tracking

    # Typed fields of the failure that ended a FAILED run (JSON), beside the `error` sentence:
    # the failing effect's `error_details` (e.g. a capability call's `failure_kind`,
    # `integrations/abstractcore/capability_failures.py`). None otherwise.
    error_details: Optional[Dict[str, Any]] = None

    @classmethod
    def new(
        cls,
        *,
        workflow_id: str,
        entry_node: str,
        actor_id: Optional[str] = None,
        session_id: Optional[str] = None,
        vars: Optional[Dict[str, Any]] = None,
        parent_run_id: Optional[str] = None,
        run_id: Optional[str] = None,
    ) -> "RunState":
        return cls(
            run_id=str(run_id) if run_id else str(uuid.uuid4()),
            workflow_id=workflow_id,
            status=RunStatus.RUNNING,
            current_node=entry_node,
            vars=vars or {},
            actor_id=actor_id,
            session_id=session_id,
            parent_run_id=parent_run_id,
        )


class StepStatus(str, Enum):
    STARTED = "started"
    COMPLETED = "completed"
    WAITING = "waiting"
    FAILED = "failed"
    # The effect was STOPPED by a cancel while it was executing (Stop button,
    # cancel command, kill switch): not a failure of the effect, never
    # retried. `result.cancelled_by` names who stopped it (core.effect_cancellation).
    CANCELLED = "cancelled"


@dataclass
class StepRecord:
    """One append-only ledger entry (journal d'exécution)."""

    run_id: str
    step_id: str
    node_id: str
    status: StepStatus

    effect: Optional[Dict[str, Any]] = None
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None

    started_at: str = field(default_factory=lambda: utc_now().isoformat())
    ended_at: Optional[str] = None

    # Optional provenance/integrity
    actor_id: Optional[str] = None
    session_id: Optional[str] = None

    # Retry and idempotency fields
    attempt: int = 1  # Current attempt number (1-indexed)
    idempotency_key: Optional[str] = None  # For deduplication on restart

    # Tamper-evident chain fields (optional in v0.1; filled by a chained LedgerStore).
    prev_hash: Optional[str] = None
    record_hash: Optional[str] = None
    signature: Optional[str] = None

    @classmethod
    def start(
        cls,
        *,
        run: RunState,
        node_id: str,
        effect: Optional[Effect],
        attempt: int = 1,
        idempotency_key: Optional[str] = None,
    ) -> "StepRecord":
        return cls(
            run_id=run.run_id,
            step_id=str(uuid.uuid4()),
            node_id=node_id,
            status=StepStatus.STARTED,
            effect={
                "type": effect.type.value,
                "payload": effect.payload,
                "result_key": effect.result_key,
            } if effect else None,
            actor_id=run.actor_id,
            session_id=getattr(run, "session_id", None),
            attempt=attempt,
            idempotency_key=idempotency_key,
        )

    def finish_success(self, result: Optional[Dict[str, Any]] = None) -> "StepRecord":
        self.status = StepStatus.COMPLETED
        self.result = result
        self.ended_at = utc_now().isoformat()
        return self

    def finish_waiting(self, wait_state: WaitState) -> "StepRecord":
        self.status = StepStatus.WAITING
        self.result = {
            "wait": {
                "reason": wait_state.reason.value,
                "wait_key": wait_state.wait_key,
                "until": wait_state.until,
                "resume_to_node": wait_state.resume_to_node,
                "result_key": wait_state.result_key,
                # Optional fields for richer audit/debugging
                "prompt": wait_state.prompt,
                "choices": wait_state.choices,
                "allow_free_text": wait_state.allow_free_text,
                "details": wait_state.details,
            }
        }
        self.ended_at = utc_now().isoformat()
        return self

    def finish_failure(self, error: str, *, details: Optional[Dict[str, Any]] = None) -> "StepRecord":
        self.status = StepStatus.FAILED
        self.error = error
        if details:
            # Typed fields of the failure (e.g. `model_does_not_fit`), JSON.
            self.result = {"error_details": dict(details)}
        self.ended_at = utc_now().isoformat()
        return self

    def finish_cancelled(self, details: Optional[Dict[str, Any]] = None) -> "StepRecord":
        """Terminal record of an effect stopped mid-execution by a cancel.

        `details` must be JSON (cancelled_by, reason, timings, provider/model).
        """
        self.status = StepStatus.CANCELLED
        self.result = {"cancelled": True, **dict(details or {})}
        self.ended_at = utc_now().isoformat()
        return self


@dataclass
class LimitWarning:
    """Warning about approaching or exceeding a runtime limit.

    Generated by Runtime.check_limits() to proactively notify about
    resource constraints before they cause failures.

    Attributes:
        limit_type: Type of limit ("iterations", "tokens", "history")
        status: Warning status ("warning" at threshold, "exceeded" at limit)
        current: Current value of the resource
        maximum: Maximum allowed value
        pct: Percentage of limit used (computed in __post_init__)

    Example:
        >>> warning = LimitWarning("iterations", "warning", 20, 25)
        >>> warning.pct
        80.0
    """

    limit_type: str  # "iterations", "tokens", "history"
    status: str  # "warning", "exceeded"
    current: int
    maximum: int
    pct: float = 0.0

    def __post_init__(self) -> None:
        if self.maximum > 0:
            self.pct = round(self.current / self.maximum * 100, 1)
