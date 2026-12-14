"""abstractruntime.storage.in_memory

In-memory durability backends (testing/dev).
"""

from __future__ import annotations

import threading
from dataclasses import asdict
from typing import Any, Dict, List, Optional, Tuple

from .base import LedgerStore, RunStore, mailbox_names_of
from ..core.models import RunState, RunStatus, StepRecord, WaitReason
from ..core.run_attribution import workspace_index_fields
from ..core.run_attribution import automation_index_fields, filter_values, is_turn_root, latest_occurrence_of, row_matches
from ..core.run_identity import verify_run_identity
from ..core.run_lifecycle import run_lifecycle_index_fields


class InMemoryRunStore(RunStore):
    """In-memory run store with query support.

    Implements both RunStore (ABC) and QueryableRunStore (Protocol).
    """

    def __init__(self):
        self._runs: Dict[str, RunState] = {}
        self._create_lock = threading.Lock()

    def save(self, run: RunState) -> None:
        # store a shallow copy to avoid accidental mutation surprises
        self._runs[run.run_id] = run

    def create_if_absent(self, run: RunState) -> Tuple[RunState, bool]:
        with self._create_lock:
            stored = self._runs.setdefault(run.run_id, run)
        if stored is run:
            return run, True
        verify_run_identity(stored, run)
        return stored, False

    def has_run(self, run_id: str) -> bool:
        return str(run_id) in self._runs

    def load(self, run_id: str) -> Optional[RunState]:
        return self._runs.get(run_id)

    def delete(self, run_id: str) -> bool:
        rid = str(run_id or "").strip()
        if not rid:
            return False
        return self._runs.pop(rid, None) is not None

    # --- QueryableRunStore methods ---

    def list_runs(
        self,
        *,
        status: Optional[RunStatus] = None,
        wait_reason: Optional[WaitReason] = None,
        workflow_id: Optional[str] = None,
        limit: int = 100,
    ) -> List[RunState]:
        """List runs matching the given filters."""
        results: List[RunState] = []

        for run in self._runs.values():
            # Apply filters
            if status is not None and run.status != status:
                continue
            if workflow_id is not None and run.workflow_id != workflow_id:
                continue
            if wait_reason is not None:
                if run.waiting is None or run.waiting.reason != wait_reason:
                    continue

            results.append(run)

        # Sort by updated_at descending (most recent first)
        results.sort(key=lambda r: r.updated_at or "", reverse=True)

        return results[:limit]

    def list_run_index(
        self,
        *,
        status: Optional[RunStatus] = None,
        workflow_id: Optional[str] = None,
        session_id: Optional[str] = None,
        root_only: bool = False,
        limit: int = 100,
        oldest_first: bool = False,
        automation_id: Any = None,
        role: Any = None,
        session_kind: Any = None,
        exclude_session_kind: Any = None,
        row_filter: Any = None,
        row_filter_key: Any = None,
    ) -> List[Dict[str, Any]]:
        lim = max(1, int(limit or 100))
        excluded = filter_values(exclude_session_kind) or ()
        out: List[Dict[str, Any]] = []

        for run in self._runs.values():
            if status is not None and run.status != status:
                continue
            if workflow_id is not None and run.workflow_id != workflow_id:
                continue
            if session_id is not None and str(run.session_id or "").strip() != str(session_id or "").strip():
                continue
            attribution = automation_index_fields(run.vars, run_id=run.run_id)
            if bool(root_only) and not is_turn_root(parent_run_id=run.parent_run_id, role=attribution["role"]):
                continue
            if not row_matches(attribution, automation_id=automation_id, role=role, session_kind=session_kind):
                continue
            if excluded and attribution.get("session_kind") in excluded:
                continue

            waiting = run.waiting
            out.append(
                {
                    "run_id": str(run.run_id),
                    "workflow_id": str(run.workflow_id),
                    "status": str(getattr(run.status, "value", run.status)),
                    "wait_reason": str(getattr(getattr(waiting, "reason", None), "value", waiting.reason)) if waiting is not None else None,
                    "wait_until": str(getattr(waiting, "until", None)) if waiting is not None else None,
                    "parent_run_id": str(run.parent_run_id) if run.parent_run_id else None,
                    "actor_id": str(run.actor_id) if run.actor_id else None,
                    "session_id": str(run.session_id) if run.session_id else None,
                    "created_at": str(run.created_at) if run.created_at else None,
                    "updated_at": str(run.updated_at) if run.updated_at else None,
                    **run_lifecycle_index_fields(run.vars),
                    **attribution,
                    **workspace_index_fields(run.vars),
                }
            )

        if row_filter is not None:
            out = [r for r in out if row_filter(r)]
        out.sort(key=lambda r: str(r.get("updated_at") or ""), reverse=not oldest_first)
        return out[:lim]

    def session_kinds(self, session_id: str) -> frozenset:
        sid = str(session_id or "").strip()
        return frozenset(
            automation_index_fields(r.vars, run_id=r.run_id)["session_kind"]
            for r in self._runs.values()
            if sid and str(r.session_id or "").strip() == sid
        )

    def latest_occurrence_row(self, automation_id: str) -> Optional[Dict[str, Any]]:
        """Index row of the automation's highest-numbered occurrence (newest attempt), or None."""
        return latest_occurrence_of(self.list_run_index(automation_id=str(automation_id), role="occurrence", limit=len(self._runs) or 1))

    def list_due_wait_until(
        self,
        *,
        now_iso: str,
        limit: int = 100,
    ) -> List[RunState]:
        """List runs whose wait DEADLINE has passed: UNTIL waits always;
        EVENT waits when they carry `until` (the D3 idle-timeout shape —
        the scheduler must wake a parked visit whose deadline passed)."""
        results: List[RunState] = []

        for run in self._runs.values():
            if run.status != RunStatus.WAITING:
                continue
            if run.waiting is None:
                continue
            if run.waiting.reason not in (WaitReason.UNTIL, WaitReason.EVENT, WaitReason.USER):
                continue
            if run.waiting.until is None:
                continue

            # Check if the wait time has passed (ISO string comparison works for UTC)
            if run.waiting.until <= now_iso:
                results.append(run)

        # Sort by waiting.until ascending (earliest due first)
        results.sort(key=lambda r: r.waiting.until if r.waiting else "")

        return results[:limit]

    def list_mailbox_runs(self, *, names: List[str], limit: int = 10_000) -> List[RunState]:
        """Active runs declaring any of `names` as `events_mailbox` (MailboxQueryableRunStore)."""
        wanted = {str(n).strip() for n in (names or []) if isinstance(n, str) and str(n).strip()}
        out = [
            r for r in list(self._runs.values())
            if r.status in (RunStatus.RUNNING, RunStatus.WAITING) and (mailbox_names_of(r.vars) & wanted)
        ]
        out.sort(key=lambda r: r.updated_at or "", reverse=True)
        return out[: max(1, int(limit or 10_000))]

    def next_wait_deadline(self) -> Optional[str]:
        """Earliest `waiting.until` among WAITING runs, or None (MailboxQueryableRunStore)."""
        deadlines = [
            str(r.waiting.until)
            for r in list(self._runs.values())
            if r.status == RunStatus.WAITING
            and r.waiting is not None
            and r.waiting.reason in (WaitReason.UNTIL, WaitReason.EVENT, WaitReason.USER)
            and r.waiting.until
        ]
        return min(deadlines) if deadlines else None

    def child_run_ids(self, *, parent_run_id: str) -> List[str]:
        """Ids of a parent's child runs."""
        return [run_id for run_id, run in self._runs.items() if run.parent_run_id == parent_run_id]

    def list_children(
        self,
        *,
        parent_run_id: str,
        status: Optional[RunStatus] = None,
    ) -> List[RunState]:
        """List child runs of a parent."""
        results: List[RunState] = []

        for run in self._runs.values():
            if run.parent_run_id != parent_run_id:
                continue
            if status is not None and run.status != status:
                continue
            results.append(run)

        return results


class InMemoryLedgerStore(LedgerStore):
    def __init__(self):
        self._records: Dict[str, List[Dict[str, Any]]] = {}

    def append(self, record: StepRecord) -> Optional[int]:
        records = self._records.setdefault(record.run_id, [])
        rec = asdict(record)
        rec["seq"] = len(records) + 1  # the durable cursor (ADR-0010)
        records.append(rec)
        return rec["seq"]

    def list(self, run_id: str) -> List[Dict[str, Any]]:
        return list(self._records.get(run_id, []))

    def delete(self, run_id: str) -> int:
        rid = str(run_id or "").strip()
        if not rid:
            return 0
        records = self._records.pop(rid, [])
        return len(records)
