"""A restarted JSON-file run store reads its folder ONCE (2026-12-12, AbstractGateway first load).

On 35,655 run files the boot warm-up scanned the folder three times (session index 1.9 s,
children index 1.0 s, active index 1.1 s), and a trusted listing that arrived while it ran
scanned the folder a fourth time beside it; the first conversation list after a restart took
8 to 14 s. Now:

1. `warm_session_index` makes one pass (the active index's, which checks every file against the
   scan memo) and builds the session and children indexes from that memo, with the same content
   as a scan;
2. a trusted listing that arrives while that pass runs waits for it and answers from the index
   (no scan of its own); a verify listing still scans.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, Dict, List

import pytest

from abstractruntime.core.models import RunState, RunStatus
from abstractruntime.storage.json_files import JsonFileRunStore


def _fill(base: Path, n: int = 120) -> None:
    store = JsonFileRunStore(base)
    for i in range(n):
        root = RunState.new(workflow_id="wf", entry_node="n", vars={})
        root.status = RunStatus.COMPLETED
        root.session_id = f"s{i % 7}"
        store.save(root)
        child = RunState.new(workflow_id="wf", entry_node="n", vars={})
        child.status = RunStatus.COMPLETED
        child.parent_run_id = root.run_id
        child.session_id = root.session_id
        store.save(child)
    store.list_run_index(limit=1)  # memo complete, sidecar persisted as a running store leaves it
    store._persist_scan_memo()


def _count_globs(monkeypatch: pytest.MonkeyPatch) -> List[str]:
    globs: List[str] = []
    real = Path.glob

    def glob(self, pattern):
        if pattern == "run_*.json":
            globs.append(threading.current_thread().name)
        return real(self, pattern)

    monkeypatch.setattr(Path, "glob", glob)
    return globs


def test_the_boot_warm_up_reads_the_folder_once_with_the_same_indexes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _fill(tmp_path / "r")
    reference = JsonFileRunStore(tmp_path / "r")
    reference._ensure_session_index()  # the scan path (no complete memo yet in this object)
    reference._ensure_children_index()

    store = JsonFileRunStore(tmp_path / "r")
    globs = _count_globs(monkeypatch)
    store.warm_session_index()
    assert len(globs) == 1, globs  # was 3: one scan per index
    assert store._session_index == reference._session_index and store._run_session == reference._run_session
    assert store._children_index == reference._children_index and store._run_parent_index == reference._run_parent_index

    # A run saved after the warm-up reaches every index, as before.
    late = RunState.new(workflow_id="wf", entry_node="n", vars={})
    late.session_id = "s-late"
    store.save(late)
    assert store.list_run_index(session_id="s-late", limit=5)[0]["run_id"] == late.run_id


def test_a_trusted_listing_waits_for_the_build_in_progress_instead_of_scanning(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _fill(tmp_path / "r")
    store = JsonFileRunStore(tmp_path / "r", trust_index=True)
    started, go = threading.Event(), threading.Event()
    real_scan = JsonFileRunStore._scan_active_ids

    def slow_scan(self):
        started.set()
        go.wait(10)
        return real_scan(self)

    monkeypatch.setattr(JsonFileRunStore, "_scan_active_ids", slow_scan)
    warm = threading.Thread(target=store.warm_session_index, name="warm")
    warm.start()
    assert started.wait(10)
    globs = _count_globs(monkeypatch)
    out: Dict[str, Any] = {}
    listing = threading.Thread(target=lambda: out.setdefault("rows", store.list_run_index(root_only=True, limit=500)), name="listing")
    listing.start()
    time.sleep(0.3)
    assert listing.is_alive()  # waiting for the build, not scanning beside it
    go.set()
    listing.join(10)
    warm.join(10)
    assert "listing" not in globs, globs
    assert len(out["rows"]) == 120
    assert store.run_index_stats()["trusted_listings"] >= 1
